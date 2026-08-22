#!/usr/bin/env python3
"""
The answer router: decides HOW to answer, per query, on measured evidence.

WHY A ROUTER AT ALL
-------------------
On a MIG 2g.35gb slice, free-form generation of a 64-token answer costs
640-1000 ms. The 200 ms budget only closes if most queries take a cheaper path.
src/extractability.py measured, on 42,000 real queries, exactly how cheap a path
each query can take:

    exact      45.9%  |
    subseq     12.8%  |  58.6% strict  -> the answer IS a span. EXTRACT it.
    overlap80  30.3%     answer tokens are present but reordered
                         -> SHORT CONSTRAINED generation, not free-form
    none       11.1%     genuinely abstractive -> full generation, or abstain

WHY NOT ROUTE ON query_type
---------------------------
Measured spread across types is only 24 pp, and DESCRIPTION -- 52% of answerable
traffic -- is the MOST extractive type (62.7%), not the least. A type router would
send the largest and most-extractable share of traffic down the SLOW path. So we
route on the READER'S OWN CONFIDENCE instead, which is also the signal the
abstention head already needs. One score, two jobs.

THE CASCADE
-----------
    query + reranked passages
      |
      +--[0] retrieval gate ------- top score < tau_retrieval ---> ABSTAIN   ~15 ms
      |                                                            (fastest path)
      +--[1] extractive reader ---- span score >= tau_extract ---> EXTRACT   ~10 ms
      |                                                            (58.6%)
      +--[2] token coverage ------- >= cover_min in passage -----> CONSTRAINED ~60 ms
      |                                                            (30.3%, <=32 tok)
      +--[3] otherwise ------------------------------------------> GENERATE  ~200 ms
      |                                                            (11.1%, <=48 tok)
      |
      +--[4] groundedness check ---- fails --------------------> ABSTAIN

Each arrow is a threshold CALIBRATED on the `calib` split, never tuned on dev or
test, so the error guarantee stays valid.

WHY THIS SHAPE MATCHES WHAT THE SPEC GRADES
-------------------------------------------
The cumulative distribution lines up with P50 / P70 / P100:
    P50  lands inside the extractive band (0-58.6%)   -> ~10 ms, already won
    P70  lands in the overlap80 band (58.6-88.9%)     -> constrained generation
    P100 lands in the abstractive tail                 -> full generation
So the engineering effort belongs on P70 and P100, i.e. on capping generation
length. Measured answers are median 12 words ~ 16 tokens, which is why the caps
below are 32/48 and not 64.

DEPENDENCY-FREE. Reader and generator are injected as callables, so this module
is testable before either model exists, and swapping them changes nothing here.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Sequence

__all__ = [
    "Route", "Passage", "Span", "RouterConfig", "Decision", "Router",
    "calibrate_threshold", "token_coverage", "summarise", "latency_forecast",
    "risk_coverage_curve",
]


class Route(str, Enum):
    EXTRACT = "extract"          # span copied verbatim -> grounded by construction
    CONSTRAINED = "constrained"  # short generation over passage vocabulary
    GENERATE = "generate"        # full generation, still length-capped
    ABSTAIN = "abstain"          # knows when not to answer


@dataclass(slots=True)
class Passage:
    chunk_id: str
    text: str
    score: float           # reranker score
    lang: str = "en"


@dataclass(slots=True)
class Span:
    text: str
    score: float           # reader confidence in [0,1]
    chunk_id: str
    start: int = -1
    end: int = -1


@dataclass(slots=True)
class RouterConfig:
    """Thresholds. Defaults are placeholders -- calibrate() overwrites them."""
    tau_retrieval: float = 0.30      # below this, nothing relevant was found
    tau_extract: float = 0.60        # above this, trust the extracted span
    cover_min: float = 0.80          # matches the overlap80 band we measured
    max_tokens_constrained: int = 32  # answers are median ~16 tokens
    max_tokens_generate: int = 48
    tau_grounded: float = 0.50       # NLI entailment floor
    # Mondrian (per-stratum) thresholds; falls back to the scalars above.
    per_lang: dict[str, dict[str, float]] = field(default_factory=dict)

    def for_lang(self, lang: str) -> "RouterConfig":
        o = self.per_lang.get(lang)
        if not o:
            return self
        return RouterConfig(
            tau_retrieval=o.get("tau_retrieval", self.tau_retrieval),
            tau_extract=o.get("tau_extract", self.tau_extract),
            cover_min=o.get("cover_min", self.cover_min),
            max_tokens_constrained=self.max_tokens_constrained,
            max_tokens_generate=self.max_tokens_generate,
            tau_grounded=o.get("tau_grounded", self.tau_grounded),
        )


@dataclass(slots=True)
class Decision:
    route: Route
    answer: str
    confidence: float
    chunk_ids: list[str] = field(default_factory=list)
    reason: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return sum(self.timings_ms.values())

    @property
    def answered(self) -> bool:
        return self.route is not Route.ABSTAIN


# ----------------------------------------------------------------- helpers

def token_coverage(candidate: str, passages: Sequence[str]) -> float:
    """Fraction of candidate tokens present anywhere in the passages.

    Mirrors the overlap80 test in extractability.py, so the router's band
    boundaries correspond to the bands we actually measured.
    """
    cand = candidate.lower().split()
    if not cand:
        return 0.0
    pool: set[str] = set()
    for p in passages:
        pool.update(p.lower().split())
    return sum(1 for t in cand if t in pool) / len(cand)


def _hoeffding_ucb(k: int, n: int, delta: float) -> float:
    """Upper confidence bound on an error rate, distribution-free, finite-n."""
    if n == 0:
        return 1.0
    return min(1.0, k / n + math.sqrt(math.log(1.0 / delta) / (2.0 * n)))


def _clopper_pearson_ucb(k: int, n: int, delta: float) -> float:
    """Exact binomial UCB when scipy is available; tighter than Hoeffding."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    try:
        from scipy.stats import beta
        return float(beta.ppf(1 - delta, k + 1, n - k))
    except Exception:
        return _hoeffding_ucb(k, n, delta)


def calibrate_threshold(scores: Sequence[float], correct: Sequence[bool],
                        alpha: float = 0.05, delta: float = 0.10,
                        grid: int = 200) -> tuple[float, dict]:
    """Smallest threshold (=> maximum coverage) whose error rate is provably <= alpha.

    Split-conformal style risk control: for each candidate threshold we accept
    everything scoring at or above it, then bound the error rate among ACCEPTED
    items with a finite-sample upper confidence bound. We return the most
    permissive threshold whose bound still clears alpha, so coverage is maximised
    subject to a guaranteed error ceiling.

    The guarantee holds only if `scores`/`correct` come from data never used for
    tuning -- that is what the `calib` split is for.

    Returns (threshold, diagnostics).
    """
    pairs = sorted(zip(scores, correct), key=lambda x: -x[0])
    if not pairs:
        return 1.0, {"n": 0, "note": "empty calibration set"}

    lo, hi = pairs[-1][0], pairs[0][0]
    cands = [lo + (hi - lo) * i / grid for i in range(grid + 1)] if hi > lo else [lo]

    best = None
    for tau in cands:                       # ascending tau -> descending coverage
        acc = [c for s, c in pairs if s >= tau]
        n = len(acc)
        if n < 30:                          # too few to bound anything honestly
            continue
        k = n - sum(acc)                    # errors among accepted
        ucb = _clopper_pearson_ucb(k, n, delta)
        if ucb <= alpha:
            best = (tau, n, k, ucb)
            break                           # first (lowest) tau that qualifies

    if best is None:
        tau = hi
        acc = [c for s, c in pairs if s >= tau]
        n, k = len(acc), len(acc) - sum(acc)
        return tau, {
            "n_calib": len(pairs), "n_accepted": n, "coverage": n / len(pairs),
            "empirical_error": (k / n) if n else 0.0,
            "error_ucb": _clopper_pearson_ucb(k, n, delta),
            "alpha": alpha, "delta": delta,
            "note": "alpha unreachable at any threshold -- loosen alpha or improve the scorer",
        }

    tau, n, k, ucb = best
    return tau, {
        "n_calib": len(pairs), "n_accepted": n, "coverage": n / len(pairs),
        "empirical_error": k / n, "error_ucb": ucb,
        "alpha": alpha, "delta": delta,
        "note": f"error <= {alpha:.0%} guaranteed with prob {1-delta:.0%}",
    }


# ----------------------------------------------------------------- router

ReaderFn = Callable[[str, Sequence[Passage]], Span]
GenFn = Callable[[str, Sequence[Passage], int, bool], tuple[str, float]]
GroundFn = Callable[[str, Sequence[Passage]], float]


class Router:
    """Executes the cascade. Every stage is timed, which IS the latency analytics."""

    def __init__(self, config: RouterConfig, reader: ReaderFn,
                 generator: GenFn | None = None, grounder: GroundFn | None = None):
        self.cfg = config
        self.reader = reader
        self.generator = generator
        self.grounder = grounder

    def route(self, query: str, passages: Sequence[Passage], lang: str = "en") -> Decision:
        cfg = self.cfg.for_lang(lang)
        t: dict[str, float] = {}
        clock = time.perf_counter_ns

        # -- stage 0: retrieval gate. Cheapest path in the system, and the
        #    correct behaviour when nothing relevant came back.
        t0 = clock()
        top = max((p.score for p in passages), default=0.0)
        t["gate"] = (clock() - t0) / 1e6
        if not passages or top < cfg.tau_retrieval:
            return Decision(Route.ABSTAIN, "", top, [],
                            f"retrieval score {top:.3f} < tau_retrieval {cfg.tau_retrieval:.3f}", t)

        # -- stage 1: extractive reader. 58.6% of traffic stops here.
        t0 = clock()
        span = self.reader(query, passages)
        t["read"] = (clock() - t0) / 1e6
        if span and span.score >= cfg.tau_extract and span.text.strip():
            d = Decision(Route.EXTRACT, span.text, span.score, [span.chunk_id],
                         f"span score {span.score:.3f} >= tau_extract {cfg.tau_extract:.3f}", t)
            return self._verify(d, query, passages, cfg)

        # -- stage 2: is the content present but reordered? (the overlap80 band)
        t0 = clock()
        cov = token_coverage(span.text, [p.text for p in passages]) if span else 0.0
        t["coverage"] = (clock() - t0) / 1e6
        constrained = cov >= cfg.cover_min

        if self.generator is None:
            return Decision(Route.ABSTAIN, "", span.score if span else 0.0, [],
                            "no generator configured and extraction was not confident", t)

        route = Route.CONSTRAINED if constrained else Route.GENERATE
        cap = cfg.max_tokens_constrained if constrained else cfg.max_tokens_generate
        t0 = clock()
        text, conf = self.generator(query, passages, cap, constrained)
        t["generate"] = (clock() - t0) / 1e6

        d = Decision(route, text, conf, [p.chunk_id for p in passages[:3]],
                     f"coverage {cov:.2f} {'>=' if constrained else '<'} "
                     f"cover_min {cfg.cover_min:.2f}, cap {cap} tokens", t)
        return self._verify(d, query, passages, cfg)

    def _verify(self, d: Decision, query: str, passages: Sequence[Passage],
                cfg: RouterConfig) -> Decision:
        """Stage 4. An EXTRACT answer is grounded by construction, so we skip the
        check on that path -- which is also what keeps it at ~10 ms."""
        if self.grounder is None or d.route is Route.EXTRACT:
            return d
        t0 = time.perf_counter_ns()
        g = self.grounder(d.answer, passages)
        d.timings_ms["ground"] = (time.perf_counter_ns() - t0) / 1e6
        if g < cfg.tau_grounded:
            return Decision(Route.ABSTAIN, "", g, d.chunk_ids,
                            f"groundedness {g:.3f} < tau_grounded {cfg.tau_grounded:.3f}",
                            d.timings_ms)
        d.confidence = min(d.confidence, g)
        return d


def summarise(decisions: Sequence[Decision]) -> dict:
    """Route mix + the P50/P70/P100 the spec asks for, per route and overall."""
    if not decisions:
        return {}
    def pct(xs, p):
        s = sorted(xs)
        return s[min(len(s) - 1, int(p * len(s)))]

    out: dict = {"n": len(decisions), "routes": {}}
    for r in Route:
        sub = [d for d in decisions if d.route is r]
        if not sub:
            continue
        lat = [d.total_ms for d in sub]
        out["routes"][r.value] = {
            "n": len(sub), "share": len(sub) / len(decisions),
            "p50_ms": round(pct(lat, .50), 2),
            "p70_ms": round(pct(lat, .70), 2),
            "p100_ms": round(max(lat), 2),
        }
    lat = [d.total_ms for d in decisions]
    out["overall"] = {
        "p50_ms": round(pct(lat, .50), 2),
        "p70_ms": round(pct(lat, .70), 2),
        "p100_ms": round(max(lat), 2),
        "answer_rate": sum(d.answered for d in decisions) / len(decisions),
    }
    return out


# ----------------------------------------------------------------- budget check

def latency_forecast(band_mix: dict[str, float] | None = None,
                     fixed_ms: float = 22.0,
                     cost_ms: dict[str, float] | None = None,
                     budget_ms: float = 200.0) -> dict:
    """Predict P50/P70/P100 from the MEASURED band mix, before any model exists.

    band_mix defaults to what src/extractability.py measured on MSMARCO-XI
    (reweighted to the population query_type mix). fixed_ms covers embed +
    cascade search + fusion + rerank, which every route pays.

    This is how you find out, on day one, which of the three graded numbers is
    actually at risk -- rather than discovering it the night before submission.
    """
    mix = band_mix or {"exact": .459, "subseq": .128, "overlap80": .303, "none": .111}
    cost = cost_ms or {"extract": 9.0, "constrained": 55.0, "generate": 190.0}
    route_share = {
        "extract": mix["exact"] + mix["subseq"],
        "constrained": mix["overlap80"],
        "generate": mix["none"],
    }
    lat = sorted((fixed_ms + cost[r], s) for r, s in route_share.items())

    def at(p: float) -> float:
        acc = 0.0
        for ms, share in lat:
            acc += share
            if acc >= p:
                return ms
        return lat[-1][0]

    p50, p70, p100 = at(.50), at(.70), lat[-1][0]
    out = {
        "route_share": route_share,
        "p50_ms": round(p50, 1), "p70_ms": round(p70, 1), "p100_ms": round(p100, 1),
        "budget_ms": budget_ms,
        "p50_pass": p50 < budget_ms, "p70_pass": p70 < budget_ms, "p100_pass": p100 < budget_ms,
    }
    if not out["p100_pass"]:
        out["max_generate_ms"] = round(budget_ms - fixed_ms, 1)
        out["note"] = (f"P100 is set by the {100*route_share['generate']:.0f}% abstractive tail. "
                       f"Cap full generation at {out['max_generate_ms']:.0f} ms "
                       f"(~{int((budget_ms - fixed_ms) / 4)} tokens at 4 ms/token) to clear the budget.")
    return out


# ----------------------------------------------------------------- risk/coverage

def risk_coverage_curve(scores: Sequence[float], correct: Sequence[bool],
                        points: int = 100) -> dict:
    """The curve that should decide alpha -- and the headline guardrail plot.

    A fixed alpha=0.05 sounds rigorous but can be self-defeating: with a weakly
    discriminative scorer it may accept only ~4% of queries. A system that is
    provably safe and answers nothing is not a good system, and the spec grades
    "knows when NOT to answer", not "never answers".

    So: sweep every threshold, record (coverage, risk) at each, and choose alpha
    from the curve. AURC summarises it in one number and is the right way to
    compare two systems -- comparing raw answer rates rewards whichever system is
    simply more talkative.

    Returns coverage/risk arrays, AURC, and the coverage reachable at several
    common alpha targets.
    """
    pairs = sorted(zip(scores, correct), key=lambda x: -x[0])
    n = len(pairs)
    if n == 0:
        return {"n": 0}

    cov, risk, errs = [], [], 0
    for i, (_s, c) in enumerate(pairs, start=1):
        errs += (not c)
        cov.append(i / n)
        risk.append(errs / i)

    # AURC: area under risk-coverage, lower is better
    aurc = sum(risk[i] * (cov[i] - (cov[i - 1] if i else 0.0)) for i in range(n))

    # thin for plotting
    step = max(1, n // points)
    idx = list(range(0, n, step)) + [n - 1]

    at_alpha = {}
    for a in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
        best = 0.0
        for c_, r_ in zip(cov, risk):
            if r_ <= a:
                best = max(best, c_)
        at_alpha[f"alpha_{a:.2f}"] = round(best, 4)

    return {
        "n": n,
        "coverage": [round(cov[i], 4) for i in idx],
        "risk": [round(risk[i], 4) for i in idx],
        "aurc": round(aurc, 4),
        "full_coverage_risk": round(risk[-1], 4),
        "coverage_at_alpha": at_alpha,
    }
