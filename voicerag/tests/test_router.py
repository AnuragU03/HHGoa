#!/usr/bin/env python3
"""Tests for the answer router. Pure python, no models, no GPU."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.router import (  # noqa: E402
    Decision, Passage, Route, Router, RouterConfig, Span,
    calibrate_threshold, summarise, token_coverage,
)

PASS = FAIL = 0
def chk(c, l, d=""):
    global PASS, FAIL
    if c: PASS += 1; print(f"  ok   {l}")
    else:  FAIL += 1; print(f"  FAIL {l}  {d}")


PSG = [
    Passage("c1", "Eagles fly 30 to 55 mph and dive at over 100 mph.", 0.91),
    Passage("c2", "Eagles can soar for hours on warm air currents.", 0.72),
]

def reader_for(text, score):
    return lambda q, p: Span(text, score, p[0].chunk_id)

def gen_ok(q, p, cap, constrained):
    return (f"generated<={cap}", 0.80)


print("[stage 0 — retrieval gate is the fastest path]")
r = Router(RouterConfig(tau_retrieval=0.95), reader_for("30 to 55 mph", 0.99), gen_ok)
d = r.route("how fast does an eagle fly", PSG)
chk(d.route is Route.ABSTAIN, "low retrieval score -> ABSTAIN")
chk("read" not in d.timings_ms, "reader never ran (cheap abstain)", d.timings_ms)
chk(not d.answered, "answered == False")

d = Router(RouterConfig(), reader_for("x", 0.9), gen_ok).route("q", [])
chk(d.route is Route.ABSTAIN, "empty passage list -> ABSTAIN")


print("\n[stage 1 — confident span extracts]")
r = Router(RouterConfig(tau_extract=0.60), reader_for("30 to 55 mph", 0.88), gen_ok)
d = r.route("how fast does an eagle fly", PSG)
chk(d.route is Route.EXTRACT, "high span score -> EXTRACT")
chk(d.answer == "30 to 55 mph", "verbatim span returned")
chk("generate" not in d.timings_ms, "generator never ran")
chk(d.chunk_ids == ["c1"], "cites the source chunk", d.chunk_ids)


print("\n[stage 2 — overlap80 band takes the constrained path]")
# tokens all present in the passages, but the reader was not confident
r = Router(RouterConfig(tau_extract=0.90, cover_min=0.80),
           reader_for("eagles dive at over 100 mph", 0.40), gen_ok)
d = r.route("how fast do eagles dive", PSG)
chk(d.route is Route.CONSTRAINED, "high coverage -> CONSTRAINED", d.route)
chk("<=32" in d.answer, "32-token cap applied", d.answer)

# tokens absent -> full generation
r = Router(RouterConfig(tau_extract=0.90, cover_min=0.80),
           reader_for("quantum chromodynamics lagrangian renormalisation", 0.40), gen_ok)
d = r.route("unrelated", PSG)
chk(d.route is Route.GENERATE, "low coverage -> GENERATE", d.route)
chk("<=48" in d.answer, "48-token cap applied", d.answer)


print("\n[stage 4 — groundedness gate]")
r = Router(RouterConfig(tau_extract=0.90, tau_grounded=0.50),
           reader_for("something", 0.10), gen_ok, grounder=lambda a, p: 0.2)
d = r.route("q", PSG)
chk(d.route is Route.ABSTAIN, "ungrounded generation -> ABSTAIN")

r = Router(RouterConfig(tau_extract=0.60, tau_grounded=0.90),
           reader_for("30 to 55 mph", 0.95), gen_ok, grounder=lambda a, p: 0.0)
d = r.route("q", PSG)
chk(d.route is Route.EXTRACT, "EXTRACT skips grounding (grounded by construction)")
chk("ground" not in d.timings_ms, "no grounding cost on the fast path")


print("\n[no generator configured -> abstain rather than guess]")
d = Router(RouterConfig(tau_extract=0.90), reader_for("x", 0.1), None).route("q", PSG)
chk(d.route is Route.ABSTAIN, "missing generator -> ABSTAIN, never a silent bad answer")


print("\n[token_coverage matches the overlap80 definition]")
chk(token_coverage("30 to 55 mph", [PSG[0].text]) == 1.0, "all tokens present -> 1.0")
chk(token_coverage("", ["anything"]) == 0.0, "empty candidate -> 0.0")
c = token_coverage("eagles fly zzz", [PSG[0].text])
chk(abs(c - 2/3) < 1e-9, "2 of 3 tokens -> 0.667", c)


print("\n[per-language (Mondrian) thresholds]")
cfg = RouterConfig(tau_extract=0.60, per_lang={"hi": {"tau_extract": 0.95}})
chk(cfg.for_lang("hi").tau_extract == 0.95, "override applied for hi")
chk(cfg.for_lang("ta").tau_extract == 0.60, "fallback for unlisted language")
r = Router(cfg, reader_for("30 to 55 mph", 0.80), gen_ok)
chk(r.route("q", PSG, lang="en").route is Route.EXTRACT, "en extracts at 0.80")
chk(r.route("q", PSG, lang="hi").route is not Route.EXTRACT, "hi does not (stricter tau)")


print("\n[conformal calibration bounds the error rate]")
rng = random.Random(7)
# confidence correlates with correctness, as a real scorer would
scores, correct = [], []
for _ in range(4000):
    s = rng.random()
    scores.append(s)
    correct.append(rng.random() < (0.30 + 0.68 * s))
tau, diag = calibrate_threshold(scores, correct, alpha=0.05, delta=0.10)
chk(0.0 <= tau <= 1.0, "threshold in range", tau)
chk(diag["error_ucb"] <= 0.05 + 1e-9, "UCB respects alpha", diag["error_ucb"])
chk(diag["empirical_error"] <= 0.05, "empirical error under alpha", diag["empirical_error"])
chk(diag["coverage"] > 0, "some coverage retained", diag["coverage"])
print(f"       tau={tau:.3f} coverage={diag['coverage']:.1%} "
      f"err={diag['empirical_error']:.3%} ucb={diag['error_ucb']:.3%}")

# looser alpha must not reduce coverage
tau2, d2 = calibrate_threshold(scores, correct, alpha=0.20, delta=0.10)
chk(d2["coverage"] >= diag["coverage"], "looser alpha -> more coverage",
    (diag["coverage"], d2["coverage"]))
chk(tau2 <= tau, "looser alpha -> lower threshold", (tau, tau2))

# an impossible target must be reported, not silently faked
_, d3 = calibrate_threshold(scores, correct, alpha=0.0001, delta=0.10)
chk("unreachable" in d3.get("note", ""), "impossible alpha reported honestly", d3.get("note"))

_, d4 = calibrate_threshold([], [], alpha=0.05)
chk(d4["n"] == 0, "empty calibration set handled")


print("\n[summarise produces the P50/P70/P100 the spec asks for]")
ds = []
for i in range(100):
    route = Route.EXTRACT if i < 59 else (Route.CONSTRAINED if i < 89 else Route.GENERATE)
    ms = {Route.EXTRACT: 10.0, Route.CONSTRAINED: 60.0, Route.GENERATE: 200.0}[route]
    ds.append(Decision(route, "a", 0.9, ["c1"], "", {"total": ms}))
s = summarise(ds)
chk(s["overall"]["p50_ms"] == 10.0, "P50 lands in the extractive band", s["overall"]["p50_ms"])
chk(s["overall"]["p70_ms"] == 60.0, "P70 lands in the constrained band", s["overall"]["p70_ms"])
chk(s["overall"]["p100_ms"] == 200.0, "P100 is the generative tail", s["overall"]["p100_ms"])
chk(abs(s["routes"]["extract"]["share"] - 0.59) < 1e-9, "route mix reported")
chk(s["overall"]["answer_rate"] == 1.0, "answer rate reported")
print(f"       measured mix -> P50 {s['overall']['p50_ms']}ms  "
      f"P70 {s['overall']['p70_ms']}ms  P100 {s['overall']['p100_ms']}ms")

print("\n[timings are recorded per stage]")
d = Router(RouterConfig(), reader_for("30 to 55 mph", 0.9), gen_ok).route("q", PSG)
chk(set(d.timings_ms) >= {"gate", "read"}, "gate + read timed", set(d.timings_ms))
chk(d.total_ms >= 0, "total is a sum of stages")


print("\n[latency_forecast predicts which graded number is at risk]")
from src.router import latency_forecast
f = latency_forecast()
chk(abs(f["route_share"]["extract"] - 0.587) < 1e-6, "extract share from measurement")
chk(f["p50_pass"], "P50 within budget")
chk(f["p70_pass"], "P70 within budget")
chk(not f["p100_pass"], "P100 flagged as the one at risk", f["p100_ms"])
chk("max_generate_ms" in f, "prescribes the generation cap", f.get("max_generate_ms"))
print(f"       P50 {f['p50_ms']}  P70 {f['p70_ms']}  P100 {f['p100_ms']}  "
      f"-> cap generate at {f['max_generate_ms']} ms")

f2 = latency_forecast(cost_ms={"extract": 9.0, "constrained": 55.0, "generate": 120.0})
chk(f2["p100_pass"], "capped generation clears the budget", f2["p100_ms"])


print("\n[risk-coverage curve: choose alpha from data, not habit]")
from src.router import risk_coverage_curve
rng2 = random.Random(3)
sc, co = [], []
for _ in range(4000):
    s = rng2.random(); sc.append(s)
    co.append(rng2.random() < min(0.999, 0.55 + 0.44 * s))
rc = risk_coverage_curve(sc, co)
chk(rc["n"] == 4000, "n reported")
chk(0.0 < rc["aurc"] < 1.0, "AURC in range", rc["aurc"])
chk(len(rc["coverage"]) == len(rc["risk"]), "arrays aligned")
chk(rc["coverage"][-1] == 1.0, "curve reaches full coverage")
ca = rc["coverage_at_alpha"]
chk(ca["alpha_0.20"] >= ca["alpha_0.05"], "looser alpha -> more coverage", ca)
chk(rc["risk"][0] <= rc["full_coverage_risk"], "risk rises with coverage")
print(f"       AURC={rc['aurc']:.4f}  cov@5%={ca['alpha_0.05']:.1%}  "
      f"cov@10%={ca['alpha_0.10']:.1%}  cov@20%={ca['alpha_0.20']:.1%}")

# a better scorer must dominate on AURC
sc2, co2 = [], []
for _ in range(4000):
    s = rng2.random(); sc2.append(s)
    co2.append(rng2.random() < min(0.999, 0.75 + 0.24 * s))
rc2 = risk_coverage_curve(sc2, co2)
chk(rc2["aurc"] < rc["aurc"], "stronger scorer -> lower AURC", (rc["aurc"], rc2["aurc"]))
chk(risk_coverage_curve([], [])["n"] == 0, "empty input handled")

print(f"\n{'='*54}\n  {PASS} passed, {FAIL} failed\n{'='*54}")
sys.exit(1 if FAIL else 0)
