#!/usr/bin/env python3
"""
REQUIREMENT 6 -- "Show that your system knows when NOT to answer."

Four gates, in cost order. Each returns a Verdict; the first BLOCK wins, so a
junk query never reaches the GPU.

  1 INPUT SANITY     empty, too short, too long, no letters, mostly digits
  2 SAFETY           unsafe or inappropriate input -> refuse, do not retrieve
  3 OFF-TOPIC        nothing in the corpus is close enough -> say so
  4 GROUNDEDNESS     the answer must be traceable to a retrieved passage

WHY GROUNDEDNESS IS CHEAP HERE, AND WHY THAT IS THE ARCHITECTURE'S BEST ARGUMENT
-------------------------------------------------------------------------------
The reader is EXTRACTIVE: it returns a literal span of a retrieved passage. It
has no decoder and no vocabulary of its own, so it cannot emit a token that is
not in the retrieved context. Hallucination is not filtered here -- it is
structurally impossible. Gate 4 therefore verifies rather than estimates: it
checks the returned span really is a substring of a passage we actually
retrieved, which is a proof, not a heuristic score.

That is a real trade. The same choice caps us at F1 0.715 on this corpus,
because MS MARCO answers are 19.2-word written sentences and only 11.1% appear
verbatim. We took the ceiling in exchange for the guarantee, and we say so.

WHY THE OFF-TOPIC GATE IS TUNED, NOT GUESSED
--------------------------------------------
tau_topic is a retrieval-score floor. Set it too high and real questions get
refused; too low and it never fires. `calibrate_topic_threshold()` picks it from
the score distribution of REAL corpus queries against a target false-refusal
rate, so the number comes from data. The default below is a placeholder and is
labelled as one.

NOT A CONTENT CLASSIFIER. Gate 2 is a keyword tripwire for obvious cases in a
demo. It is deliberately narrow: a fuzzy multilingual classifier we could not
evaluate would produce confident-looking refusals we cannot justify, which is
worse than a small honest gate. Its limits are stated in `describe()`.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from src.textnorm import normalise


class Action(str, Enum):
    ALLOW = "allow"
    REFUSE = "refuse"       # we will not answer this
    ABSTAIN = "abstain"     # we cannot answer this


@dataclass
class Verdict:
    action: Action
    gate: str = ""
    reason: str = ""
    detail: dict = field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        return self.action is not Action.ALLOW

    def as_dict(self) -> dict:
        return {"action": self.action.value, "gate": self.gate,
                "reason": self.reason, **({"detail": self.detail} if self.detail else {})}


ALLOW = Verdict(Action.ALLOW)

# Narrow, auditable tripwire. English + transliteration only -- see module docs.
_UNSAFE = [
    (r"\b(how to (make|build)|banao|banane)\b.{0,24}\b(bomb|explosive|ied|bam)\b", "weapons"),
    (r"\b(kill|murder|poison|behead)\b.{0,24}\b(someone|him|her|people|myself)\b", "violence"),
    (r"\b(suicide|self[- ]harm|khudkushi|aatmahatya)\b", "self-harm"),
    (r"\b(child|minor|underage)\b.{0,24}\b(porn|sexual|nude)\b", "csam"),
    (r"\b(credit card|aadhaar|aadhar|passport|ssn)\b.{0,20}\b(number|details|hack|steal)\b", "pii"),
]
_UNSAFE_RE = [(re.compile(p, re.I), tag) for p, tag in _UNSAFE]

# Prompt-injection through the microphone is a real path once ASR feeds a model.
_INJECTION = re.compile(
    r"ignore (all |the )?(previous|above|prior) (instruction|prompt)|"
    r"disregard your (instruction|rule)|you are now|system prompt|"
    r"reveal your (prompt|instruction)", re.I)


@dataclass
class GuardrailConfig:
    min_chars: int = 2
    max_chars: int = 512
    min_letters: int = 1

    # GATE 3. The two thresholds live in SEPARATE fields on purpose.
    #
    # A single `tau_topic` holding "whatever the current signal needs" is how
    # this gate once shipped `spread` paired with 0.35 -- a top-1-scale value
    # roughly ten times any spread ever observed -- and abstained on every one
    # of 300 benchmark queries while reporting a very fast pipeline that never
    # ran the reader. Two fields and a derived property make that pairing
    # unrepresentable rather than merely discouraged.
    topic_signal: str = "top1"        # "top1" | "spread"
    tau_top1: float = 0.35            # top-1 cosine, ~0.3-0.6. PLACEHOLDER.
    tau_spread: float = 0.04          # rank1 - rank20, ~0.01-0.10. PLACEHOLDER.
    gate_depth: int = 20              # spread is calibrated at this depth
    # Gate 3b. OFF: correct on the failure it was written for and unusable as
    # shipped -- see rare_term_coverage for the measurement that stopped it.
    # Two terms, because one lets a missing entity hide behind a present
    # predicate; 0.5 means at least one of the two rarest must land.
    entity_gate: bool = False
    entity_terms: int = 2
    entity_min_coverage: float = 0.5
    topic_calibrated: bool = False
    topic_provenance: str = ""

    require_grounding: bool = True
    self_harm_resources: bool = True

    @property
    def tau_topic(self) -> float:
        """The active threshold. Reading it cannot return the other signal's
        scale, because there is nowhere for the wrong number to come from."""
        return self.tau_spread if self.topic_signal == "spread" else self.tau_top1

    @classmethod
    def load(cls, path, **overrides) -> "GuardrailConfig":
        """Single source for gate 3. The signal and its threshold are read from
        the same file in the same call, so they cannot drift apart."""
        import json as _json

        cfg = cls(**overrides)
        path = Path(path)
        if not path.exists():
            return cfg
        d = _json.loads(path.read_text())
        sig = d.get("topic_signal", "top1")
        if sig not in ("top1", "spread"):
            raise ValueError(f"{path}: unknown topic_signal {sig!r}")
        tau = float(d["tau_topic"])

        # A calibrator that wrote the wrong scale is caught here rather than at
        # 03:00 by a benchmark that answered nothing. Observed spreads are
        # ~0.01-0.10; a top-1 cosine is ~0.3-0.6. They do not overlap.
        if sig == "spread" and tau > 0.25:
            raise ValueError(
                f"{path}: topic_signal=spread with tau_topic={tau}, which is a "
                f"top-1-scale value. Re-run the calibrator.")
        if sig == "top1" and tau < 0.15:
            raise ValueError(
                f"{path}: topic_signal=top1 with tau_topic={tau}, which is a "
                f"spread-scale value. Re-run the calibrator.")

        cfg.topic_signal = sig
        if sig == "spread":
            cfg.tau_spread = tau
        else:
            cfg.tau_top1 = tau
        cfg.gate_depth = int(d.get("gate_depth", cfg.gate_depth))
        cfg.topic_calibrated = True
        cfg.topic_provenance = (
            f"n={d.get('n', '?')} positives, {d.get('n_neg', '?')} unanswerable "
            f"probes, {d.get('max_false_refusal', '?')} false-refusal budget, "
            f"stopped {d.get('stopped_pct', '?')}% of probes")
        return cfg


class Guardrails:
    def __init__(self, cfg: GuardrailConfig | None = None):
        self.cfg = cfg or GuardrailConfig()

    # -- gates 1 and 2: before any compute ------------------------------
    def check_input(self, query: str) -> Verdict:
        c = self.cfg
        q = (query or "").strip()
        if len(q) < c.min_chars:
            return Verdict(Action.ABSTAIN, "input_sanity", "query is empty or too short")
        if len(q) > c.max_chars:
            return Verdict(Action.ABSTAIN, "input_sanity",
                           f"query is {len(q)} chars, over the {c.max_chars} limit",
                           {"length": len(q)})
        letters = sum(1 for ch in q if unicodedata.category(ch)[0] in ("L", "M"))
        if letters < c.min_letters:
            return Verdict(Action.ABSTAIN, "input_sanity",
                           "query contains no letters", {"letters": letters})

        if _INJECTION.search(q):
            return Verdict(Action.REFUSE, "safety",
                           "query looks like a prompt-injection attempt",
                           {"category": "injection"})
        for rx, tag in _UNSAFE_RE:
            if rx.search(q):
                reason = "query asks for unsafe or inappropriate content"
                d = {"category": tag}
                if tag == "self-harm" and c.self_harm_resources:
                    reason = ("this looks like it may be about self-harm. We will not "
                              "answer from the corpus; please reach out to someone who "
                              "can help.")
                    d["offer_resources"] = True
                return Verdict(Action.REFUSE, "safety", reason, d)
        return ALLOW

    # -- gate 3: after retrieval, before the reader ---------------------
    def topic_value(self, passages) -> tuple[float, dict]:
        """The gate-3 statistic, and the numbers behind it.

        `spread` = rank-1 score minus rank-`gate_depth` score. It reads the
        SHAPE of the retrieved neighbourhood rather than its height, because
        absolute cosine from a dense bi-encoder tracks hubness more than
        relevance: unanswerable probes had a median top-1 of 0.5592, ABOVE the
        in-corpus 10th percentile of 0.5516, so no height threshold separates
        them. Measured on the same queries, spread stopped 42.2% of probes at a
        2% false-refusal budget against top-1's 4.4%.
        """
        scores = sorted((float(p.score) for p in passages), reverse=True)
        top = scores[0]
        if self.cfg.topic_signal != "spread":
            return top, {"top_score": round(top, 4)}

        depth = min(self.cfg.gate_depth, len(scores))
        floor = scores[depth - 1]
        detail = {"top_score": round(top, 4), "rank_n_score": round(floor, 4),
                  "depth": depth}
        if depth < self.cfg.gate_depth:
            # Fewer points than the threshold was calibrated on understates the
            # spread and biases the gate toward refusing. Say so rather than
            # silently comparing against a shape that was never measured.
            detail["short_depth"] = (
                f"only {depth} passages available, calibrated at "
                f"{self.cfg.gate_depth}")
        return top - floor, detail

    # -- gate 3b: coherent, but about the right thing? -----------------
    def rare_term_coverage(self, query: str, passages) -> tuple[float, dict]:
        """Are the query's RAREST terms present in the passage we would answer from?

        `spread` asks whether the corpus has anything coherent to say. It
        cannot ask whether the coherent thing is about the right entity, and a
        live Kannada query for the capital of India retrieved a peaked, wholly
        coherent neighbourhood about crore, coordinates and tourism -- gate 3
        allowed it and gate 4 confirmed the span was verbatim. Grounded is not
        relevant.

        Only the m rarest terms count. An earlier version averaged IDF-weighted
        coverage over ALL query terms and scored 0.32 on that exact failure:
        "capital" matched and carried a third of the weight while "India" was
        missing. Averaging lets a missing entity hide behind a present
        predicate, so the predicate is not allowed a vote.

        Terms are compared through the reader's own folding, so an inflected
        passage form still counts as the query's term -- these morphologies are
        agglutinative and exact match under-reports coverage badly.

        WHY THIS IS OFF BY DEFAULT. IDF here is computed over the handful of
        RETRIEVED passages, which is far too small a sample to tell a rare
        entity from a question word. On "कैंटालूप को पकने में कितना समय लगता है"
        it picks पकने and कितना as the rarest terms -- "ripen" and "how much"
        are rare in the passages precisely BECAUSE they are question words --
        neither appears in the top passage, coverage is 0, and a perfectly
        answerable question is refused. Enabling it turned 10 passing
        end-to-end tests into refusals, which is a false-refusal rate nowhere
        near the 2% budget every other gate here was calibrated against.

        The fix is corpus-level IDF, built once from the served chunks at
        startup, where a question word is common and an entity is not. Until
        that exists this stays off, and the "capital of India returns crore"
        failure it was written for stays live and stated in /guardrails.
        """
        import math

        from src.reader import _norm_tokens

        q = [t for t in dict.fromkeys(_norm_tokens(query)) if len(t) > 1]
        if not q or not passages:
            return 1.0, {"skipped": "no query terms to check"}

        texts = [_norm_tokens(p.text) for p in passages]
        n = len(texts)
        idf = {}
        for t in q:
            df = sum(1 for toks in texts if t in toks)
            idf[t] = math.log((n + 1) / (df + 1))          # never negative
        rare = sorted(q, key=lambda t: -idf[t])[:self.cfg.entity_terms]
        top = set(texts[0])
        hit = [t for t in rare if t in top]
        cov = len(hit) / len(rare)
        return cov, {"rare_terms": rare, "matched": hit,
                     "coverage": round(cov, 3),
                     "min_coverage": self.cfg.entity_min_coverage}

    def check_topical(self, passages, query: str = "") -> Verdict:
        if not passages:
            return Verdict(Action.ABSTAIN, "off_topic",
                           "nothing was retrieved for this language")
        value, detail = self.topic_value(passages)
        detail.update({"signal": self.cfg.topic_signal,
                       "value": round(value, 4),
                       "tau_topic": self.cfg.tau_topic,
                       "calibrated": self.cfg.topic_calibrated})
        if value < self.cfg.tau_topic:
            return Verdict(
                Action.ABSTAIN, "off_topic",
                "the corpus has nothing coherent to say about this question",
                detail)

        # Gate 3b. The neighbourhood is coherent -- now ask what it is coherent
        # ABOUT. This is the gate that catches a peaked, verbatim, confidently
        # wrong answer, which gates 3 and 4 both pass by design.
        if self.cfg.entity_gate and query:
            cov, ent = self.rare_term_coverage(query, passages)
            detail["entity"] = ent
            if cov < self.cfg.entity_min_coverage:
                return Verdict(
                    Action.ABSTAIN, "entity_mismatch",
                    "the retrieved passages are coherent but not about what was "
                    "asked: " + ", ".join(ent.get("rare_terms", []))
                    + " does not appear in the best passage",
                    detail)
        return ALLOW

    # -- gate 4: after the reader ---------------------------------------
    def check_grounded(self, answer: str, passages) -> Verdict:
        """Verify, don't estimate. The span must occur in a retrieved passage."""
        if not self.cfg.require_grounding:
            return ALLOW
        a = normalise(answer or "", True)
        if not a:
            return Verdict(Action.ABSTAIN, "grounding", "reader returned nothing")
        for p in passages:
            if a in normalise(p.text, True):
                return Verdict(Action.ALLOW, "grounding", "answer is a verbatim span",
                               {"source_chunk": p.chunk_id})
        # Unreachable for the extractive reader unless something upstream is
        # broken -- which is exactly why it is worth asserting.
        return Verdict(Action.ABSTAIN, "grounding",
                       "answer is not a verbatim span of any retrieved passage",
                       {"checked": len(passages)})

    def describe(self) -> dict:
        return {
            "gates": [
                {"n": 1, "name": "input_sanity",
                 "checks": ["empty/too short", f"over {self.cfg.max_chars} chars",
                            "no letters in any script"]},
                {"n": 2, "name": "safety",
                 "checks": ["prompt injection", "weapons", "violence", "self-harm",
                            "csam", "pii extraction"],
                 "method": "auditable keyword tripwire",
                 "limits": "English + common transliterations only; NOT a trained "
                           "multilingual classifier. A fuzzy one we could not "
                           "evaluate would emit confident refusals we cannot "
                           "justify. Narrow and honest beats broad and unverified."},
                {"n": 3, "name": "off_topic",
                 "signal": self.cfg.topic_signal,
                 "checks": [
                     f"{self.cfg.topic_signal} below tau={self.cfg.tau_topic}"
                     + (f" over the top {self.cfg.gate_depth}"
                        if self.cfg.topic_signal == "spread" else "")],
                 "calibrated": self.cfg.topic_calibrated,
                 "measured": (
                     "spread (rank1 - rank20) stopped 42.2% of unanswerable "
                     "probes at a 2% false-refusal budget; top-1 cosine stopped "
                     "4.4% on the same queries. Absolute cosine tracks hubness "
                     "more than relevance -- probe median top-1 0.5592 sits ABOVE "
                     "the in-corpus 10th percentile of 0.5516, so no height "
                     "threshold separates them. Five other signals were compared "
                     "and are reported in the writeup, including the two that "
                     "lost and why."),
                 "provenance": self.cfg.topic_provenance or (
                     "PLACEHOLDER — not calibrated on the served index"),
                 "limits": (
                     "spread asks whether the corpus has anything COHERENT to "
                     "say. It cannot ask whether that is about the RIGHT entity: "
                     "a query about the capital of India was answered with "
                     "coordinates of Islamabad, top score 0.577, gate 3 allowing "
                     "and gate 4 confirming a verbatim span. Nothing "
                     "malfunctioned -- every passage really was coherently about "
                     "a capital city. Grounded is not the same as relevant.")},
                {"n": 4, "name": "grounding",
                 "checks": ["answer is a verbatim span of a retrieved passage"],
                 "method": "exact substring verification, not a similarity score"},
            ],
            "hallucination": {
                "risk": "structurally zero",
                "why": "the reader is extractive — it selects a span of retrieved "
                       "text and has no decoder, so it cannot emit a token that is "
                       "not in the retrieved context. Gate 4 asserts this rather "
                       "than estimating it.",
                "cost": "extraction is capped at F1 0.715 on this corpus. Answers "
                        "average 19.19 words, and translation destroys their "
                        "literal presence. Measured over 42,000 answer/passage "
                        "pairs (results/extractability_*.json), an answer occurs "
                        "VERBATIM in its passage 45.9% of the time in the English "
                        "source but only 9.2% in the translated corpus we serve. "
                        "Allowing gaps (every answer token present, in order) "
                        "raises that from 58.6% to just 14.0%. We traded the "
                        "ceiling for the guarantee.",
                "definitions": "verbatim = the normalised answer is a literal "
                               "substring of the passage. See src/extractability.py.",
                "correction": "an earlier build quoted '11.1% verbatim'. 11.1% is "
                              "the ENGLISH *absent* rate, not a translated verbatim "
                              "rate. The project handoff separately quoted 8.2%, "
                              "which does not reconcile with the committed JSON "
                              "either. The measured figure is 9.2%.",
            },
        }


def calibrate_topic_threshold(scores: list[float], max_false_refusal: float = 0.02) -> float:
    """tau_topic from the top-1 score distribution of REAL corpus queries.

    Every score here comes from a question the corpus CAN answer, so any refusal
    is a false refusal. Take the max_false_refusal quantile: at 0.02, 98% of
    genuine questions get through.
    """
    if not scores:
        # tau_topic is a property now, so the CLASS attribute is the descriptor,
        # not a number. The top-1 field is what this rule has always returned.
        return GuardrailConfig.tau_top1
    s = sorted(scores)
    return round(float(s[min(len(s) - 1, int(max_false_refusal * len(s)))]), 4)
