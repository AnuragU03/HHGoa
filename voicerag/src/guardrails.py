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
    # PLACEHOLDER until calibrate_topic_threshold() is run on the served index.
    tau_topic: float = 0.35
    tau_topic_calibrated: bool = False
    require_grounding: bool = True
    self_harm_resources: bool = True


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
    def check_topical(self, passages) -> Verdict:
        if not passages:
            return Verdict(Action.ABSTAIN, "off_topic",
                           "nothing was retrieved for this language")
        top = max(float(p.score) for p in passages)
        if top < self.cfg.tau_topic:
            return Verdict(
                Action.ABSTAIN, "off_topic",
                "no passage in the corpus is close enough to this question",
                {"top_score": round(top, 4), "tau_topic": self.cfg.tau_topic,
                 "calibrated": self.cfg.tau_topic_calibrated})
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
                 "checks": [f"top retrieval score below tau_topic={self.cfg.tau_topic}"],
                 "calibrated": self.cfg.tau_topic_calibrated,
                 "note": ("CALIBRATED on real corpus queries"
                          if self.cfg.tau_topic_calibrated else
                          "PLACEHOLDER — run calibrate_topic_threshold()")},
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
                "cost": "extraction is capped at F1 0.715 on this corpus: answers "
                        "average 19.2 words and only 11.1% appear verbatim. We "
                        "traded the ceiling for the guarantee.",
            },
        }


def calibrate_topic_threshold(scores: list[float], max_false_refusal: float = 0.02) -> float:
    """tau_topic from the top-1 score distribution of REAL corpus queries.

    Every score here comes from a question the corpus CAN answer, so any refusal
    is a false refusal. Take the max_false_refusal quantile: at 0.02, 98% of
    genuine questions get through.
    """
    if not scores:
        return GuardrailConfig.tau_topic
    s = sorted(scores)
    return round(float(s[min(len(s) - 1, int(max_false_refusal * len(s)))]), 4)
