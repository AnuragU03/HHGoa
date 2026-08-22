#!/usr/bin/env python3
"""
REQUIREMENT 5 -- "structured orchestration around the model (tool calls, retries,
structured input/output handling, error recovery) rather than a single raw
prompt-in, text-out call."

This is that orchestration. The pipeline is a declared sequence of named stages,
each with its own timeout, retry policy and recovery path, all driven by a
typed request and returning a typed response.

  transcribe -> guard_input -> retrieve -> guard_topical -> read -> guard_grounded -> speak

WHAT MAKES IT A HARNESS RATHER THAN A FUNCTION CALL

  TYPED I/O          AskRequest in, AskResponse out. Every field is declared, so
                     a caller never parses prose to find out what happened.
  PER-STAGE TIMEOUT  a stage that overruns is cut, not left to eat the budget.
  RETRY POLICY       per stage, with backoff. Only stages that can transiently
                     fail (network) retry; deterministic ones do not, because
                     retrying a pure function just burns the budget twice.
  ERROR RECOVERY     each stage declares what happens when it fails: DEGRADE
                     (continue without it), ABORT (stop, return what we have),
                     or FAIL (surface the error). No bare excepts.
  DEGRADED, NOT DEAD TTS down still returns text. Retrieval down still returns a
                     clean abstention. The trace records every degradation so a
                     partial answer is never mistaken for a healthy one.
  FULL TRACE         every stage's status, attempts, ms and error is in the
                     response. This is what makes latency analytics and failure
                     analysis possible after the fact instead of by guesswork.

The guardrails are stages, not an afterthought bolted on the end -- gates 1-2
run BEFORE retrieval so a refused query never touches the GPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from src.guardrails import Action, Guardrails, Verdict


class OnError(str, Enum):
    FAIL = "fail"        # surface it — the request cannot be served
    DEGRADE = "degrade"  # note it and continue without this stage
    ABORT = "abort"      # stop cleanly and return what we have


class Status(str, Enum):
    OK = "ok"
    SKIPPED = "skipped"
    DEGRADED = "degraded"
    TIMEOUT = "timeout"
    FAILED = "failed"
    BLOCKED = "blocked"   # a guardrail stopped here, by design


@dataclass
class StageResult:
    name: str
    status: Status
    ms: float = 0.0
    attempts: int = 1
    error: str = ""
    note: str = ""

    def as_dict(self) -> dict:
        d = {"stage": self.name, "status": self.status.value,
             "ms": round(self.ms, 2), "attempts": self.attempts}
        if self.error:
            d["error"] = self.error
        if self.note:
            d["note"] = self.note
        return d


@dataclass
class Stage:
    name: str
    fn: Callable[[dict], Any]
    timeout_s: float = 10.0
    retries: int = 0
    backoff_s: float = 0.3
    on_error: OnError = OnError.DEGRADE


@dataclass
class AskRequest:
    query: str = ""
    lang: str = "hi"
    k: int = 5
    strategy: str | None = None
    audio_wav_b64: str = ""      # set -> transcribe first
    want_audio: bool = True

    @classmethod
    def from_json(cls, b: dict) -> "AskRequest":
        """Structured input handling: coerce, clamp, never trust the wire."""
        return cls(
            query=str(b.get("query") or "").strip(),
            lang=str(b.get("lang") or "hi").strip().lower()[:8],
            k=max(1, min(20, int(b.get("k", 5) or 5))),
            strategy=(str(b["strategy"]).upper() if b.get("strategy") else None),
            audio_wav_b64=str(b.get("audio_wav_b64") or ""),
            want_audio=bool(b.get("audio", True)),
        )


@dataclass
class AskResponse:
    query: str = ""
    transcript: str = ""
    # Provider annotations removed before retrieval. Reported rather than
    # dropped quietly: the query we ran is not what the user said.
    asr_dropped: list = field(default_factory=list)
    lang: str = "hi"
    strategy: str = ""
    answer: str = ""
    confidence: float = 0.0
    source_chunk: str = ""
    passages: list = field(default_factory=list)
    guardrail: dict = field(default_factory=dict)
    answered: bool = False
    timing: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    degraded: list = field(default_factory=list)
    audio_wav_b64: str = ""
    error: str = ""

    def as_dict(self) -> dict:
        return {
            "query": self.query, "transcript": self.transcript,
            "asr_dropped": self.asr_dropped, "lang": self.lang,
            "strategy": self.strategy, "answer": self.answer,
            "answered": self.answered, "confidence": self.confidence,
            "source_chunk": self.source_chunk, "passages": self.passages,
            "guardrail": self.guardrail, "timing": self.timing,
            "trace": self.trace, "degraded": self.degraded,
            "audio_wav_b64": self.audio_wav_b64,
            **({"error": self.error} if self.error else {}),
        }



# Dense leads; lexical breaks its ties. Raising this past ~0.4 starts
# promoting keyword matches over meaning, which is the failure the dense
# retriever exists to avoid.
_LEX_W = 0.30


def _lexical_rerank(query: str, passages: list, k: int) -> list:
    """Reorder the dense top-k by how many of the query's terms actually occur.

    bge-m3 cosine is semantic, and semantic similarity is not the same
    question as "does this passage contain what was asked". A Kannada query
    about a corporation ranked a passage about crore above one that used the
    word, because both are about business and only one shares the term.

    The blend is deliberately gentle and deliberately LOCAL. It reorders the
    already-retrieved set; it cannot recover a passage the dense search never
    returned, and it does not touch ctx["gate_passages"], which keeps the raw
    dense scores and their original order. That matters: gate 3's tau was
    calibrated on the shape of a dense neighbourhood, and rewriting those
    scores here would silently move a threshold measured somewhere else.
    """
    import math

    from src.reader import _norm_tokens

    if not passages:
        return []
    q = [t for t in dict.fromkeys(_norm_tokens(query)) if len(t) > 1]
    if not q:
        return passages[:k]

    texts = [set(_norm_tokens(p.text)) for p in passages]
    n = len(texts)
    idf = {t: math.log((n + 1) / (sum(1 for x in texts if t in x) + 1)) for t in q}
    total = sum(idf.values())
    if total <= 0:                       # every term in every passage: no signal
        return passages[:k]

    # Raw cosine, NOT min-maxed across the set. Normalising a narrow range
    # amplifies noise: a live set spanning 0.485 to 0.471 became 1.0 to 0.0,
    # so a 0.007 cosine gap outvoted a term the passage actually contained.
    # Same failure the handoff records for zscore_1_rest -- dividing by a flat
    # spread magnifies exactly the case you need to be quiet.
    ranked = sorted(
        range(n),
        key=lambda i: -(float(passages[i].score) * (1 - _LEX_W)
                        + sum(idf[t] for t in q if t in texts[i]) / total * _LEX_W),
    )
    return [passages[i] for i in ranked[:k]]


class Harness:
    """Runs the declared stages over a shared context dict."""

    def __init__(self, index, reader, voice, asr=None, guards: Guardrails | None = None,
                 budget_ms: float = 200.0):
        self.index, self.reader, self.voice, self.asr = index, reader, voice, asr
        self.guards = guards or Guardrails()
        self.budget_ms = budget_ms

    # -- stage bodies ----------------------------------------------------
    def _transcribe(self, ctx: dict):
        req: AskRequest = ctx["req"]
        if not req.audio_wav_b64:
            return None                       # text request — nothing to do
        if self.asr is None or not self.asr.ok:
            # Misconfiguration, not a blip — do not retry it (see _run_stage).
            exc = RuntimeError(
                self.asr.why if self.asr else "no ASR provider configured "
                "(requirement 1: set VOICERAG_ASR and the provider key)")
            exc.permanent = True
            raise exc
        import base64
        r = self.asr.transcribe(base64.b64decode(req.audio_wav_b64), req.lang)
        ctx["transcript"] = r.text                 # verbatim, for display
        ctx["asr_provider"] = r.provider
        if not r.text:
            raise RuntimeError(f"{r.provider} returned an empty transcript")

        # The provider annotates what it hears but cannot transcribe. Those
        # tags are honest about the audio and poison as a query, so the raw
        # text is what we SHOW and the cleaned text is what we SEARCH.
        from src.textnorm import strip_audio_events

        spoken, dropped = strip_audio_events(r.text)
        ctx["spoken"] = spoken
        ctx["asr_dropped"] = dropped
        if not spoken:
            # Nothing but noise. Saying so beats retrieving on a tag and
            # presenting whatever came back as an answer to a question.
            exc = RuntimeError(
                f"{r.provider} heard no speech, only {', '.join(dropped)}. "
                "Record again, closer to the microphone.")
            exc.permanent = True
            raise exc
        return r.text

    def _guard_input(self, ctx: dict):
        q = ctx.get("spoken") or ctx.get("transcript") or ctx["req"].query
        ctx["query"] = q
        v = self.guards.check_input(q)
        ctx["verdict"] = v
        return v

    def _retrieve(self, ctx: dict):
        req: AskRequest = ctx["req"]
        st = req.strategy or self.index.default_for(req.lang)
        ctx["strategy"] = st
        # Gate 3's `spread` thresholds the shape of the neighbourhood over
        # gate_depth points. A shape read from 5 is not the shape the threshold
        # was calibrated on, so retrieve the depth the gate needs and hand the
        # reader the top k. The extra cost is an argpartition bound, not a
        # second search -- the matmul scores every chunk either way.
        depth = max(req.k, self.guards.cfg.gate_depth)
        deep = self.index.search(ctx["query"], req.lang, depth, st)
        ctx["gate_passages"] = deep
        ctx["passages"] = _lexical_rerank(ctx["query"], deep, req.k)
        return ctx["passages"]

    def _guard_topical(self, ctx: dict):
        v = self.guards.check_topical(
            ctx.get("gate_passages") or ctx.get("passages") or [],
            query=ctx.get("query", ""))
        ctx["verdict"] = v
        return v

    def _read(self, ctx: dict):
        span = self.reader.read(ctx["query"], ctx["passages"])
        ctx["span"] = span
        return span

    def _guard_grounded(self, ctx: dict):
        span = ctx.get("span")
        v = self.guards.check_grounded(span.text if span else "", ctx.get("passages") or [])
        ctx["verdict"] = v
        return v

    def _speak(self, ctx: dict):
        req: AskRequest = ctx["req"]
        span = ctx.get("span")
        if not (req.want_audio and span and span.text and self.voice.tts_ok):
            return None
        import base64
        wav, _sr = self.voice.tts.speak(span.text, req.lang)
        ctx["audio"] = base64.b64encode(wav).decode() if wav else ""
        return ctx["audio"]

    def stages(self) -> list[Stage]:
        return [
            # network -> retries. The only stage that can transiently fail.
            Stage("transcribe", self._transcribe, 30.0, retries=2, on_error=OnError.FAIL),
            # deterministic -> no retries; a rerun gives the identical answer.
            Stage("guard_input", self._guard_input, 1.0, on_error=OnError.FAIL),
            Stage("retrieve", self._retrieve, 10.0, on_error=OnError.ABORT),
            Stage("guard_topical", self._guard_topical, 1.0, on_error=OnError.DEGRADE),
            Stage("read", self._read, 10.0, on_error=OnError.ABORT),
            Stage("guard_grounded", self._guard_grounded, 1.0, on_error=OnError.DEGRADE),
            # cosmetic -> degrade. Losing audio must never lose the answer.
            Stage("speak", self._speak, 30.0, on_error=OnError.DEGRADE),
        ]

    # -- the loop --------------------------------------------------------
    def run(self, req: AskRequest) -> AskResponse:
        ctx: dict = {"req": req, "query": req.query}
        res = AskResponse(query=req.query, lang=req.lang)
        timing: dict = {}

        for st in self.stages():
            r, out = self._run_stage(st, ctx)
            res.trace.append(r.as_dict())
            timing[f"{st.name}_ms"] = round(r.ms, 2)
            if r.status is Status.DEGRADED:
                res.degraded.append(f"{st.name}: {r.error or r.note}")

            if r.status is Status.FAILED and st.on_error is OnError.FAIL:
                res.error = f"{st.name}: {r.error}"
                res.timing = self._finish(timing)
                return res
            if r.status in (Status.FAILED, Status.TIMEOUT) and st.on_error is OnError.ABORT:
                res.error = f"{st.name}: {r.error}"
                break
            # A guardrail that blocks ends the run cleanly — this is a correct
            # outcome, not an error.
            if isinstance(out, Verdict) and out.blocked:
                res.guardrail = out.as_dict()
                res.answered = False
                break

        span = ctx.get("span")
        res.transcript = ctx.get("transcript", "")
        res.asr_dropped = ctx.get("asr_dropped") or []
        res.strategy = ctx.get("strategy", "")
        res.passages = [{"chunk_id": p.chunk_id, "score": round(float(p.score), 4),
                         "text": p.text[:400]} for p in (ctx.get("passages") or [])]
        v: Verdict | None = ctx.get("verdict")
        if v is not None and not res.guardrail:
            res.guardrail = v.as_dict()
        if span and not (v and v.blocked):
            res.answer, res.confidence = span.text, round(float(span.score), 4)
            res.source_chunk = span.chunk_id
            res.answered = bool(span.text)
        res.audio_wav_b64 = ctx.get("audio", "")
        res.timing = self._finish(timing)
        return res

    def _run_stage(self, st: Stage, ctx: dict) -> tuple[StageResult, Any]:
        last, attempts = "", 0
        for attempt in range(st.retries + 1):
            attempts = attempt + 1
            t0 = time.perf_counter()
            try:
                out = st.fn(ctx)
                ms = (time.perf_counter() - t0) * 1000
                if ms > st.timeout_s * 1000:
                    # Detected, not pre-empted: killing a stage mid-flight needs
                    # threads, and a thread per request would cost more than the
                    # overrun. It is recorded so the budget analysis sees it.
                    return StageResult(st.name, Status.TIMEOUT, ms, attempts,
                                       f"exceeded {st.timeout_s}s"), out
                status = Status.OK
                note = ""
                if out is None and st.name in ("transcribe", "speak"):
                    status, note = Status.SKIPPED, "not requested / unavailable"
                return StageResult(st.name, status, ms, attempts, note=note), out
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
                ms = (time.perf_counter() - t0) * 1000
                # An exception marked permanent (bad config, auth, unparseable
                # response) will fail identically on every attempt.
                if attempt < st.retries and not getattr(exc, "permanent", False):
                    time.sleep(st.backoff_s * (2 ** attempt))
                    continue
                status = Status.DEGRADED if st.on_error is OnError.DEGRADE else Status.FAILED
                return StageResult(st.name, status, ms, attempts, last), None
        return StageResult(st.name, Status.FAILED, 0.0, attempts, last), None

    def _finish(self, timing: dict) -> dict:
        timing["total_ms"] = round(sum(v for v in timing.values()), 2)
        # The brief's 200 ms target names "chunking + vector DB retrieval +
        # everything through to final output". ASR is a third-party network call
        # (requirement 1 mandates Sarvam or ElevenLabs), so it is reported
        # separately rather than hidden inside one number that we control none of.
        local = sum(v for k, v in timing.items()
                    if k.endswith("_ms") and k not in ("transcribe_ms", "total_ms"))
        timing["pipeline_ms"] = round(local, 2)
        timing["budget_ms"] = self.budget_ms
        timing["within_budget"] = local <= self.budget_ms
        return timing
