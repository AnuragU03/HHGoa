#!/usr/bin/env python3
"""
Speech in, speech out, for all 14 languages.

SPEECH-TO-TEXT IS **NOT** DONE HERE -- SEE src/asr_api.py
--------------------------------------------------------
Requirement 1 of the brief: "Use either Sarvam or ElevenLabs for voice-to-text.
Pick one." The MMS ASR class below is therefore NOT used in the served path.
VoiceStack.load() defaults to tts_only=True, and serve.py wires the cloud
provider instead. MMS ASR is kept only as an offline reference to measure the
cloud provider's transcripts against.

The brief specifies the speech-to-TEXT provider and says nothing about speech
synthesis, so TTS stays local:

  TTS  facebook/mms-tts-{iso3}    one small VITS model per language (~145 MB)

TTS model choice is driven by coverage: it is the only family covering all 14
(Whisper-adjacent stacks miss Assamese, Odia and Sanskrit), and a 14-language
brief answered in 11 languages is a failed brief.

MMS ISO-3 codes are not our ISO-2 codes and are not guessable (Nepali is `npi`,
Odia is `ory`, Assamese is `asm`), so the mapping is explicit below.

EVERYTHING DEGRADES INSTEAD OF CRASHING. If a model is missing or torch is
absent, the backend reports unavailable and the pipeline runs text-only. A demo
that answers in text beats a demo that 500s.
"""
from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass, field

from src.schema_utils import pick_device

# ISO-2 (ours) -> ISO-3 (MMS). Checked against the MMS language list; the four
# that differ from a naive 3-letter guess are marked.
MMS_LANG = {
    "as": "asm",   # not "ass"
    "bn": "ben",
    "gu": "guj",
    "hi": "hin",
    "kn": "kan",
    "ml": "mal",
    "mr": "mar",
    "ne": "npi",   # not "nep"
    "or": "ory",   # not "odi"
    "pa": "pan",
    "sa": "san",
    "ta": "tam",
    "te": "tel",
    "ur": "urd",
    "en": "eng",
}


@dataclass
class Timing:
    """Every stage timed separately. A single end-to-end number hides which part
    of the budget the voice layer actually spends."""
    asr_ms: float = 0.0
    retrieve_ms: float = 0.0
    read_ms: float = 0.0
    tts_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.asr_ms + self.retrieve_ms + self.read_ms + self.tts_ms

    def as_dict(self) -> dict:
        return {"asr_ms": round(self.asr_ms, 1), "retrieve_ms": round(self.retrieve_ms, 1),
                "read_ms": round(self.read_ms, 1), "tts_ms": round(self.tts_ms, 1),
                "total_ms": round(self.total_ms, 1)}


# ------------------------------------------------------------------ ASR

class ASR:
    """MMS-1b-all. One model; the language adapter is swapped per request."""

    def __init__(self, model_path: str | None = None, device: str | None = None):
        self.ok, self.why, self._cur = False, "not loaded", None
        try:
            import torch
            from transformers import AutoProcessor, Wav2Vec2ForCTC
        except Exception as exc:
            self.why = f"transformers/torch unavailable: {exc}"
            return
        try:
            mp = model_path or "facebook/mms-1b-all"
            self.torch = torch
            self.device = pick_device(device)
            self.proc = AutoProcessor.from_pretrained(mp)
            self.model = Wav2Vec2ForCTC.from_pretrained(mp).to(self.device).eval()
            self.ok = True
            self.why = f"mms-1b-all on {self.device}"
        except Exception as exc:
            self.why = f"load failed: {exc}"

    def _select(self, lang: str) -> None:
        iso3 = MMS_LANG.get(lang, "eng")
        if iso3 == self._cur:
            return
        # load_adapter downloads ~2 MB per language on first use, then caches.
        self.proc.tokenizer.set_target_lang(iso3)
        self.model.load_adapter(iso3)
        self._cur = iso3

    def transcribe(self, audio, sr: int, lang: str) -> str:
        if not self.ok:
            return ""
        torch = self.torch
        self._select(lang)
        if sr != 16000:
            audio = _resample(audio, sr, 16000)
        enc = self.proc(audio, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**enc).logits
        return self.proc.batch_decode(logits.argmax(-1).cpu().numpy())[0].strip()


# ------------------------------------------------------------------ TTS

class TTS:
    """One small VITS per language, loaded lazily and cached. Loading all 14 up
    front would be ~2 GB of the 32 GB slice for models that are mostly idle."""

    def __init__(self, device: str | None = None, cache_size: int = 4):
        self.ok, self.why = False, "not loaded"
        self._models: dict = {}
        self._order: list[str] = []
        self.cache_size = cache_size
        try:
            import torch
            from transformers import VitsModel  # noqa: F401
            self.torch = torch
            self.device = pick_device(device)
            self.ok = True
            self.why = f"mms-tts on {self.device} (lazy per language)"
        except Exception as exc:
            self.why = f"transformers/torch unavailable: {exc}"

    def _get(self, lang: str):
        iso3 = MMS_LANG.get(lang, "eng")
        if iso3 in self._models:
            return self._models[iso3]
        from transformers import AutoTokenizer, VitsModel
        name = f"facebook/mms-tts-{iso3}"
        pair = (AutoTokenizer.from_pretrained(name),
                VitsModel.from_pretrained(name).to(self.device).eval())
        self._models[iso3] = pair
        self._order.append(iso3)
        while len(self._order) > self.cache_size:
            self._models.pop(self._order.pop(0), None)
        return pair

    def speak(self, text: str, lang: str) -> tuple[bytes, int]:
        """-> (wav bytes, sample rate). Empty bytes if unavailable."""
        if not self.ok or not text.strip():
            return b"", 16000
        try:
            tok, model = self._get(lang)
            enc = tok(text, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                wav = model(**enc).waveform[0].float().cpu().numpy()
            return _to_wav(wav, model.config.sampling_rate), model.config.sampling_rate
        except Exception:
            return b"", 16000


# ------------------------------------------------------------------ audio utils

def _resample(x, src: int, dst: int):
    """Linear resample. No scipy dependency -- MMS wants 16 kHz and browsers
    hand over 44.1/48 kHz, so this runs on every request and must not add a
    package the pod may not have."""
    import numpy as np
    if src == dst:
        return x
    n = int(round(len(x) * dst / src))
    if n <= 1:
        return np.zeros(0, dtype="float32")
    idx = np.linspace(0, len(x) - 1, n)
    return np.interp(idx, np.arange(len(x)), x).astype("float32")


def _to_wav(samples, sr: int) -> bytes:
    import numpy as np
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def read_wav(data: bytes):
    """-> (float32 mono samples, sample rate)."""
    import numpy as np
    with wave.open(io.BytesIO(data), "rb") as w:
        sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    dtype = {1: np.int8, 2: "<i2", 4: "<i4"}.get(sw, "<i2")
    x = np.frombuffer(raw, dtype=dtype).astype("float32")
    x /= float(2 ** (8 * sw - 1))
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


@dataclass
class VoiceStack:
    """ASR + TTS with their availability reported honestly."""
    asr: ASR | None = None
    tts: TTS | None = None
    notes: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, enable: bool = True, tts_only: bool = True) -> "VoiceStack":
        """tts_only defaults to True: REQUIREMENT 1 mandates Sarvam or
        ElevenLabs for speech-to-text, so the local MMS ASR must not be loaded
        in the served path. It is kept in this module only as an offline
        reference for measuring the cloud provider against."""
        if not enable:
            return cls(notes=["voice disabled by flag -- text only"])
        t0 = time.time()
        t = TTS()
        a = None if tts_only else ASR()
        return cls(asr=a, tts=t,
                   notes=([f"TTS: {t.why}"] +
                          ([f"ASR: {a.why}"] if a else
                           ["ASR: cloud provider (requirement 1) — see /harness"]) +
                          [f"loaded in {time.time()-t0:.1f}s"]))

    @property
    def asr_ok(self) -> bool:
        return bool(self.asr and self.asr.ok)

    @property
    def tts_ok(self) -> bool:
        return bool(self.tts and self.tts.ok)
