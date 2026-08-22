#!/usr/bin/env python3
"""
Can this machine reach the mandated speech-to-text provider?

RUN THIS BEFORE ANY MORE LATENCY WORK. It is a ten-second test that decides
where the system lives:

  pod CAN reach Sarvam   -> stay on the pod. Query embedding was a few ms on the
                            GPU, the 200 ms budget is trivially met, and the
                            whole CPU-latency problem disappears.
  pod CANNOT reach it    -> the pod cannot satisfy requirement 1 at all, whatever
                            its GPU does, and serving has to move.

Requirement 1 mandates Sarvam or ElevenLabs -- both cloud APIs. A GPU that
cannot reach them is a GPU that cannot run this system.

No API key needed. A 401/403 is a PASS: it proves the TCP connection, the TLS
handshake and the HTTP round trip all worked, which is the only thing in
question here. Only a DNS failure, a refused connection or a timeout is a fail.

  python scripts/check_egress.py
"""
from __future__ import annotations

import json
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request

TARGETS = [
    ("Sarvam (requirement 1)", "api.sarvam.ai", "https://api.sarvam.ai/speech-to-text"),
    ("ElevenLabs (requirement 1)", "api.elevenlabs.io",
     "https://api.elevenlabs.io/v1/speech-to-text"),
    ("HuggingFace (models/data)", "huggingface.co", "https://huggingface.co/api/models"),
    ("PyPI (packages)", "pypi.org", "https://pypi.org/simple/"),
]


def probe(name: str, host: str, url: str, timeout: float = 8.0) -> dict:
    r: dict = {"name": name, "host": host}

    t0 = time.perf_counter()
    try:
        ip = socket.gethostbyname(host)
        r["dns"] = ip
        r["dns_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    except Exception as exc:
        r.update(dns=None, ok=False, stage="DNS", error=str(exc))
        return r

    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, 443), timeout=timeout) as sock:
            with ssl.create_default_context().wrap_socket(sock, server_hostname=host):
                pass
        r["tls_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    except Exception as exc:
        r.update(ok=False, stage="TCP/TLS", error=str(exc))
        return r

    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, method="GET",
                                     headers={"User-Agent": "voicerag-egress-check"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            r.update(ok=True, stage="HTTP", status=resp.status)
    except urllib.error.HTTPError as e:
        # 401/403/404/405 all mean we REACHED it. That is the whole question.
        r.update(ok=True, stage="HTTP", status=e.code,
                 note="auth/method error — reachability confirmed")
    except Exception as exc:
        r.update(ok=False, stage="HTTP", error=str(exc))
        return r
    r["http_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return r


def main() -> int:
    print(f"host: {socket.gethostname()}\n")
    print(f"{'target':30s}{'result':>10}{'stage':>10}   detail")
    print("-" * 78)

    out = []
    for name, host, url in TARGETS:
        r = probe(name, host, url)
        out.append(r)
        mark = "REACHABLE" if r.get("ok") else "BLOCKED"
        detail = (f"HTTP {r.get('status')} in {r.get('http_ms', 0):.0f} ms"
                  if r.get("ok") else str(r.get("error", ""))[:44])
        print(f"{name:30s}{mark:>10}{r.get('stage', '?'):>10}   {detail}")

    stt = [r for r in out if "requirement 1" in r["name"]]
    reachable = [r for r in stt if r.get("ok")]

    print(f"\n{'='*78}\nVERDICT\n{'='*78}")
    if reachable:
        names = ", ".join(r["name"].split(" (")[0] for r in reachable)
        print(f"  {names} REACHABLE from this machine.")
        print("\n  If this is the GPU pod: STAY THERE. Query embedding was a few ms")
        print("  on the GPU, so the 200 ms budget is met with room to spare and the")
        print("  whole CPU-quantisation problem goes away. Serve from the pod and")
        print("  expose it with a tunnel.")
    else:
        print("  NEITHER Sarvam NOR ElevenLabs is reachable from this machine.")
        print("\n  This machine CANNOT satisfy requirement 1, whatever its GPU does.")
        print("  Speech-to-text must run somewhere with egress. Options:")
        print("    - serve the whole pipeline from a machine that has egress")
        print("    - or transcribe client-side (the browser calls Sarvam directly")
        print("      with a short-lived key) and post the TEXT to this pipeline")

    hf = next((r for r in out if "HuggingFace" in r["name"]), {})
    if not hf.get("ok"):
        print("\n  ALSO: HuggingFace is unreachable — models and data cannot be")
        print("  downloaded here. Anything not already cached must be copied in.")

    p = "egress_check.json"
    with open(p, "w") as f:
        json.dump({"host": socket.gethostname(), "targets": out}, f, indent=2)
    print(f"\n==> wrote {p}")
    return 0 if reachable else 1


if __name__ == "__main__":
    sys.exit(main())
