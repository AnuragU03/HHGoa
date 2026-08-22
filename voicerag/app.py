#!/usr/bin/env python3
"""Hugging Face Space entrypoint, Gradio SDK.

WHY GRADIO AND NOT DOCKER
-------------------------
The Docker SDK is a PRO feature. The Gradio SDK is free, and Gradio is itself
built on FastAPI -- so the real application mounts into the same process
untouched. `src/serve.py:bootstrap` returns the FastAPI app that `main()` would
have handed to uvicorn; the only thing that changes is who owns the port.
Nothing below the HTTP layer knows it is running here.

The Gradio panel at /gradio is not the demo. The demo is the page `serve.py`
serves at `/`, and the Vercel front end that drives the same API. The panel
exists so the Space is unambiguously a Gradio app to the platform, and so
`/gradio` is a usable fallback if the Vercel origin is misconfigured.

WHAT THIS COSTS versus the Dockerfile
-------------------------------------
The Dockerfile baked bge-m3 and the MMS voices into the image, so a cold start
was fast. Here they download on first boot, which is why a woken Space takes a
couple of minutes before its first answer. The Dockerfile is kept in the repo
for anyone running this on Cloud Run or a PRO account, where it is the better
option.

Configuration is environment variables -- see deploy/boot.py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("VOICERAG_ROOT", str(Path(__file__).resolve().parent / "data"))
os.environ.setdefault("VOICERAG_ASR", "elevenlabs")
# ZeroGPU enables a CUDA *emulation* outside @spaces.GPU, so
# torch.cuda.is_available() is True while no real GPU is attached.
# Autodetect would place bge-m3 somewhere it cannot run. See
# src/schema_utils.py:pick_device.
os.environ.setdefault("VOICERAG_DEVICE", "cpu")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")

# ZeroGPU refuses to start a Space with no @spaces.GPU function and restarts it
# -- the second process then dies on "address already in use", which is what the
# port-7860 crash actually was. Quota is billed per *call*, not per declaration,
# so declaring one function and never calling it satisfies the check at zero
# cost and leaves the served pipeline on CPU exactly as before. Nothing in the
# request path reaches this; it exists so the platform's startup scan finds it.
try:
    import spaces  # noqa: E402  -- preinstalled on ZeroGPU hardware

    @spaces.GPU(duration=10)
    def _gpu_probe() -> str:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
except Exception as exc:  # noqa: BLE001  -- absent off-Space; nothing to satisfy
    print(f"!! spaces package unavailable ({type(exc).__name__}); "
          "fine off-Space, fatal on ZeroGPU")

from deploy.boot import build_cmd, fetch_index  # noqa: E402
from src.serve import STATE, bootstrap, parser  # noqa: E402

PORT = int(os.environ.get("PORT", "7860"))


def build():
    fetch_index()

    if not os.environ.get("ELEVENLABS_API_KEY"):
        # Not fatal. Requirements 2-6 are the text path and stay up; /health
        # reports asr:false so the gap is visible rather than silent.
        print("!! ELEVENLABS_API_KEY unset — voice input will return an error")

    # One source for the flags, shared with the Docker entrypoint, so the two
    # hosts cannot drift into serving different configurations.
    argv = build_cmd({**os.environ, "PORT": str(PORT)})[2:]
    print("==> serve.py", " ".join(argv), flush=True)
    return bootstrap(parser().parse_args(argv))


app = build()

# Set VOICERAG_NO_GRADIO=1 to skip the console. The SSR crash below is fixed,
# but the console is the only optional part of this file -- so if it ever
# breaks the boot again, this drops it without a deploy. The API is the
# product either way.
try:
    if os.environ.get("VOICERAG_NO_GRADIO", "").strip():
        raise RuntimeError("disabled by VOICERAG_NO_GRADIO")

    # Gradio 5 defaults to SSR: mounting spawns a Node server that takes the
    # PUBLIC port and proxies to Python behind it. That is fine when gradio
    # owns the app, and fatal here -- it grabbed 7860 before uvicorn could,
    # which is the whole "[Errno 98] address already in use" crash. Set before
    # the import, so gradio never reads the default. FastAPI owns the port;
    # the console is a passenger.
    os.environ["GRADIO_SSR_MODE"] = "false"
    import gradio as gr

    langs = sorted(STATE["index"].langs) if STATE.get("index") else []

    def ask(query: str, lang: str):
        from src.harness import AskRequest

        out = STATE["harness"].run(
            AskRequest(query=query or "", lang=lang or (langs[0] if langs else "hi"),
                       want_audio=False)).as_dict()
        g = out.get("guardrail") or {}
        verdict = "answered" if out.get("answered") else "declined"
        gate = f"{g.get('gate', '-')} / {g.get('action', '-')}"
        t = out.get("timing") or {}
        return (out.get("answer") or "(no answer returned)",
                f"{verdict} · gate {gate} · pipeline {t.get('pipeline_ms', '?')} ms",
                out.get("trace") or [])

    with gr.Blocks(title="Voice RAG · MSMARCO-XI", analytics_enabled=False) as demo:
        gr.Markdown(
            "### Voice RAG · MSMARCO-XI\n"
            "A fallback console. The real demo is [the page at `/`](/) and the "
            "Vercel front end; both drive the same API and show all seven "
            "pipeline stages.\n\n"
            "`/health` · `/about` · `/guardrails` · `/harness` · `/docs`")
        with gr.Row():
            q = gr.Textbox(label="Question", scale=4)
            lg = gr.Dropdown(langs or ["hi"], value=(langs[0] if langs else "hi"),
                             label="Language", scale=1)
        btn = gr.Button("Ask", variant="primary")
        a = gr.Textbox(label="Answer", lines=3)
        v = gr.Textbox(label="Verdict")
        tr = gr.JSON(label="Pipeline trace")
        btn.click(ask, [q, lg], [a, v, tr])
        q.submit(ask, [q, lg], [a, v, tr])

    # Belt and braces: the env var above covers every gradio that reads it,
    # the kwarg covers the rest. Guarded, because an unknown kwarg would
    # drop the console entirely for a version that never had SSR.
    import inspect

    _ssr = ({"ssr_mode": False}
            if "ssr_mode" in inspect.signature(gr.mount_gradio_app).parameters
            else {})
    app = gr.mount_gradio_app(app, demo, path="/gradio", **_ssr)
    print("==> gradio console mounted at /gradio")
except Exception as exc:                       # noqa: BLE001
    # The API is the product. If the fallback console fails to build, serve
    # without it rather than taking the whole Space down for a spare tyre.
    print(f"!! gradio console not mounted: {type(exc).__name__}: {exc}")


def _port_busy(port: int) -> bool:
    import socket

    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def _processes() -> str:
    """Who else is running. The Space died with Errno 98 on a *fresh* restart
    and nothing in this process binds before uvicorn, so the holder is the
    platform's -- and its identity is the one fact the container logs withhold.
    """
    try:
        import pathlib as _pl

        out = []
        for d in sorted(_pl.Path("/proc").glob("[0-9]*")):
            try:
                cmd = (d / "cmdline").read_text(errors="replace")
            except OSError:
                continue
            cmd = cmd.replace(chr(0), " ").strip()
            if cmd:
                out.append("    " + d.name + ": " + cmd[:100])
        return chr(10).join(out) or "    (none readable)"
    except Exception as exc:  # noqa: BLE001 -- no /proc off Linux
        return "    (/proc unavailable: " + type(exc).__name__ + ")"


if __name__ == "__main__":
    import time
    import uvicorn

    # A predecessor container still draining is the only cause a retry fixes,
    # and at t=0 it is indistinguishable from a permanent holder. Wait, then
    # say which one it was instead of dying with the same opaque Errno 98.
    if _port_busy(PORT):
        print(f"!! {PORT} already bound at startup. Processes:", flush=True)
        print(_processes(), flush=True)
        print(f"==> waiting up to 90s for {PORT}", flush=True)
        deadline = time.time() + 90
        while time.time() < deadline and _port_busy(PORT):
            time.sleep(3)

    if _port_busy(PORT):
        # Still held. If it already serves this app, a second server was never
        # wanted -- idle rather than crash-loop the Space.
        import urllib.request

        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                body = r.read(400).decode("utf-8", "replace")
            print(f"==> {PORT} already answers /health: {body}", flush=True)
            print("==> not starting a second server; idling", flush=True)
            import threading

            threading.Event().wait()
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"!! {PORT} is held by something that does not serve /health "
                f"({type(exc).__name__}: {exc}). Holder listed above.")

    print(f"==> listening on 0.0.0.0:{PORT}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
