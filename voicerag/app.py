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

# ZeroGPU will not start a Space that exposes no @spaces.GPU function -- the
# scan runs off gradio's launch, so the function must also be reachable from a
# gradio event (see _console). Quota is billed per CALL, not per declaration,
# so a function nothing in the request path invokes satisfies the platform at
# zero cost and leaves the served pipeline on CPU.
try:
    import spaces  # noqa: E402  -- preinstalled on ZeroGPU hardware

    @spaces.GPU(duration=10)
    def _gpu_probe() -> str:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
except Exception as exc:  # noqa: BLE001  -- absent off-Space; nothing to satisfy
    _gpu_probe = None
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


app = build()          # the FastAPI app; still the ASGI entrypoint off-Space
ON_SPACE = bool(os.environ.get("SPACE_ID") or os.environ.get("SPACE_REPO_NAME"))

BLURB = chr(10).join([
    "### Voice RAG - MSMARCO-XI",
    "A fallback console. The real demo is [the page at `/`](/) and the Vercel",
    "front end; both drive the same API and show all seven pipeline stages.",
    "",
    "`/health` - `/about` - `/guardrails` - `/harness` - `/docs`",
])


def _console():
    """The gradio Blocks. On ZeroGPU this is not a spare tyre any more -- it is
    the only shape the platform supports, so it has to exist before the port
    can be served at all. See _serve_on_space below."""
    # Gradio 5+ defaults to SSR, which spawns a Node server that takes the
    # PUBLIC port and proxies to Python. That is what produced "[Errno 98]
    # address already in use" on 7860. Set before the import, because gradio
    # resolves the default at import time.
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
                f"{verdict} - gate {gate} - pipeline {t.get('pipeline_ms', '?')} ms",
                out.get("trace") or [])

    with gr.Blocks(title="Voice RAG - MSMARCO-XI", analytics_enabled=False) as demo:
        gr.Markdown(BLURB)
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

        # ZeroGPU scans the LAUNCHED gradio app for @spaces.GPU functions, and
        # a decorated function no event references is not found -- which is the
        # whole "No @spaces.GPU function detected during startup" failure.
        # Wiring it to a button registers it. Quota is billed per call and the
        # served pipeline never calls this; only a human clicking can.
        if _gpu_probe is not None:
            probe_out = gr.Textbox(label="GPU probe (unused by the pipeline)")
            gr.Button("Probe GPU").click(_gpu_probe, None, probe_out)
    return demo


def _serve_on_space(demo, port: int) -> None:
    """Gradio owns the port; our FastAPI rides inside it.

    ZeroGPU is documented as Gradio-SDK-only and its startup scan runs off
    gradio's launch. Serving uvicorn ourselves means launch never happens, so
    the scan finds nothing and the Space is failed before it can answer a
    request -- which is why binding 7860 successfully still left it in error.

    So launch gradio, then put the API in front of it as a sub-application.
    A Mount keeps the API's own middleware stack, which matters: CORS lives on
    the FastAPI app, and re-adding middleware after startup is not allowed.
    The cost is the console, shadowed by the mount -- the page this app serves
    at / is the better demo anyway.
    """
    import inspect
    import threading

    import gradio as gr
    from starlette.routing import Mount

    # gradio 6 dropped show_api; a pinned-version kwarg list is a crash waiting
    # for the next bump, and the Space is the only place it would surface.
    want = {"server_name": "0.0.0.0", "server_port": port, "ssr_mode": False,
            "prevent_thread_lock": True, "quiet": True, "show_api": False}
    allowed = inspect.signature(gr.Blocks.launch).parameters
    kw = {k: v for k, v in want.items() if k in allowed}
    if "prevent_thread_lock" not in kw:
        raise RuntimeError("gradio.launch cannot return; the API could not mount")
    dropped = sorted(set(want) - set(kw))
    if dropped:
        print(f"==> gradio {gr.__version__} has no {dropped}", flush=True)
    demo.launch(**kw)
    demo.app.router.routes.insert(0, Mount("/", app=app))
    print(f"==> gradio launched on {port}; API mounted in front of it", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    if ON_SPACE:
        _serve_on_space(_console(), PORT)
    else:
        # Off-Space there is no ZeroGPU to satisfy, so keep the simpler shape:
        # FastAPI owns the port and the console is a mounted passenger.
        import gradio as gr
        import uvicorn

        print(f"==> listening on 0.0.0.0:{PORT}", flush=True)
        uvicorn.run(gr.mount_gradio_app(app, _console(), path="/gradio",
                                        ssr_mode=False),
                    host="0.0.0.0", port=PORT, log_level="warning")
