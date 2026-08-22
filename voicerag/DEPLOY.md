# Deploy runbook

Ordered. Each step says what it costs and what proves it worked. Nothing here
needs the GPU pod except step 2, and step 2 runs on free Colab.

**The one idea:** the pod was only ever needed to *build* the index. Serving is a
numpy matmul over float16 vectors plus one short query embedding, so it runs
correctly on a free CPU box and the link never goes down with a pod.

**What that does NOT buy you:** the 200 ms result.
`results/cpu_optimisation.json` marks `p100_within_budget` **false** for every
configuration tried — best P100 303.5 ms at 12 threads, on a 224-core host. This
Space has 2 vCPU. The 200 ms figure is a **GPU** measurement
(P50 8.93 / P70 9.30 / P100 13.17 ms, `scripts/bench_latency.py`) and must always
be quoted with that hardware named. Requirement 4 asks you to *submit* P50/P70/P100
across a reasonable number of queries — not to reproduce them on the demo host.

```
Colab T4 (once)          HF dataset            HF Space (free CPU)      Vercel
build the index   ──►   menoone/voicerag-index ──► API + models      ◄──   web/
                          durable                permanent URL         the page
```

---

## 0 · Where the code lives — done

`voicerag/` is a subdirectory of **AnuragU03/HHGoa**, alongside the unrelated
builder-pass project. That is fine for the submission link:

    https://github.com/AnuragU03/HHGoa/tree/main/voicerag

It has one consequence, and it is the whole of step 1: a Hugging Face Space
needs its `Dockerfile` at the **root** of the Space repo, so a plain
`git push space main` would push `voicerag/Dockerfile` and the build would find
nothing. `git subtree push` republishes the subdirectory as its own root.

`.env` is already in `voicerag/.gitignore`. Confirm before every push — a key
pushed once is public permanently, and rotating an ElevenLabs key on deadline
night is not a thing you want to be doing:

```bash
git check-ignore -v voicerag/.env
```

---

## 1 · Create the Space — 2 min setup, ~6 min build

**The Docker SDK is a PRO feature.** This Space therefore runs the **Gradio**
base image and executes `app.py`, which calls `src/serve.py:bootstrap()` — the
same FastAPI app `main()` would have handed to uvicorn. Gradio is built on
FastAPI, so the application mounts in untouched and nothing below the HTTP layer
knows the difference. A small Gradio console is mounted at `/gradio` as a
fallback; the real page is still at `/`.

[huggingface.co/new-space](https://huggingface.co/new-space):

| field | value |
|---|---|
| Owner | **menoone** |
| Space name | `voicerag` |
| SDK | **Gradio** → template **Blank** |
| Hardware | **CPU basic** — free, 2 vCPU / 16 GB |

**The new-Space form pre-selects ZeroGPU. Change it.** ZeroGPU is free and is a
real GPU, but it is Gradio-only, capped at 5 GPU-minutes a day on a free
account, and it *attaches* a GPU per call — seconds of acquisition overhead. For
a demo whose whole claim is a 200 ms budget that reads worse, not better.

If you leave it selected the Space fails before it builds, with

```
Configuration error
torch version in requirements.txt is not compatible with ZeroGPU.
Supported versions: 2.11.0, 2.10.0, 2.9.1, 2.8.0
```

which names torch but is really telling you the hardware is wrong.

**This is a one-way door on a free account.** Switching the hardware afterwards
is refused:

> Without a PRO subscription, you can't downgrade this Space to cpu-basic.
> Pause it instead to stop hardware charges, or subscribe.

and a paused Space serves nothing, so pausing is not a fix for a demo link. The
only free way out is to **delete the Space and create it again with CPU basic
selected**. That costs nothing but two minutes — the code is in git, the index
lives in a separate dataset repo, and a Space holds no state worth keeping — but
it is much cheaper to get right on the form.

**And make the Space public.** New Spaces default to private, and a private
Space is a dead link for anyone but you — Settings → Change visibility.

Then, from the repo root — `subtree`, because HF needs the app at **its** root
and ours is one directory down:

```bash
git remote add space https://huggingface.co/spaces/menoone/voicerag
git branch -D space-main 2>$null; git subtree split --prefix voicerag -b space-main
git push space space-main:main --force
```

Password is a Hugging Face **write** token, not your account password:
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

Then **Settings → Variables and secrets**:

| key | kind | value |
|---|---|---|
| `VOICERAG_INDEX_REPO` | variable | `menoone/voicerag-index` |
| `VOICERAG_PREWARM` | variable | `hi,bn,kn,mr` |
| `VOICERAG_CORS` | variable | `https://<your-app>.vercel.app` (after step 3) |
| `ELEVENLABS_API_KEY` | **secret** | your key — requirement 1 |

Until step 2 publishes the index, `app.py` exits with `VOICERAG_INDEX_REPO is
not set` or a missing-manifest error. That is expected, and it is the log line
confirming the container is otherwise healthy.

**Cold starts are slower than they would be on Docker.** The `Dockerfile` baked
bge-m3 and the four MMS voices into the image; the Gradio SDK gives no build
step to do that in, so they download on first boot — roughly two minutes for a
woken Space. The Dockerfile is kept in the repo for Cloud Run or a PRO account,
where it is the better option. `.github/workflows/keepwarm.yml` exists to make
sure a judge is rarely the one paying that cost.

**Later pushes** repeat the same three commands. `git subtree split` must run
from the repo root; it refuses from a subdirectory.

---

## 2 · Build and publish the index — ~25 min on a free Colab T4

The only step that wants a GPU, and the only artefact that is not recoverable
from git.

```python
!git clone https://github.com/AnuragU03/HHGoa && %cd HHGoa/voicerag
!pip -q install polars transformers sentencepiece huggingface_hub
from huggingface_hub import notebook_login; notebook_login()
!python scripts/build_and_publish.py \
    --langs hi,bn,kn,mr --strategies FW,FCC,DFC --max-docs 4000 \
    --push menoone/voicerag-index
```

It downloads only the validation shards for those four languages — `hinval`,
`benval`, `kanval`, `marval`, about **460 MB each, ~1.8 GB total**, against
~55 GB for the whole dataset — then chunks with three strategies, embeds,
calibrates `tau_topic` on real corpus queries, and pushes `index/` and
`results/` to the dataset.

**Proves it worked:** the last line prints the chunk count and MB, and
`huggingface.co/datasets/menoone/voicerag-index` lists `index/manifest.json`.

**Gate 3 calibrates itself during this run.** Because only `--max-docs` rows are
indexed, queries from rows *beyond* that are real MS MARCO queries the corpus
genuinely cannot answer — a better negative set than synthetic probes. The build
compares `top1` against `spread` (rank1 − rank20) at a 2% false-refusal budget
and writes the winner, its threshold and its depth to
`results/guardrail_calibration.json`. `GuardrailConfig.load()` reads signal and
threshold from that one file and **refuses a threshold written on the other
signal's scale** — the pairing that once abstained on all 300 benchmark queries.

Thresholds do not transfer between indices: `spread` reads neighbourhood shape,
and shape depends on how densely the index is packed. Re-run this after any
rebuild; the pod's τ = 0.0393 was calibrated on 1M chunks and means nothing here.

Three strategies rather than one because `/api/compare` runs the chunking study
live on whatever a judge types — that is requirement 2 demonstrated instead of
asserted. Raise `--max-docs` if the build finishes fast; every extra document is
recall the retriever currently cannot reach.

Then **restart the Space** (Settings → Factory reboot is not needed; a restart
re-runs `boot.py`, which pulls the index in ~15 s).

**Proves it worked:** `https://menoone-voicerag.hf.space/health` returns
`{"ok": true, "languages": [...], "asr": true}`.

If `asr` is `false`, the key did not reach the container — it must be a
**secret**, not a variable, and the Space must be restarted after adding it.

---

## 3 · Deploy the page — 5 min

Set `DEFAULT_API` at the top of `web/index.html` to the Space URL, then:

```bash
cd web && vercel deploy --prod
```

Put the resulting origin into the Space's `VOICERAG_CORS` and restart it.
Without that the page loads and every request fails in the browser only —
the most annoying possible failure, because `curl` will still work.

**Proves it worked:** open the Vercel URL. The status pill reads
`4 languages · asr ready`, and a sample chip returns an answer with seven
timed stages.

---

## 4 · Keep it awake — 2 min

`.github/workflows/keepwarm.yml` pings `/health` every six hours. Set the
repository variable `SPACE_URL` to `https://menoone-voicerag.hf.space` and run it
once by hand from the Actions tab.

---

## 5 · Before you submit

- [ ] The Space is **public** and the hardware is **CPU basic**, not ZeroGPU.
- [ ] Open the Vercel link in a private window. Cold, on someone else's network.
- [ ] Ask one real question per language. Confirm seven stages and a green budget bar.
- [ ] Click the three dashed probe chips. Each must be *declined*, with a gate named.
- [ ] Record a 3–4 second clip. ElevenLabs latency scales with clip length —
      an 18 s clip measured 1,745 ms against ~300 ms for four.
- [ ] `/health`, `/guardrails`, `/about` all return JSON.
- [ ] Re-check the link the morning of the deadline, and again before judging.

---

## What the demo is, and is not

Say this plainly rather than letting a judge discover it:

- The index covers **4 of 14 languages** at `--max-docs 4000` — a slice of the
  97,941-row validation split. Retrieval can only rank what it was given, so a
  question whose answer is not in the slice will be *declined*, correctly, by
  gate 3. That is the guardrail working.
- The reader is **extractive**, not generative. An extracted span cannot
  hallucinate, which is the strongest available answer to requirement 6. It also
  caps F1 at 0.715 on this dataset, because MSMARCO-XI answers are human-written
  sentences and only 11.1% appear verbatim in a passage. Both facts are on
  `/about`.
- The **200 ms budget covers retrieval + reader + guardrails**. ASR and TTS are
  network and voice; folding them into one number would make the search look
  slow when it is the cheap part. The page reports them beside the budget, not
  inside it.
- **Latency is a GPU result.** P50 8.93 / P70 9.30 / P100 13.17 ms for
  retrieval + guardrails + reader. CPU was measured and rejected: every config in
  `results/cpu_optimisation.json` fails P100, best 303.5 ms on 224 cores. Quote the
  GPU numbers with the hardware named; never imply the free Space produced them.
- **`pipeline_ms` includes TTS.** `harness.py:_finish` excludes only
  `transcribe_ms`. So a *text* request is ~9 ms and a *voice* request carries MMS
  synthesis inside the same number and will exceed 200 ms. That is not a
  regression — it is what the number means. Say which path a figure came from.
