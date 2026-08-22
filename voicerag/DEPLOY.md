# Deploy runbook

Ordered. Each step says what it costs and what proves it worked. Nothing here
needs the GPU pod except step 2, and step 2 runs on free Colab.

**The one idea:** the pod was only ever needed to *build* the index. Serving is a
numpy matmul over float16 vectors plus one short query embedding — measured on
CPU at P50 143 ms / P70 152 ms / P100 230 ms, 99% inside the 200 ms budget
(`voicerag_data/results/latency_embed.json`). Once the index lives somewhere
durable, nothing about the demo depends on a machine that can disappear.

```
Colab T4 (once)          HF dataset            HF Space (free CPU)      Vercel
build the index   ──►   <you>/voicerag-index ──► API + models      ◄──   web/
                          durable                permanent URL         the page
```

---

## 0 · Make it its own repo — 5 min

`voicerag/` is currently untracked inside `hhgoa-entry-visa`, an unrelated
project. The submission asks for a repo link, and the Space needs its own remote.

```bash
cd voicerag
git init && git add -A && git commit -m "voice RAG over MSMARCO-XI"
gh repo create voicerag --public --source=. --push
```

**Check `.env` is ignored before the first push.** A key pushed once is public
permanently, and rotating an ElevenLabs key on deadline night is not a thing you
want to be doing.

```bash
echo ".env" >> .gitignore && git check-ignore -v .env
```

---

## 1 · Create the Space — 2 min setup, ~12 min build

New Space → **Docker** → blank → free CPU basic.

```bash
git remote add space https://huggingface.co/spaces/<you>/voicerag
git push space main
```

The build bakes bge-m3 (2.3 GB) and four MMS voices into the image on purpose:
a free Space sleeps, and the judge who wakes it should not be the one paying to
download 2.3 GB.

Then **Settings → Variables and secrets**:

| key | kind | value |
|---|---|---|
| `VOICERAG_INDEX_REPO` | variable | `<you>/voicerag-index` |
| `VOICERAG_PREWARM` | variable | `hi,bn,kn,mr` |
| `VOICERAG_CORS` | variable | `https://<your-app>.vercel.app` |
| `ELEVENLABS_API_KEY` | **secret** | your key — requirement 1 |

It will boot and fail on a missing index until step 2. That is expected.

---

## 2 · Build and publish the index — ~25 min on a free Colab T4

The only step that wants a GPU, and the only artefact that is not recoverable
from git.

```python
!git clone https://github.com/<you>/voicerag && %cd voicerag
!pip -q install polars transformers sentencepiece huggingface_hub
from huggingface_hub import notebook_login; notebook_login()
!python scripts/build_and_publish.py \
    --langs hi,bn,kn,mr --strategies FW,FCC,DFC --max-docs 4000 \
    --push <you>/voicerag-index
```

It downloads only the validation shards for those four languages — `hinval`,
`benval`, `kanval`, `marval`, about **460 MB each, ~1.8 GB total**, against
~55 GB for the whole dataset — then chunks with three strategies, embeds,
calibrates `tau_topic` on real corpus queries, and pushes `index/` and
`results/` to the dataset.

**Proves it worked:** the last line prints the chunk count and MB, and
`huggingface.co/datasets/<you>/voicerag-index` lists `index/manifest.json`.

Three strategies rather than one because `/api/compare` runs the chunking study
live on whatever a judge types — that is requirement 2 demonstrated instead of
asserted. Raise `--max-docs` if the build finishes fast; every extra document is
recall the retriever currently cannot reach.

Then **restart the Space** (Settings → Factory reboot is not needed; a restart
re-runs `boot.py`, which pulls the index in ~15 s).

**Proves it worked:** `https://<you>-voicerag.hf.space/health` returns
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
repository variable `SPACE_URL` to `https://<you>-voicerag.hf.space` and run it
once by hand from the Actions tab.

---

## 5 · Before you submit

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
- Latency figures come from a 224-core host. A free Space has **2 vCPU** and will
  be slower — quote the measured numbers with the hardware named, and if you
  want a number for the Space, run `scripts/bench_latency.py` against it and
  report both.
