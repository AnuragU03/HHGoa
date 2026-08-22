---
title: Voice RAG · MSMARCO-XI
emoji: 🎙️
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
short_description: Voice-enabled RAG over MSMARCO-XI in 14 Indic languages
---

# Voice-Enabled RAG — HH Goa 2026 Task 2

Voice → Sarvam **or** ElevenLabs STT → chunk/retrieve over MSMARCO-XI (14 Indic languages) → grounded, extractive answer, under 200 ms.

---

## Live deployment

The GPU pod that built the index is not needed to serve it. The served index is
float16 `.npy` plus a JSON of chunk texts, searched with a numpy matmul — no
FAISS, no GPU — so the demo runs on free, always-on infrastructure.

That buys **availability, not latency.** The 200 ms result is a GPU measurement
(P50 8.93 / P70 9.30 / P100 13.17 ms). CPU was measured and rejected: every
configuration in `results/cpu_optimisation.json` fails P100, best 303.5 ms at 12
threads on a 224-core host.

So the demo runs on free, always-on infrastructure and the link never changes:

| piece | where | why |
|---|---|---|
| index (~150 MB) | HF **dataset** repo | durable; outlives any pod |
| API + models | HF **Space**, Docker, free CPU | permanent URL, no tunnel |
| page | **Vercel** (`web/`) | static, instant, own domain |

**Rebuild and publish the index** (Colab, ~25 min — needs a GPU only for this step):

```bash
git clone <this repo> && cd voicerag
pip -q install polars transformers sentencepiece huggingface_hub
huggingface-cli login
python scripts/build_and_publish.py --langs hi,bn,kn,mr     --strategies FW,FCC,DFC --max-docs 4000 --push menoone/voicerag-index
```

**Space settings** → Variables and secrets:

| key | kind | value |
|---|---|---|
| `VOICERAG_INDEX_REPO` | variable | `menoone/voicerag-index` |
| `VOICERAG_PREWARM` | variable | `hi,bn,kn,mr` |
| `VOICERAG_CORS` | variable | `https://<your-app>.vercel.app` |
| `ELEVENLABS_API_KEY` | **secret** | your key (requirement 1) |

**Frontend**: set `DEFAULT_API` at the top of `web/index.html` to the Space URL,
then `cd web && vercel deploy --prod`.

See [`DEPLOY.md`](DEPLOY.md) for the ordered runbook.

---

**Read [`RUNBOOK.md`](RUNBOOK.md) first** — it covers the SLURM cluster workflow, the five things that break HPC projects on day one, and where every file lives.

---

## Quickstart

```bash
# On the login node
git clone <repo> ~/voicerag && cd ~/voicerag

bash scripts/00_preflight.sh 2>&1 | tee preflight.log   # survey the cluster  <-- send me this
module load cuda/12.4                                    # name from preflight
bash env/setup.sh
source env/env.sh

python scripts/01_download.py --root $VOICERAG_ROOT --dry-run   # sizes first
tmux new -s dl                                                   # survives disconnect
python scripts/01_download.py --root $VOICERAG_ROOT --models     # ~56 GB

# On compute nodes
sbatch slurm/build_corpus.sbatch    # schema inspect + canonical IDs + pseudo-docs
sbatch slurm/fertility.sbatch       # tokenizer fertility across 14 languages
squeue -u $USER
```

---

## What exists now (Day 0–1)

| File | Purpose |
|---|---|
| `scripts/00_preflight.sh` | Surveys an unknown SLURM cluster: partitions, GRES, quotas, **whether compute nodes reach the internet**, modules, toolchain |
| `env/setup.sh` | Creates `.venv` via `uv` (conda fallback) and writes `env/env.sh`, which pins **every** cache to scratch so `$HOME` quota survives |
| `scripts/01_download.py` | Resumable HF download of dataset + pinned models; checks free space before starting |
| `scripts/02_inspect_schema.py` | Discovers the **real** parquet schema, resolves logical→actual column names, profiles passage lengths → `schema_report.json` |
| `src/pseudo_docs.py` | **Canonical cross-lingual passage IDs + pseudo-documents.** Everything downstream depends on this |
| `src/fertility.py` | Tokenizer fertility across 14 languages + the plot |
| `slurm/*.sbatch` | Job templates — edit partition/GRES to match preflight |

## Coming next (Day 1–3)

`src/chunkers/` (8 strategies, 6 families) · `src/metrics/` (intrinsic ICC/DCC/BI/SC + extrinsic nDCG/Hit/MRR) · `src/index/` (Matryoshka two-stage exact GPU search) · `src/train/` (bge-m3 fine-tune with MRL + cross-lingual alignment) · `src/decision/` (conformal abstention, per language) · `src/serve/` (harness + latency instrumentation)

---

## Design decisions, and the evidence behind them

| Decision | Why |
|---|---|
| **Sarvam, not ElevenLabs** | Corpus is Indic. `saaras:v3-realtime` covers 22 Indian languages with true partial transcripts, code-mixing, auto language ID. Partials also enable Stream RAG (retrieve while the user is still speaking). |
| **Canonical passage IDs** `(query_id, passage_index)` | The corpus is parallel — one passage, 15 language views. Gives cross-lingual score fusion for free, and lets us compute English-only metrics (coreference-based References Completeness) and project them to all 14 languages. |
| **Pseudo-documents** | MS MARCO passages are ~55–60 words. The chunkers that win in the literature need multi-paragraph documents. Grouping passages up reconstructs those conditions — and revives Block Integrity, since original passage boundaries become gold blocks. Treated as a **tested hypothesis**, not a preference. |
| **Chunk in word/sentence space** | Indic tokenizer fertility varies ~1.5–3×. A fixed token budget yields different chunk counts per language and silently breaks canonical IDs. `src/fertility.py` measures the real number. |
| **Exact GPU search, not ANN** | All 15 views at int8 ≈ 135 GB = 12% of a 1,128 GB HGX H200 node. Two-stage Matryoshka (256-d shortlist → 1024-d rescore) is ~2 ms **exact**, recall@k = 1.000. Bandwidth-bound, not compute-bound. |
| **Fine-tune the embedder** | Chauhan & Hegde (DATA 2026) measured embedding model at **11–50%** of retrieval variance vs chunking at **0.9–2.0%**. `is_selected` gives ~10.1M labelled rows free. This is the highest-leverage training run available. |
| **Conformal abstention** | Distribution-free, finite-sample bound on the false-positive rate — calibrated **per language** (Mondrian). "We bound the hallucination rate with a proof," not "we added guardrails." |
| **Variance decomposition** | Report η² per factor with **language as a fifth factor**, on raw passages *and* pseudo-documents. Answers the open question across the literature: *when* does chunking start to matter? |

## Evidence base

- Chauhan & Hegde — *Chunking Is Not the Bottleneck*, DATA 2026, pp. 605–612
- Shaukat, Adnan & Kuhn — [arXiv:2603.06976](https://arxiv.org/abs/2603.06976) · [chunkbench](https://github.com/TheOpenSI/chunkbench)
- de Moura Júnior, Lelong & Blangero — [arXiv:2603.25333](https://arxiv.org/abs/2603.25333) · [adaptive-chunking](https://github.com/ekimetrics/adaptive-chunking)
- [FreeChunker](https://arxiv.org/abs/2510.20356) · [MoC](https://arxiv.org/abs/2503.09600) · [REFRAG](https://arxiv.org/abs/2509.01092) · [CacheBlend](https://arxiv.org/abs/2405.16444) · [Stream RAG](https://arxiv.org/abs/2510.02044) · [Conformal Abstention](https://arxiv.org/abs/2405.01563)
