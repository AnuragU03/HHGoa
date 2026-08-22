# Hardware reality check — and the plan that fits it

## What you actually have

```
GPU 0: NVIDIA H200
  └─ MIG 2g.35gb   ← you get THIS slice, not the GPU
     32.2 GiB HBM
     32 SMs
```

An H200 SXM has **132 SMs and 141 GB**. A `2g.35gb` slice is **~24% of the
compute and ~23% of the memory of ONE GPU**.

| | Master plan assumed | You actually have | Factor |
|---|---|---|---|
| GPUs | 8 × H200 | 1 MIG slice | — |
| HBM | 1,128 GB | **32 GB** | **35× less** |
| SMs | 1,056 | **32** | **33× less** |
| BF16 throughput | ~7.9 PFLOPS | **~0.24 PFLOPS** | **33× less** |
| System RAM | (not counted) | **2,015 GB** | ← your real asset |
| CPU cores | (not counted) | **224** | ← your other asset |

**Every compute estimate in MASTER_PLAN_v5 was ~33× too optimistic.** Those
numbers came from "32 peta", which describes the whole DGX, not your slice.

## What still works, unchanged

- All 14 languages. Still the right call — see the revised memory math below.
- Canonical cross-lingual chunk IDs, pseudo-documents, the chunking portfolio,
  the variance decomposition. All CPU work, and you have **224 cores**.
- Conformal abstention with per-language guarantees. Cheap.
- Post-processing, intrinsic metrics, the whole eval harness.

## What has to change

### 1. Index: three-stage cascade, not two

32 GB HBM cannot hold 135 GB of int8 vectors. But **2 TB of system RAM can hold
the full-precision index comfortably** — so the GPU becomes a fast filter, not
the whole store.

Scope to **1M unique passages per language × 15 views = 15M vectors**:

| Stage | Representation | Size | Location | Time |
|---|---|---|---|---|
| 1 shortlist | binary, 256-bit | 0.5 GB | HBM | ~0.5 ms |
| 2 refine | int8, 256-d Matryoshka | 3.8 GB | HBM | ~3 ms |
| 3 rescore top-1k | fp16, 1024-d | 30 GB | **host RAM** | ~0.2 ms |
| **total** | | **4.3 GB HBM** | | **~4 ms** |

Leaves ~27 GB HBM for models. The "exact search, no ANN needed" claim survives —
just derived from a cascade rather than one exhaustive scan. Scoping to 1M
passages/language is a stated, defensible choice; say so in the README.

### 2. Training: LoRA + GradCache, not full fine-tuning

At ~96 effective TFLOPS, a full 3-epoch bge-m3 fine-tune would take **~140 hours
per epoch**. Not happening. What fits:

```
LoRA (r=16) on bge-m3, frozen base
+ gradient checkpointing        (32 GB is tight for 568M + activations)
+ GradCache                     (effective contrastive batch 1024 from micro-batch 16)
+ 3 hard negatives, not 7       (halves tokens per pair)
~1M pairs, 2 epochs  →  8-12 hours  →  ONE OVERNIGHT
```

Still a real fine-tune, still attacks the 11-50% variance factor, still uses the
cross-lingual alignment loss. Just smaller. **Skip the reranker fine-tune** if
time is short — use `bge-reranker-v2-m3` off the shelf.

### 3. Generation: extractive first, generative fallback

This is the big one. A 3B model on 32 SMs decodes at roughly a quarter of full-GPU
speed — call it 60-100 tok/s. A 64-token answer is then **640-1000 ms**. **200 ms
including free-form generation is not achievable on this slice.** No amount of
CUDA graphs fixes a 33× compute deficit.

The fix is better engineering, not a smaller target:

> **Answer extractively.** MS MARCO is factoid QA — the answer is almost always a
> span inside a retrieved passage, and the dataset ships `answer` fields to train
> on. A small extractive reader returns that span in **~5-10 ms**.

That gives you:
- **Under 200 ms end-to-end, honestly measured, including the answer**
- **Groundedness by construction** — an extracted span cannot hallucinate, which
  is the strongest possible answer to requirement 6
- A generative path retained for queries needing synthesis, **reported separately**
  with its own latency distribution

Route between them with the decision head from §4 of the master plan. This is a
*better* design for this dataset than generation-by-default, and you can say so
without it sounding like an excuse.

### 4. Revised latency budget

| Stage | Budget |
|---|---|
| STT tail (Sarvam realtime partials) | 20-60 ms, reported separately |
| Query embed (fp16, CUDA graph) | 3-6 ms |
| 3-stage cascade search, 15 views | 4-6 ms |
| Cross-lingual RRF | <1 ms |
| Rerank top-50 (cross-encoder) | 15-25 ms |
| Decision layer (parallel with retrieval) | 0 ms hidden |
| **Extractive answer** | **5-10 ms** |
| Groundedness check | 5-8 ms |
| **Total** | **~35-55 ms** |

Comfortably inside 200 ms *with headroom for the tail* — which matters, because
P100 is what the spec actually grades.

## Software: zero installs needed

Your container already has everything:

```
torch 2.7.0a0+nv25.04   numpy 1.26.4      transformers 5.3.0
polars 1.21.0           pyarrow 19.0.1    scipy 1.15.2
scikit-learn 1.6.1      matplotlib 3.10.1 huggingface-hub 1.13.0
pandas 2.2.3
```

Every script in this repo runs on exactly that set. **Nothing to pip install, so
nothing of yours can be upgraded or broken.** The chunker portfolio is pure Python.

One compatibility fix applied: `huggingface_hub` 1.x removed `resume_download`
(resume is now the default), so passing it raised `TypeError`. Fixed in
`scripts/01_download.py`.

## Storage: I was wrong about /data

`findmnt` shows `/data` is a **real NFS PersistentVolumeClaim**:

```
10.141.0.2:/workspace/nfs-storage/dgx-i-carbine-restricted-carbine-pvc1-pvc-f533c7b8-...
28T total, 22T free
```

Persistent and large — my overlay warning was wrong, and I'm glad you checked
rather than taking my word for it. But since you can only work in `anurag`, use:

```
/workspace/carbine/anurag/voicerag_data
```

`/workspace` is NFS-backed with 1.4 TB free; we need ~200 GB. If an
`/data/.../anurag` directory exists and is yours, that's the better home — check
before assuming.

## One thing to clean up — my mistake

The bootstrap notebook defaulted `VOICERAG_ROOT` to `$HOME/voicerag_data`, and
since your `$HOME` is `/workspace`, it created **`/workspace/voicerag_data`** —
outside your `anurag` folder. A download (pid 506) is still writing there.

That directory was created entirely by this project, so removing it touches
nothing of anyone else's. `scripts/relocate.sh` stops the download, moves the
directory under `anurag`, and restarts against the correct root. Resuming is
content-addressed, so nothing already downloaded is re-fetched.
