# RUNBOOK — SLURM cluster, 8×H200

Everything below assumes: institutional SLURM cluster, one HGX H200 node (8 GPUs), persistent for 8 days.

> **The five things that break HPC projects on day one.** Read these before you type anything.
>
> 1. **Compute nodes often have no internet.** Downloads must happen on the login node or a dedicated data-transfer node. `scripts/00_preflight.sh` tests this explicitly — do not skip it.
> 2. **`$HOME` has a small quota** (often 20–50 GB). The dataset is **55.6 GB** and the index is another ~135 GB. Everything goes on `$SCRATCH`/`$WORK`, including the HuggingFace cache — which defaults to `$HOME/.cache` and *will* blow your quota silently.
> 3. **You are not root.** No `apt install`. Use the module system + `uv`/conda, or Apptainer.
> 4. **Never run heavy work on the login node.** Cluster admins will kill it and possibly your account.
> 5. **Scratch is often purged** (14–90 days) and usually **not backed up**. Fine for 8 days, but keep code in git and checkpoints somewhere you trust.

---

## Step 0 — Connect and survey (15 minutes)

```bash
ssh <user>@<login-node>          # your cluster's login host
```

Then run the preflight. It answers every environment question at once:

```bash
git clone <your-repo> ~/voicerag && cd ~/voicerag
bash scripts/00_preflight.sh 2>&1 | tee preflight.log
```

It reports: SLURM partitions and GPU types, your storage quotas, whether compute nodes can reach the internet, available modules (CUDA/Python), and whether `uv`/conda/Apptainer exist.

**Send me `preflight.log`** — the exact partition names, module names, and scratch path go into every sbatch script, and they're different on every cluster.

### Get an interactive node

```bash
# Adjust partition/account to what preflight reported
salloc --partition=gpu --gres=gpu:h200:8 --cpus-per-task=64 --mem=512G --time=04:00:00
# then:  srun --pty bash
nvidia-smi        # confirm 8× H200, 141GB each
```

Use `salloc` for development, `sbatch` for anything over ~30 minutes.

---

## Step 1 — Environment (30 minutes, once)

```bash
module load cuda/12.4    # use the name preflight reported
bash env/setup.sh        # creates .venv with uv (falls back to conda)
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.device_count())"
```

Expected: `2.x.x 8`.

---

## Step 2 — Download the dataset (login node, ~1–2 hours)

**This must run where there is internet.** 55.6 GB.

```bash
export VOICERAG_ROOT=$SCRATCH/voicerag          # or whatever preflight found
python scripts/01_download.py --root $VOICERAG_ROOT
```

Resumable — safe to re-run after a dropped connection. It sets `HF_HOME` under `$VOICERAG_ROOT` so nothing lands in `$HOME`.

**If compute nodes have no internet and the login node has a download time limit**, run it under `nohup`/`tmux` so it survives disconnection:

```bash
tmux new -s download
python scripts/01_download.py --root $VOICERAG_ROOT
# Ctrl-B then D to detach; `tmux attach -t download` to return
```

Also pre-download the models now, while you have internet:

```bash
python scripts/01_download.py --root $VOICERAG_ROOT --models
```

---

## Step 3 — Inspect the schema before assuming anything (10 minutes)

```bash
python scripts/02_inspect_schema.py --root $VOICERAG_ROOT
```

Prints the real parquet schema, per-language row counts, passage-length distributions, and a few sample rows. **The corpus builder adapts to what this finds rather than hard-coding column names** — HuggingFace dataset schemas drift, and guessing here costs you a day.

Send me the output; it determines the exact join keys for canonical chunk IDs.

---

## Step 4 — Day-1 blockers (both are sbatch jobs)

```bash
sbatch slurm/fertility.sbatch      # tokenizer fertility across 14 languages
sbatch slurm/build_corpus.sbatch   # dedup passages + canonical chunk IDs + pseudo-documents

squeue -u $USER                    # watch
tail -f logs/fertility-*.out
```

**Fertility** decides your chunk-size policy and produces the plot no other team will have.
**Corpus build** produces `passages.parquet` (canonical IDs) and `pseudo_docs.parquet` — everything downstream hangs off these.

---

## Step 5 — Serving the live demo from behind the cluster firewall

Compute nodes are usually not publicly reachable. Two options:

**A. SSH reverse tunnel through the login node** (fine for judging, fragile):
```bash
# on the compute node, after starting your API on :8000
ssh -N -R 8000:localhost:8000 <user>@<login-node>
# then from your laptop
ssh -N -L 8000:localhost:8000 <user>@<login-node>
```

**B. Recommended — split the deployment.** Serve the public demo from a small always-on VM (Render/Fly/Railway/a cheap GPU box) and use the H200 node for *benchmarking and training*. Report H200 numbers with the hardware stated explicitly, and note that the public link runs a reduced configuration. **That's honest and it's judge-proof**; a live link that dies when your SLURM job ends is not.

Decide this by **Aug 19**, not Aug 21.

---

## Daily loop

```bash
ssh <user>@<login-node>
cd ~/voicerag && git pull
salloc --partition=gpu --gres=gpu:h200:8 --time=08:00:00
srun --pty bash
module load cuda/12.4 && source .venv/bin/activate
export VOICERAG_ROOT=$SCRATCH/voicerag
```

Long runs (training, index build, benchmarks) go through `sbatch` so they survive disconnection.

---

## Where things live

| Path | Contents |
|---|---|
| `~/voicerag` | code (git) |
| `$SCRATCH/voicerag/hf_cache` | HuggingFace cache — dataset + models |
| `$SCRATCH/voicerag/data` | processed parquet: passages, pseudo-docs, chunks |
| `$SCRATCH/voicerag/index` | vector index shards |
| `$SCRATCH/voicerag/ckpt` | training checkpoints |
| `$SCRATCH/voicerag/results` | eval outputs, latency traces, plots |
| `~/voicerag/logs` | SLURM stdout/stderr |

**Disk budget:** dataset 56 GB + processed ~80 GB + index ~135 GB + checkpoints ~30 GB ≈ **300 GB minimum**, 500 GB comfortable. Preflight checks your quota against this.
