# Safety audit — what this code touches

You said the pod is sensitive. Here is the full accounting, auditable with the
commands at the bottom.

## Verdict

| Class of operation | Present? |
|---|---|
| Delete files (`rm`, `rmtree`, `unlink`, `os.remove`, `rmdir`) | **None. Zero occurrences.** |
| Move / rename / overwrite outside the data root | **None** |
| `subprocess`, `os.system`, `eval`, `exec` | **None in any Python file** |
| Change permissions / ownership (`chmod`, `chown`) | **None** |
| Kill processes (`kill`, `pkill`) | **None** |
| Disk/partition operations (`dd`, `mkfs`, `fdisk`) | **None** |
| Writes to system paths (`/usr`, `/etc`, `/opt`, `/var`) | **None** |
| Network access | Yes — HuggingFace + PyPI only, both read-only downloads |

## Every write, exhaustively

All confined to `$VOICERAG_ROOT`, which **you choose**:

| File | Line | Writes |
|---|---|---|
| `scripts/01_download.py` | 53, 87 | `mkdir` under `$VOICERAG_ROOT`; HF cache |
| `scripts/02_inspect_schema.py` | 181–182 | `$VOICERAG_ROOT/data/schema_report.json` |
| `src/pseudo_docs.py` | 205, 221–222 | `$VOICERAG_ROOT/data/*.parquet` |
| `src/fertility.py` | 155, 168, 203 | `$VOICERAG_ROOT/results/fertility.{json,png}` |

Nothing else writes anywhere. Every read is `read_parquet` / `read_text` on files
under `$VOICERAG_ROOT`.

## Three changes I made *because* of your pod's layout

**1. No `pip install --user`.** Your `$HOME` is `/workspace` — the shared NFS mount
`master:/home/dgx-i-carbine`. A `--user` install writes to `/workspace/.local` and
can silently upgrade a package your existing `training.ipynb` / `train.py` depends
on. Instead we create an isolated venv **inside your project folder**, with
`--system-site-packages` so it inherits the existing torch/CUDA rather than
downloading a second copy. To undo everything, delete one directory.

**2. Do NOT use `/data`.** Your `df` shows `/data` with the same 22T as the
`overlay` filesystem — that is the **container's writable layer**, not a mounted
volume. Writing 56 GB there means: lost on pod restart, and on many Kubernetes
nodes the overlay is node-local disk shared with other pods, so filling it can
destabilise neighbours. **This is the one genuine "damage the server" risk in the
whole plan.** Verify with `mount | grep -w /data` before considering it.

**3. Use `/workspace/carbine/anurag/voicerag_data`.** NFS-backed, persistent,
1.4 TB free, and inside your own project directory. We need ~300 GB, which is 21%
of what's free — worth confirming nobody else is relying on that headroom.

## Verify this yourself

```bash
cd /workspace/carbine/anurag/voicerag
grep -rnE '\b(rm|rmdir|mv|dd|mkfs|chown|chmod|kill)\b' --include=*.sh .
grep -rnE '(rmtree|os\.remove|os\.unlink|\.unlink\(|os\.rmdir)' --include=*.py .
grep -rnE '(subprocess|os\.system|\beval\(|\bexec\()' --include=*.py .
```

All four should return nothing.

## Kill switch

```bash
pkill -f 01_download.py          # stop a running download
rm -rf /workspace/carbine/anurag/voicerag_data   # remove all data we created
rm -rf /workspace/carbine/anurag/voicerag        # remove the code
```

Nothing outside those two directories is ever touched.
