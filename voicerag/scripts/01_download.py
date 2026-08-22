#!/usr/bin/env python3
"""
Download MSMARCO-XI (+ models) into --root. Everything (HF cache included) stays
under that directory; nothing is written anywhere else.

  python scripts/01_download.py --root $VOICERAG_ROOT            # dataset
  python scripts/01_download.py --root $VOICERAG_ROOT --models   # models too
  python scripts/01_download.py --root $VOICERAG_ROOT --dry-run  # size only

Resumable: re-running after an interruption continues where it stopped.
Run under nohup — 55.6 GB takes a while.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.schema_utils import default_root  # noqa: E402

DATASET_REPO = "ai4bharat/MSMARCO-XI"

# Pinned so a silent upstream change can't invalidate a night of results.
MODELS = [
    "BAAI/bge-m3",                    # retrieval embedder (fine-tune target)
    "BAAI/bge-reranker-v2-m3",        # cross-encoder reranker
    "sentence-transformers/all-MiniLM-L6-v2",   # ANOVA second embedding model
]

MIN_FREE_GB = 200   # 56 dataset + ~80 processed + ~40 index + ~20 ckpt


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def set_caches(root: Path) -> None:
    """Force every cache onto the data root. Must run before huggingface_hub imports."""
    hf = root / "hf_cache"
    # Only enable hf_transfer if the package is actually present.
    try:
        import hf_transfer  # noqa: F401
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    except Exception:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    for key, val in {
        "HF_HOME": hf,
        "HF_DATASETS_CACHE": hf / "datasets",
        "TRANSFORMERS_CACHE": hf / "transformers",
        "XDG_CACHE_HOME": hf / "xdg",
    }.items():
        os.environ[key] = str(val)
        if isinstance(val, Path):
            val.mkdir(parents=True, exist_ok=True)


def check_space(root: Path, need_gb: int = MIN_FREE_GB) -> None:
    usage = shutil.disk_usage(root)
    free_gb = usage.free / 2**30
    print(f"  free space at {root}: {free_gb:.0f} GB")
    if free_gb < need_gb:
        print(
            f"\n  !! Only {free_gb:.0f} GB free, need >= {need_gb} GB.\n"
            f"     (dataset 56 + processed ~80 + index ~40 + checkpoints ~20)\n"
            f"     Point --root at a larger filesystem or request more quota.",
            file=sys.stderr,
        )
        sys.exit(2)


def repo_size(repo_id: str, repo_type: str) -> int:
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo_id, repo_type=repo_type, files_metadata=True)
    return sum(f.size or 0 for f in (info.siblings or []))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None,
                    help="data root; defaults to $VOICERAG_ROOT or <repo>/../voicerag_data")
    ap.add_argument("--models", action="store_true", help="also download models")
    ap.add_argument("--dataset", default=DATASET_REPO)
    ap.add_argument("--dry-run", action="store_true", help="report sizes, download nothing")
    ap.add_argument("--workers", type=int, default=8, help="parallel download workers")
    args = ap.parse_args()

    root = (args.root.expanduser().resolve() if args.root else default_root())
    print(f"==> data root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    set_caches(root)
    check_space(root)

    # Import AFTER env vars are set, so the hub picks up our cache paths.
    from huggingface_hub import snapshot_download

    print(f"\n==> HF_HOME = {os.environ['HF_HOME']}")

    targets: list[tuple[str, str]] = [(args.dataset, "dataset")]
    if args.models:
        targets += [(m, "model") for m in MODELS]

    total = 0
    for repo_id, repo_type in targets:
        try:
            size = repo_size(repo_id, repo_type)
            total += size
            print(f"  {repo_type:8s} {repo_id:45s} {human(size)}")
        except Exception as exc:  # network/auth issues surface here, not mid-download
            print(f"  {repo_type:8s} {repo_id:45s} size unknown ({exc})")
    print(f"  {'':8s} {'TOTAL':45s} {human(total)}")

    if args.dry_run:
        print("\n(dry run — nothing downloaded)")
        return 0

    for repo_id, repo_type in targets:
        print(f"\n==> downloading {repo_type} {repo_id}")
        # NB: huggingface_hub >= 1.0 removed `resume_download`; resuming is the
        # default behaviour now. Passing it raises TypeError on hub 1.13.
        path = snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            max_workers=args.workers,
        )
        print(f"    -> {path}")

    print(
        "\n==> done.\n"
        "    Next: python scripts/02_inspect_schema.py --root $VOICERAG_ROOT"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
