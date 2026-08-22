#!/usr/bin/env python3
"""Rebuild the serving index from scratch and publish it, in one run.

This exists because the index is the only artefact that cannot be recovered from
git. Everything else in this repo is code; the index is 2 KB of float16 per
chunk and lives nowhere but the machine that built it. When that machine is an
ephemeral GPU pod, "the index" and "the pod" are the same object, and losing one
loses the other. This script breaks that coupling: it rebuilds on any GPU, and
pushes the result somewhere permanent that the server can pull from at boot.

  python scripts/build_and_publish.py --langs hi,bn,kn,mr \
      --strategies FW,FCC,DFC --max-docs 4000 --push you/voicerag-index

Colab, start to finish:

  !git clone https://github.com/you/voicerag && cd voicerag
  !pip -q install polars transformers sentencepiece huggingface_hub
  from huggingface_hub import notebook_login; notebook_login()
  !python scripts/build_and_publish.py --push you/voicerag-index

Only the validation parquet for the requested languages is downloaded --
ai4bharat/MSMARCO-XI is ~55 GB whole, and a Colab disk is not.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.schema_utils import default_root, norm_lang  # noqa: E402

DATASET = "ai4bharat/MSMARCO-XI"
HERE = Path(__file__).resolve().parents[1]


def sh(*cmd: str) -> None:
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    if subprocess.call([str(c) for c in cmd], cwd=HERE) != 0:
        raise SystemExit(f"failed: {' '.join(str(c) for c in cmd)}")


# ------------------------------------------------------------------- download

def val_shards(files: list[str], langs: set[str]) -> list[str]:
    """Validation parquet paths for `langs`, selected the SAME way
    src/index_build.py:docs_for_language selects them -- "val" in the filename
    and norm_lang(name[:3]) matching. Kept as its own function because it is the
    one step that can return an empty list without erroring, and a build that
    quietly indexes zero documents is worse than one that stops.
    """
    return [f for f in files
            if f.endswith(".parquet")
            and "val" in Path(f).name
            and norm_lang(Path(f).name[:3]) in langs]


def download(root: Path, langs: list[str], workers: int) -> None:
    """Fetch only the validation shards for `langs`.

    The file list is read from the hub rather than guessed. A pattern like
    "hin_*" assumes a naming convention that is one rename away from silently
    matching nothing.
    """
    from huggingface_hub import list_repo_files, snapshot_download

    want = set(langs)
    files = list_repo_files(DATASET, repo_type="dataset")
    keep = val_shards(files, want)

    if not keep:
        sample = "\n    ".join(f for f in files[:12] if f.endswith(".parquet"))
        raise SystemExit(
            f"no validation parquet matched {sorted(want)}.\n"
            f"  first parquet paths in the repo:\n    {sample}\n"
            f"  src/index_build.py selects on name[:3] -> norm_lang, so the\n"
            f"  language prefix is what has to match.")

    got = sorted({norm_lang(Path(f).name[:3]) for f in keep})
    print(f"==> {len(keep)} validation shards covering {got}")
    for f in keep:
        print(f"    {f}")
    missing = want - set(got)
    if missing:
        print(f"    !! no validation shard for {sorted(missing)} — skipping those")

    # scripts/02_inspect_schema.py:find_parquets scans root/hf_cache and prefers
    # paths containing "MSMARCO"; schema_utils.resolve_files rebases recorded
    # paths on that same segment. Downloading anywhere else means the schema
    # step finds zero files and stops the build before an index is written.
    dest = root / "hf_cache" / "MSMARCO-XI"
    t0 = time.time()
    snapshot_download(repo_id=DATASET, repo_type="dataset",
                      local_dir=str(dest), allow_patterns=keep,
                      max_workers=workers)
    got_files = sorted(dest.rglob("*.parquet"))
    mb = sum(f.stat().st_size for f in got_files) / 2**20
    print(f"==> {len(got_files)} files, {mb:,.0f} MB, in {time.time() - t0:.0f}s -> {dest}")


# ------------------------------------------------------------------ calibrate

def calibrate(root: Path, langs: list[str], n: int) -> dict | None:
    """Pick tau_topic from the top-1 score distribution of REAL corpus queries.

    Without this the server runs on GuardrailConfig's placeholder 0.35 and says
    so on /guardrails. A guardrail with an uncalibrated threshold is a number
    with no evidence behind it, which is the thing requirement 6 is asking you
    not to ship.
    """
    import polars as pl

    from src.guardrails import calibrate_topic_threshold
    from src.schema_utils import load_report
    from src.serve import Index

    idx = Index(root, langs, None, 0)
    if not idx.langs:
        print("!! no index loaded — skipping calibration")
        return None

    rep = load_report(root)
    qcol, lang_col = rep["field_mapping"]["query"], rep["field_mapping"].get("lang")
    per_lang = max(1, n // max(1, len(idx.langs)))

    scores: list[float] = []
    for lang in sorted(idx.langs):
        shard = next((f for f in rep["files"]
                      if "val" in Path(f).name
                      and norm_lang(Path(f).name[:3]) == lang), None)
        if not shard:
            continue
        cols = [c for c in (qcol, lang_col) if c]
        queries = (pl.read_parquet(shard, columns=cols, n_rows=per_lang)[qcol]
                   .drop_nulls().to_list())
        hits = 0
        for q in queries:
            if not isinstance(q, str) or not q.strip():
                continue
            res = idx.search(q, lang, k=1)   # list[Passage]
            if res:
                scores.append(float(res[0].score))
                hits += 1
        print(f"    {lang}: {hits} queries scored")

    if not scores:
        print("!! no scores collected — skipping calibration")
        return None

    tau = calibrate_topic_threshold(scores, max_false_refusal=0.02)
    out = {"tau_topic": tau, "n": len(scores), "max_false_refusal": 0.02,
           "langs": sorted(idx.langs),
           "note": "2% quantile of top-1 scores over answerable corpus queries; "
                   "98% of genuine questions pass gate 3"}
    p = root / "results" / "guardrail_calibration.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"==> tau_topic={tau} from {len(scores)} queries -> {p}")
    return out


# ----------------------------------------------------------------------- push

def push(root: Path, repo: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    for sub in ("index", "results"):
        d = root / sub
        if not d.exists():
            continue
        print(f"==> uploading {sub}/")
        api.upload_folder(folder_path=str(d), path_in_repo=sub,
                          repo_id=repo, repo_type="dataset")
    print(f"\n==> published https://huggingface.co/datasets/{repo}")
    print(f"    set VOICERAG_INDEX_REPO={repo} in the Space settings")


# ----------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--langs", default="hi,bn,kn,mr")
    ap.add_argument("--strategies", default="FW,FCC,DFC",
                    help="several, so /api/compare runs the chunking study LIVE "
                         "on whatever a judge types")
    ap.add_argument("--max-docs", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--calibrate-n", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--push", default="", metavar="USER/REPO",
                    help="HF dataset to publish to; omit to build only")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve() if args.root else default_root()
    root.mkdir(parents=True, exist_ok=True)
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    print(f"==> root {root}\n==> langs {langs}\n==> strategies {args.strategies}")

    if not args.skip_download:
        download(root, langs, args.workers)

    sh(sys.executable, "scripts/02_inspect_schema.py", "--root", root)

    rep_path = root / "data" / "schema_report.json"
    if not rep_path.exists():
        raise SystemExit(f"!! {rep_path} was not written — the schema step found "
                         f"no parquet under {root/'hf_cache'}")
    rep = json.loads(rep_path.read_text())
    if not rep.get("files"):
        raise SystemExit(f"!! {rep_path} lists no files — nothing to index")
    print(f"==> schema report covers {len(rep['files'])} files")

    sh(sys.executable, "src/index_build.py", "--root", root,
       "--langs", ",".join(langs), "--strategies", args.strategies,
       "--max-docs", args.max_docs, "--batch", args.batch)

    print("\n==> calibrating gate 3 on real corpus queries")
    calibrate(root, langs, args.calibrate_n)

    man_path = root / "index" / "manifest.json"
    if not man_path.exists():
        raise SystemExit(f"!! no index at {man_path} — index_build.py wrote nothing")
    man = json.loads(man_path.read_text())
    if not man.get("indices"):
        raise SystemExit("!! the manifest holds zero indices — refusing to publish "
                         "an empty index")
    mb = sum(v["index_mb"] for v in man["indices"].values())
    chunks = sum(v["n_chunks"] for v in man["indices"].values())
    print(f"\n==> {len(man['indices'])} indices, {chunks:,} chunks, {mb:.0f} MB")

    if args.push:
        push(root, args.push, args.private)
    else:
        print("\n--push USER/REPO to publish. Without it the index dies with "
              "this machine, which is the problem this script exists to solve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
