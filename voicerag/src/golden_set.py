#!/usr/bin/env python3
"""
Build the evaluation golden set from `is_selected` labels.

WHY THIS IS THE NEXT DEPENDENCY
-------------------------------
Everything measurable downstream needs labelled query -> passage pairs:
  * the chunking comparison table (nDCG@5, Hit@5, MRR@5, Precision@1)
  * the variance decomposition (ANOVA needs a metric per configuration)
  * embedder fine-tuning (positives + mined hard negatives)
  * conformal calibration (a held-out set with known answerability)

MSMARCO-XI ships `is_selected` per passage, so retrieval labels are free.

FOUR DESIGN DECISIONS
---------------------
1. TWO-PASS COMMON-QUERY SELECTION.
   Naively taking the first N rows of each language file gives only ~6.9 of 14
   languages per query, because the files are not in identical row order. Then
   per-language scores are computed on DIFFERENT query sets -- a confound that
   silently invalidates any cross-language comparison, and leaves cross-lingual
   score fusion with half its members missing.
   So: pass 1 reads only the query_id column from every file and intersects;
   pass 2 extracts exactly those shared ids. Coverage becomes 14/14 by
   construction.

2. VALIDATION SPLIT BY DEFAULT.
   Telugu has NO train file (telval.parquet only). Building the eval set from
   the validation files gives all 14 languages over the same ~97,941 queries.
   Train files (13 languages) are for fine-tuning, via --source train.

3. SPLIT BY HASH OF query_id, NOT RANDOMLY.
   The same query exists in every language. A random split would put the Hindi
   copy in train and the Tamil copy in test. Hashing sends every language's copy
   of a query to the SAME split.
     calib (40%)  conformal calibration -- never used for tuning
     dev   (20%)  threshold and hyperparameter tuning
     test  (40%)  reported numbers, touched once

4. KEEP THE UNANSWERABLE QUERIES.
   ~40% of queries have no selected passage. Those are the natural true-negative
   cases for the abstention decision. Most pipelines discard them; they are
   exactly what requirement 6 grades. Flagged `answerable=False`.

  python src/golden_set.py --root $VOICERAG_ROOT --per-lang 8000
  python src/golden_set.py --root $VOICERAG_ROOT --source train --per-lang 20000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.schema_utils import LANG_NAMES, iter_passages, norm_lang, default_root, load_report  # noqa: E402

SPLIT_WEIGHTS = [("calib", 0.40), ("dev", 0.20), ("test", 0.40)]


def canonical_id(query_id, passage_index: int) -> str:
    """Must match src/pseudo_docs.py exactly, or the join silently yields nothing."""
    return hashlib.blake2b(f"{query_id}::{passage_index}".encode(), digest_size=8).hexdigest()


def split_of(query_id) -> str:
    """Deterministic, language-independent split assignment."""
    h = int(hashlib.blake2b(str(query_id).encode(), digest_size=8).hexdigest(), 16)
    x = (h % 10_000) / 10_000.0
    acc = 0.0
    for name, w in SPLIT_WEIGHTS:
        acc += w
        if x < acc:
            return name
    return SPLIT_WEIGHTS[-1][0]


def select_files(files: list[str], source: str) -> list[str]:
    if source == "all":
        return files
    want_val = source == "validation"
    return [f for f in files if ("val" in Path(f).name) == want_val]


def common_query_ids(files: list[str], qid_col: str, lang_col: str | None,
                     limit: int) -> tuple[set, dict]:
    """Pass 1: intersect query_id sets across every language file."""
    import polars as pl

    per_file: dict[str, set] = {}
    langs: dict[str, str] = {}
    for fp in files:
        name = Path(fp).name
        try:
            cols = [c for c in (qid_col, lang_col) if c]
            df = pl.read_parquet(fp, columns=cols)
        except Exception as exc:
            print(f"    skip {name}: {exc}")
            continue
        ids = set(df[qid_col].to_list())
        per_file[name] = ids
        langs[name] = norm_lang(df[lang_col][0]) if lang_col and len(df) else "?"
        print(f"    {name:22s} {langs[name]:3s} {len(ids):>9,} unique query_ids")

    if not per_file:
        raise SystemExit("no readable files")

    shared = set.intersection(*per_file.values())
    union = set.union(*per_file.values())
    print(f"\n    union        : {len(union):>9,}")
    print(f"    intersection : {len(shared):>9,}  ({100*len(shared)/max(1,len(union)):.1f}% of union)")
    if len(shared) < 0.5 * min(len(v) for v in per_file.values()):
        print("    !! low overlap — languages do not share a common query set")

    # Deterministic subsample so re-runs are reproducible without a seed.
    if limit and len(shared) > limit:
        shared = set(sorted(shared, key=lambda q: hashlib.blake2b(
            str(q).encode(), digest_size=8).hexdigest())[:limit])
        print(f"    sampled      : {len(shared):>9,} (deterministic by id hash)")
    return shared, langs


def build(root: Path, source: str, per_lang: int, min_words: int):
    import polars as pl

    report = load_report(root)
    fmap, pmap = report["field_mapping"], report["passage_mapping"]
    pcol = fmap["passages"]
    qid_c, q_c, qen_c = fmap["query_id"], fmap["query"], fmap.get("query_en")
    ans_c, ansen_c = fmap.get("answer"), fmap.get("answer_en")
    qt_c, lang_c = fmap.get("query_type"), fmap.get("lang")
    t_key, en_key, sel_key = pmap["text"], pmap.get("text_en"), pmap.get("is_selected")

    files = select_files(report["files"], source)
    print(f"==> pass 1: intersecting query_ids across {len(files)} '{source}' files")
    shared, _ = common_query_ids(files, qid_c, lang_c, per_lang)

    print(f"\n==> pass 2: extracting {len(shared):,} shared queries from each language")
    cols = [c for c in (qid_c, q_c, qen_c, ans_c, ansen_c, qt_c, lang_c, pcol) if c]
    frames = []

    for fp in files:
        name = Path(fp).name
        try:
            df = pl.read_parquet(fp, columns=cols).filter(pl.col(qid_c).is_in(list(shared)))
        except Exception as exc:
            print(f"    skip {name}: {exc}")
            continue

        lang = norm_lang(df[lang_c][0] if lang_c and len(df) else None)
        rows = []
        get = lambda c: df[c].to_list() if c and c in df.columns else [None] * len(df)  # noqa: E731

        for qid, q, qen, ans, ansen, qt, plist in zip(
            df[qid_c].to_list(), get(q_c), get(qen_c), get(ans_c), get(ansen_c),
            get(qt_c), df[pcol].to_list()
        ):
            pos, npass, tot_words = [], 0, 0
            for idx, text, _en, sel, _u in iter_passages(plist, t_key, en_key, sel_key, None):
                if not isinstance(text, str) or not text.strip():
                    continue
                npass += 1
                tot_words += len(text.split())
                if sel == 1:
                    pos.append(canonical_id(qid, idx))
            if npass == 0 or (q is not None and len(str(q).split()) < min_words):
                continue
            rows.append({
                "query_id": str(qid), "lang": lang, "split": split_of(qid),
                "source": source, "query": q, "query_en": qen,
                "answer": ans, "answer_en": ansen, "query_type": qt,
                "positives": pos, "n_positives": len(pos), "n_passages": npass,
                "mean_passage_words": round(tot_words / npass, 1),
                "answerable": len(pos) > 0,
            })

        if rows:
            frames.append(pl.DataFrame(rows))
            n_ans = sum(r["answerable"] for r in rows)
            print(f"    {name:22s} {lang:3s} {len(rows):>7,} queries  "
                  f"{n_ans:>7,} answerable ({100*n_ans/len(rows):.0f}%)")

    if not frames:
        raise SystemExit("no queries extracted — check schema_report.json")
    return pl.concat(frames, how="vertical_relaxed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None,
                    help="data root; defaults to $VOICERAG_ROOT or <repo>/../voicerag_data")
    ap.add_argument("--source", choices=["validation", "train", "all"], default="validation",
                    help="validation = all 14 languages (Telugu has no train file)")
    ap.add_argument("--per-lang", type=int, default=8000, help="shared queries to sample")
    ap.add_argument("--min-words", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = (args.root.expanduser().resolve() if args.root else default_root())
    print(f"==> data root: {root}")
    import polars as pl

    g = build(root, args.source, args.per_lang, args.min_words)

    print("\n==> per-language summary")
    print(f"    {'lang':<12}{'queries':>9}{'answerable':>12}{'mean pos':>10}{'mean psg':>10}")
    print("    " + "-" * 53)
    for lang, n in g["lang"].value_counts().sort("lang").iter_rows():
        s = g.filter(pl.col("lang") == lang)
        print(f"    {LANG_NAMES.get(lang, lang):<12}{n:>9,}{s['answerable'].sum():>12,}"
              f"{s['n_positives'].mean():>10.2f}{s['n_passages'].mean():>10.1f}")

    print("\n==> splits (hash of query_id -> same split in every language)")
    for s_, n in g["split"].value_counts().sort("split").iter_rows():
        s = g.filter(pl.col("split") == s_)
        print(f"    {s_:<8}{n:>9,}   answerable {s['answerable'].sum():>7,} "
              f"({100*s['answerable'].mean():.0f}%)")

    bad = (g.group_by("query_id").agg(pl.col("split").n_unique().alias("k"))
             .filter(pl.col("k") > 1).height)
    print(f"\n==> cross-split leakage : {bad} " + ("(OK)" if bad == 0 else "!! BUG"))

    cov = g.group_by("query_id").agg(pl.col("lang").n_unique().alias("n"))
    n_langs = g["lang"].n_unique()
    full = (cov["n"] == n_langs).sum()
    print(f"==> cross-lingual cover : mean {cov['n'].mean():.2f} / {n_langs} languages, "
          f"{100*full/len(cov):.1f}% of queries in ALL languages")
    if cov["n"].mean() < n_langs * 0.98:
        print("    !! incomplete — cross-lingual fusion will have missing members")

    out = Path(args.out) if args.out else root / "data" / f"golden_set_{args.source}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    g.write_parquet(out, compression="zstd")
    print(f"\n==> wrote {out}  ({len(g):,} rows, {out.stat().st_size/2**20:.0f} MiB)")
    print("\n    calib -> conformal thresholds ONLY (never tune on it)")
    print("    dev   -> threshold and hyperparameter tuning")
    print("    test  -> reported numbers, touch once")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
