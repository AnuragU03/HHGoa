#!/usr/bin/env python3
"""
Build the serving index: chunk -> embed -> save, one index per language.

WHY PER-LANGUAGE INDICES, NOT ONE BIG ONE
-----------------------------------------
MSMARCO-XI is a PARALLEL corpus: the same passage exists in all 15 views. A
single pooled index would rank a query against 15 near-identical copies of every
passage, so the top-k would fill with translations of one document and recall
would look great while diversity collapsed. Per-language indices also keep each
one small enough to hold in the MIG slice's 32 GB and make the language a
routing decision rather than a ranking one.

WHICH CHUNKER -- BUILD SEVERAL
------------------------------
FW has the highest nDCG@5 (0.705 on hi/ta/bn) and the fewest chunks. But the
CORRECTED protocol says that ranking is confounded: at an equal 400-word context
budget FCC leads b_nDCG (0.669) and DFC leads b_hit (0.905), while FW falls to
5th. That correction is the strongest result in the project, and a demo that
serves one strategy cannot show it.

So build several. The comparison then runs LIVE on whatever the judge types,
instead of being a table they have to trust.

  python src/index_build.py --langs hi,ta,bn --strategies FW,FCC,DFC
  python src/index_build.py --strategies FW      # all 14, serving only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.chunkers.base import Document  # noqa: E402
from src.chunkers.strategies import build as build_chunker  # noqa: E402
from src.schema_utils import (default_root, iter_passages, load_report,  # noqa: E402
                              norm_lang, pick_device)


def docs_for_language(root: Path, lang: str, max_docs: int):
    """Yield Documents built from a language's validation split."""
    import polars as pl

    rep = load_report(root)
    fmap, pmap = rep["field_mapping"], rep["passage_mapping"]
    pcol, qid_c, lang_c = fmap["passages"], fmap["query_id"], fmap.get("lang")
    t_key, en_key, sel_key = pmap["text"], pmap.get("text_en"), pmap.get("is_selected")

    for fp in rep["files"]:
        if "val" not in Path(fp).name:
            continue
        if norm_lang(Path(fp).name[:3]) != lang:
            continue
        df = pl.read_parquet(fp, columns=[c for c in (qid_c, lang_c, pcol) if c],
                             n_rows=max_docs)
        for qid, plist in zip(df[qid_c].to_list(), df[pcol].to_list()):
            texts, ids = [], []
            for idx, text, _en, _sel, _u in iter_passages(plist, t_key, en_key, sel_key, None):
                if isinstance(text, str) and text.strip():
                    texts.append(text)
                    ids.append(f"{qid}:{idx}")
            if texts:
                yield Document.from_blocks(f"q{qid}", lang, texts, ids)
        return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--langs", default=None, help="comma-separated ISO-2; default all 14")
    ap.add_argument("--strategies", default="FW",
                    help="comma-separated. Build several to make the chunking "
                         "comparison LIVE in the demo: FW,FCC,DFC")
    ap.add_argument("--max-docs", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import numpy as np
    from src.evaluate_retrieval import Embedder

    root = args.root.expanduser().resolve() if args.root else default_root()
    out = args.out or (root / "index")
    out.mkdir(parents=True, exist_ok=True)

    all_langs = ["as", "bn", "gu", "hi", "kn", "ml", "mr", "ne",
                 "or", "pa", "sa", "ta", "te", "ur"]
    langs = args.langs.split(",") if args.langs else all_langs

    model = args.model
    if model is None:
        hits = list((root / "hf_cache" / "hub").glob("models--BAAI--bge-m3/snapshots/*"))
        model = str(hits[0]) if hits else "BAAI/bge-m3"
    device = pick_device()
    print(f"==> model {model} on {device}\n==> strategies {args.strategies}\n==> out {out}\n")

    emb = Embedder(model, device, args.batch, args.max_len)
    fert = {}
    fp = root / "results" / "fertility.json"
    if fp.exists():
        fert = {k: v["fertility_vs_english"]
                for k, v in json.loads(fp.read_text())["per_language"].items()}

    strategies = [s.strip().upper() for s in args.strategies.split(",") if s.strip()]
    manifest = {"model": model, "strategies": strategies, "max_len": args.max_len,
                "dim": emb.dim, "default_strategy": strategies[0], "indices": {}}

    # Documents are parsed ONCE per language and reused across strategies. Parsing
    # the parquet again per strategy would triple the slowest part of the build
    # for no reason -- chunking is milliseconds, reading 55 GB of parquet is not.
    for lang in langs:
        docs = list(docs_for_language(root, lang, args.max_docs))
        if not docs:
            print(f"  {lang}: no documents found — skipping")
            continue
        for strat in strategies:
            t0 = time.time()
            chunker = build_chunker(strat, fertility=fert.get(lang, 1.0))
            chunks, meta = [], []
            for doc in docs:
                for c in chunker.chunk(doc):
                    chunks.append(c.text)
                    # chunk_id is a METHOD on Chunk (n_words beside it is a
                    # property), so the bare attribute is a bound method and
                    # json.dumps dies -- after the embedding is already done.
                    meta.append({"chunk_id": c.chunk_id(), "doc_id": doc.doc_id,
                                 "block_ids": list(c.block_ids or [])})
            if not chunks:
                continue
            vecs = emb.encode(chunks).cpu().numpy().astype("float16")
            key = f"{lang}__{strat}"
            np.save(out / f"{key}.vecs.npy", vecs)
            (out / f"{key}.chunks.json").write_text(
                json.dumps({"texts": chunks, "meta": meta}, ensure_ascii=False))
            mb = vecs.nbytes / 2**20
            manifest["indices"][key] = {
                "lang": lang, "strategy": strat, "n_docs": len(docs),
                "n_chunks": len(chunks), "index_mb": round(mb, 1),
                "chunks_per_doc": round(len(chunks) / len(docs), 2),
                "mean_chunk_words": round(
                    sum(len(c.split()) for c in chunks) / len(chunks), 1)}
            print(f"  {lang} {strat:5s}: {len(docs):,} docs -> {len(chunks):,} chunks "
                  f"({len(chunks)/len(docs):.1f}/doc, {mb:.1f} MB, {time.time()-t0:.1f}s)")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    tot = sum(v["index_mb"] for v in manifest["indices"].values())
    print(f"\n==> {len(manifest['indices'])} indices, {tot:.1f} MB total")
    print(f"==> wrote {out/'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
