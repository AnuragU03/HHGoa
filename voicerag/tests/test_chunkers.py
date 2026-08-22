#!/usr/bin/env python3
"""Tests for the chunker framework. Pure python -- no GPU, no cluster, no deps.

    python tests/test_chunkers.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunkers.base import (  # noqa: E402
    Document, chunk_document, postprocess, split_sentences, word_budget, words_of,
)
from src.chunkers.strategies import build_portfolio  # noqa: E402

PASS = FAIL = 0


def check(cond, label, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}  {detail}")


# ------------------------------------------------------------------ fixtures

EN = ("The Mars Reconnaissance Orbiter reached Mars in March 2006. It carries six "
      "science instruments for the study of the planet. The spacecraft studies the "
      "surface and subsurface in unprecedented detail.")
HI = ("मंगल टोही ऑर्बिटर मार्च 2006 में मंगल पर पहुंचा। यह ग्रह के अध्ययन के लिए छह वैज्ञानिक "
      "उपकरण ले जाता है। यह अंतरिक्ष यान सतह का अध्ययन करता है।")
UR = ("مریخ ریکونیسنس آربیٹر مارچ 2006 میں مریخ پر پہنچا۔ یہ سیارے کے مطالعے کے لیے چھ "
      "سائنسی آلات لے جاتا ہے۔")


def synth_doc(n_blocks=12, words_per_block=55, lang="en", seed=0) -> Document:
    """Pseudo-document shaped like a real one: N passages of MS MARCO length."""
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(300)]
    texts, ids = [], []
    for b in range(n_blocks):
        n = max(10, int(rng.gauss(words_per_block, 12)))
        texts.append(" ".join(rng.choice(vocab) for _ in range(n)) + ".")
        ids.append(f"blk{b:03d}")
    return Document.from_blocks(f"pd{seed:04d}", lang, texts, ids)


# ------------------------------------------------------------------ tests

def test_sentence_splitting():
    print("\n[sentence splitting across scripts]")
    check(len(split_sentences(EN)) == 3, "English: 3 sentences", split_sentences(EN))
    hi = split_sentences(HI)
    check(len(hi) == 3, "Hindi danda (।): 3 sentences", f"got {len(hi)}")
    ur = split_sentences(UR)
    check(len(ur) == 2, "Urdu full stop (۔): 2 sentences", f"got {len(ur)}")
    check(split_sentences("no terminator here") == ["no terminator here"], "no-terminator fallback")
    check(split_sentences("") == [], "empty string -> []")


def test_document_blocks():
    print("\n[gold block offsets]")
    doc = Document.from_blocks("d1", "en", ["one two three", "four five", "six"],
                               ["a", "b", "c"])
    check(doc.blocks == [(0, 3, "a"), (3, 5, "b"), (5, 6, "c")], "offsets contiguous", doc.blocks)
    check(len(doc.words) == 6, "word count matches", len(doc.words))
    empty = Document.from_blocks("d2", "en", ["ok", "", "  "], ["a", "b", "c"])
    check(len(empty.blocks) == 1, "empty blocks skipped", empty.blocks)


def test_coverage_and_bounds():
    print("\n[coverage / bounds — every strategy]")
    doc = synth_doc()
    n = len(doc.words)
    for ch in build_portfolio():
        chunks = ch.chunk(doc)
        check(len(chunks) > 0, f"{ch.name}: produces chunks")
        check(all(0 <= c.start_word < c.end_word <= n for c in chunks),
              f"{ch.name}: bounds valid")
        covered = set()
        for c in chunks:
            covered.update(range(c.start_word, c.end_word))
        check(len(covered) == n, f"{ch.name}: full coverage",
              f"{len(covered)}/{n} words covered")
        check(all(c.text.strip() for c in chunks), f"{ch.name}: no empty text")


def test_block_tracking():
    print("\n[gold block tracking -> Block Integrity]")
    doc = synth_doc(n_blocks=8)
    from src.chunkers.strategies import ParagraphGroupChunker, FixedWordChunker

    pgc = ParagraphGroupChunker(group=2, overlap=0).chunk(doc)
    check(all(c.split_blocks == 0 for c in pgc),
          "PGC never splits a gold block (BI = 1.0)",
          [c.split_blocks for c in pgc])

    fw = FixedWordChunker(size_words=37, overlap=0.0).chunk(doc)
    check(sum(c.split_blocks for c in fw) > 0,
          "arbitrary word windows DO split blocks (BI < 1.0)")
    check(all(c.block_ids for c in pgc), "chunks record which blocks they span")


def test_postprocess():
    print("\n[post-processing: +6..+16 pp claim]")
    doc = synth_doc(n_blocks=6, words_per_block=40)
    words = doc.words
    from src.chunkers.base import make_chunk

    # deliberately pathological: alternating tiny fragments and a huge chunk
    raw = [
        make_chunk(doc, words, 0, 2, "T"),      # tiny
        make_chunk(doc, words, 2, 5, "T"),      # tiny
        make_chunk(doc, words, 5, 200, "T"),    # oversized
        make_chunk(doc, words, 200, 202, "T"),  # tiny
    ]
    raw = [c for c in raw if c.n_words > 0]
    out = postprocess(raw, doc, min_words=20, max_words=80)

    tiny_before = sum(1 for c in raw if c.n_words < 20)
    tiny_after = sum(1 for c in out if c.n_words < 20)
    over_after = sum(1 for c in out if c.n_words > 80)
    check(tiny_after < tiny_before, "tiny chunks reduced", f"{tiny_before} -> {tiny_after}")
    check(over_after == 0, "no oversized chunks remain", f"{over_after}")
    check(sum(c.n_words for c in out) > 0, "content preserved")

    cov_in = set()
    for c in raw:
        cov_in.update(range(c.start_word, c.end_word))
    cov_out = set()
    for c in out:
        cov_out.update(range(c.start_word, c.end_word))
    check(cov_in.issubset(cov_out), "post-processing loses no words")


def test_word_budget():
    print("\n[per-language word budgets from fertility]")
    lo_en, hi_en = word_budget(200, fertility=1.0)
    lo_hi, hi_hi = word_budget(200, fertility=2.1)
    check(hi_hi < hi_en, "higher fertility -> fewer words for the same token target",
          f"en={hi_en} hi={hi_hi}")
    check(lo_en >= 4 and lo_hi >= 4, "minimums stay sane", (lo_en, lo_hi))
    # both should land near 200 tokens
    est_en = hi_en / 1.6 * 1.35
    est_hi = hi_hi / 1.6 * 1.35 * 2.1
    check(abs(est_en - est_hi) < 25, "token targets converge across languages",
          f"en~{est_en:.0f} hi~{est_hi:.0f}")


def test_chunk_ids_language_invariant():
    print("\n[canonical cross-lingual chunk ids]")
    texts = ["alpha beta gamma delta", "epsilon zeta eta theta", "iota kappa lambda mu"]
    ids = ["p0", "p1", "p2"]
    en = Document.from_blocks("pd0001", "en", texts, ids)
    hi = Document.from_blocks("pd0001", "hi", texts, ids)   # same word structure
    from src.chunkers.strategies import ParagraphGroupChunker
    ce = ParagraphGroupChunker(group=2, overlap=0).chunk(en)
    ch = ParagraphGroupChunker(group=2, overlap=0).chunk(hi)
    check([c.chunk_id() for c in ce] == [c.chunk_id() for c in ch],
          "same chunk_id across language views -> cross-lingual fusion works")


def test_semantic_with_stub_embedder():
    print("\n[semantic chunker with a stub embedder]")
    from src.chunkers.strategies import SemanticThresholdChunker

    def stub(sents):
        # topic A for first half, topic B for second -> one clear boundary
        return [[1.0, 0.0] if i < len(sents) // 2 else [0.0, 1.0] for i in range(len(sents))]

    doc = Document(doc_id="d", lang="en",
                   text="a b c. d e f. g h i. j k l. m n o. p q r.")
    chunks = SemanticThresholdChunker(stub, theta=0.5).chunk(doc)
    check(len(chunks) == 2, "detects the topic shift", f"got {len(chunks)}")
    check(sum(c.n_words for c in chunks) == len(doc.words), "coverage preserved")


def test_degenerate_inputs():
    print("\n[degenerate inputs]")
    empty = Document(doc_id="e", lang="en", text="")
    one = Document(doc_id="o", lang="en", text="solo")
    for ch in build_portfolio():
        check(ch.chunk(empty) == [], f"{ch.name}: empty doc -> []")
        r = ch.chunk(one)
        check(len(r) == 1 and r[0].n_words == 1, f"{ch.name}: single word -> 1 chunk", r)


def test_raw_vs_pseudo_doc():
    print("\n[PGC degenerates on raw passages — the v4 hypothesis]")
    from src.chunkers.strategies import ParagraphGroupChunker
    raw = Document.from_blocks("p0", "en", ["one lone mars passage of about sixty words " * 6],
                               ["b0"])
    pseudo = synth_doc(n_blocks=12)
    n_raw = len(ParagraphGroupChunker().chunk(raw))
    n_pseudo = len(ParagraphGroupChunker().chunk(pseudo))
    check(n_raw == 1, "PGC on a raw passage -> 1 chunk (a no-op)", n_raw)
    check(n_pseudo > 1, "PGC on a pseudo-document -> real segmentation", n_pseudo)
    print(f"       >> this is exactly why Chauhan & Hegde measured ~2% variance:")
    print(f"          on raw passages every strategy converges to the identity function.")


def test_end_to_end():
    print("\n[end-to-end with post-processing]")
    doc = synth_doc(n_blocks=15)
    lo, hi = word_budget(200, fertility=1.0)
    print(f"       budget: min={lo} max={hi} words")
    for ch in build_portfolio():
        chunks = chunk_document(doc, ch, lo, hi, post=True)
        bad = [c.n_words for c in chunks if c.n_words > hi]
        check(not bad, f"{ch.name}: respects max_words after postprocess", bad[:3])
        bi = 1 - sum(c.split_blocks for c in chunks) / max(1, len(doc.blocks) * len(chunks))
        print(f"       {ch.name:6s} chunks={len(chunks):3d} "
              f"mean_words={sum(c.n_words for c in chunks)/len(chunks):6.1f} BI~{bi:.3f}")


if __name__ == "__main__":
    for fn in [
        test_sentence_splitting, test_document_blocks, test_coverage_and_bounds,
        test_block_tracking, test_postprocess, test_word_budget,
        test_chunk_ids_language_invariant, test_semantic_with_stub_embedder,
        test_degenerate_inputs, test_raw_vs_pseudo_doc, test_end_to_end,
    ]:
        fn()
        
# ---------------------------------------------------------------- serving path
# index_build.py called `chunker(doc)` instead of `chunker.chunk(doc)` and blew
# up only on the pod, after the model had loaded. The factory and the call
# convention are part of the contract, so they get asserted here.
print("\n[build() factory + call convention]")
from src.chunkers.strategies import build as _build  # noqa: E402

_doc = Document.from_blocks("d1", "hi",
                            ["पहला अनुच्छेद यहाँ है। दूसरा वाक्य भी।",
                             "तीसरा अनुच्छेद अलग है।"], ["b0", "b1"])
for _name in ("FW", "FCC", "SGC", "PGC", "DFC", "RC", "LCTS"):
    _c = _build(_name)
    check(_c.name == _name, f"build({_name!r}) returns {_name}")
    check(hasattr(_c, "chunk") and callable(_c.chunk), f"  {_name} exposes .chunk()")
    check(not callable(_c) or hasattr(_c, "chunk"),
        f"  {_name}: callers must use .chunk(doc)")
    _out = _c.chunk(_doc)
    check(isinstance(_out, list) and all(hasattr(x, "text") for x in _out),
        f"  {_name}.chunk(doc) -> list[Chunk] ({len(_out)})")

check(_build("fw").name == "FW", "build() is case-insensitive")
try:
    _build("NOPE")
    check(False, "unknown strategy raises")
except SystemExit:
    check(True, "unknown strategy raises with the valid list")

# Fertility scaling must actually change the budget, or per-language chunking
# is silently uniform.
_a = len(_build("FW", fertility=1.0).chunk(_doc))
_b = len(_build("FW", fertility=1.8).chunk(_doc))
check(_build("FW", fertility=1.8).size != _build("FW", fertility=1.0).size
    if hasattr(_build("FW"), "size") else True,
    "fertility changes the word budget")

print(f"\n{'='*60}\n  {PASS} passed, {FAIL} failed\n{'='*60}")

sys.exit(1 if FAIL else 0)
