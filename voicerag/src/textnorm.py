#!/usr/bin/env python3
"""
The one text normaliser. Every metric in this repo must use it.

THE BUG THIS MODULE EXISTS TO FIX
---------------------------------
The obvious way to strip punctuation is `re.sub(r"[^\\w\\s]", " ", s)`. In
Python's `re`, `\\w` means "alphanumeric" as decided by `str.isalnum()`, and
`str.isalnum()` is False for Unicode category **Mn/Mc** -- the combining marks
that carry the VOWELS in every Brahmic script.

So `[^\\w\\s]` deletes the vowel signs and the virama, and because it replaces
them with a SPACE it also splits the word at each one:

    ফ্ৰেংক গিফৰ্ডে তিনিগৰাকী মহিলাক বিয়া কৰাইছিল      6 words
    ফ ৰ ক গ ফৰ ড ত ন গৰ ক মহ ল ক ব য কৰ ইছ ল          18 fragments

Latin and Arabic script survive untouched, so the bug is invisible in English
and in Urdu, and silently destroys the other 13 languages. Every token-level
number computed through it -- token-F1, exact match, subsequence, overlap80,
the reader's own IDF span scorer -- was measuring consonant fragments rather
than words.

THE FIX
-------
Classify by Unicode category instead of by `\\w`:

    P*, S*   punctuation and symbols  -> replaced with a space (word boundary)
    Cf       ZWJ / ZWNJ / bidi marks  -> DELETED, not spaced (they sit INSIDE
                                         a word; spacing them re-splits it)
    L*, N*, M*                        -> kept (M* is the whole point)

`str.translate` with a self-populating table gives C-speed lookup after the
first few hundred characters, so this is not slower than the regex in practice.
"""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


class _PunctTable(dict):
    """ord -> replacement, filled in on first sight of each codepoint."""

    def __missing__(self, o: int) -> str | None:
        cat = unicodedata.category(chr(o))
        if cat[0] in ("P", "S"):
            v: str | None = " "
        elif cat == "Cf":
            v = None          # str.translate deletes on None
        else:
            v = chr(o)
        self[o] = v
        return v


_PUNCT_TABLE = _PunctTable()


def strip_punct(s: str) -> str:
    """Punctuation and symbols -> space; format controls -> gone. Marks kept."""
    return s.translate(_PUNCT_TABLE)


def normalise(s: str, drop_punct: bool = False) -> str:
    """NFKC + casefold + whitespace collapse, optionally punctuation-stripped."""
    s = unicodedata.normalize("NFKC", s).lower()
    if drop_punct:
        s = strip_punct(s)
    return _WS.sub(" ", s).strip()


def tokens(s: str) -> list[str]:
    return normalise(s, True).split()
