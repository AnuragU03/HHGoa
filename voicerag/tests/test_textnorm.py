#!/usr/bin/env python3
"""
Regression tests for the shared text normaliser.

WHY THESE EXIST
---------------
The whole suite passed 275/275 while `normalise(s, drop_punct=True)` was
shattering Indic words into consonant fragments, because every test used
Latin-script fixtures. The bug survived because it was never asked about.

These tests are written in the 13 scripts that were actually broken.
"""
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.textnorm import normalise, strip_punct, tokens  # noqa: E402
from src.extractability import classify  # noqa: E402
from src.evaluate_reader import token_f1, exact_match  # noqa: E402

PASS = FAIL = 0


def chk(c, l, d=""):
    global PASS, FAIL
    if c:
        PASS += 1
        print(f"  ok   {l}")
    else:
        FAIL += 1
        print(f"  FAIL {l}  {d}")


# (lang, text, expected word count) -- counts are the natural whitespace count
SCRIPTS = [
    ("hi Devanagari", "औसत तापमान रहता है", 4),
    ("bn Bengali", "ফ্ৰেংক গিফৰ্ডে তিনিগৰাকী মহিলাক বিয়া কৰাইছিল", 6),
    ("gu Gujarati", "ગુજરાતી ભાષા બોલાય છે", 4),
    ("pa Gurmukhi", "ਪੰਜਾਬੀ ਇੱਕ ਸੁੰਦਰ ਭਾਸ਼ਾ ਹੈ", 5),
    ("or Odia", "ଓଡ଼ିଆ ଭାରତର ଏକ ଭାଷା", 4),
    ("ta Tamil", "தமிழ் மொழி இந்தியாவின் பழமையான மொழி", 5),
    ("te Telugu", "తెలుగు భారతదేశపు ఒక భాష", 4),
    ("kn Kannada", "ಕನ್ನಡ ಒಂದು ಸುಂದರ ಭಾಷೆ", 4),
    ("ml Malayalam", "കേരളം ഇന്ത്യയുടെ തെക്കുപടിഞ്ഞാറൻ സംസ്ഥാനമാണ്", 4),
    ("ur Arabic", "کیا آپ ٹھیک ہیں", 4),
    ("en Latin", "Frank Gifford married three women", 5),
]

print("[word count survives punctuation stripping]")
for name, text, want in SCRIPTS:
    got = len(tokens(text))
    chk(got == want, f"{name:14s} {want} words -> {got}", text)

print("\n[combining marks are preserved]")
for name, text, _ in SCRIPTS:
    marks_in = sum(1 for ch in text if unicodedata.category(ch)[0] == "M")
    marks_out = sum(1 for ch in strip_punct(text) if unicodedata.category(ch)[0] == "M")
    chk(marks_in == marks_out, f"{name:14s} {marks_in} marks kept", f"{marks_in} -> {marks_out}")

print("\n[punctuation IS still stripped]")
chk(tokens("hello, world! (really)") == ["hello", "world", "really"], "latin punctuation")
chk(tokens("नमस्ते, दुनिया!") == ["नमस्ते", "दुनिया"], "devanagari with latin punctuation")
chk(tokens("यह एक वाक्य है।") == ["यह", "एक", "वाक्य", "है"], "danda U+0964 is punctuation")
chk(tokens("१००% सही") == ["१००", "सही"], "percent sign is a symbol")

print("\n[zero-width joiners do not split a word]")
zwnj = "‌"
chk(len(tokens(f"अ{zwnj}ब")) == 1, "ZWNJ deleted, not spaced")
chk(len(tokens(f"क‍ख")) == 1, "ZWJ deleted, not spaced")

print("\n[indic digits are kept as digits]")
chk(tokens("९० दिन") == ["९०", "दिन"], "devanagari digits")
chk(tokens("৯০ দিন") == ["৯০", "দিন"], "bengali digits")

print("\n[the downstream metrics are fixed]")
gold_bn = "ফ্ৰেংক গিফৰ্ডে তিনিগৰাকী মহিলাক বিয়া কৰাইছিল"
chk(exact_match(gold_bn, gold_bn) == 1.0, "identical Bengali strings exact-match")
chk(exact_match(gold_bn, gold_bn + "।") == 1.0, "trailing danda does not break exact match")
chk(token_f1(gold_bn, gold_bn) == 1.0, "identical Bengali strings score F1 1.0")

# The failure the shattering caused: two DIFFERENT Malayalam sentences sharing
# no words used to score high F1 because they shared consonants.
a = "കേരളം ഇന്ത്യയുടെ തെക്കുപടിഞ്ഞാറൻ സംസ്ഥാനമാണ്"
b = "മുംബൈ മഹാരാഷ്ട്രയുടെ തലസ്ഥാന നഗരമാണ്"
chk(token_f1(a, b) == 0.0, f"unrelated Malayalam sentences score 0.0, got {token_f1(a, b)}")

print("\n[classify agrees with a human]")
psg_hi = "कैरिबियन में न्यूनतम औसत ७३.३ डिग्री और अधिकतम ८२.९ डिग्री रहता है"
chk(classify("न्यूनतम औसत ७३.३ डिग्री", psg_hi) == "exact", "true Hindi span is exact")
chk(classify("मुंबई महाराष्ट्र की राजधानी है", psg_hi) == "none",
    f"unrelated Hindi sentence is none, got {classify('मुंबई महाराष्ट्र की राजधानी है', psg_hi)}")

print("\n[normalise without drop_punct is unchanged]")
chk(normalise("  Hello   World  ") == "hello world", "collapse + lowercase")
chk(normalise("नमस्ते, दुनिया!") == "नमस्ते, दुनिया!", "punctuation kept when not dropping")

print("")
print("[audio-event tags never reach retrieval]")
from src.textnorm import strip_audio_events as _ev
chk(_ev("Solar system based [background noise]")[0] == "Solar system based",
    "trailing provider tag removed")
chk(_ev("[music] " + psg_hi)[0] == psg_hi, "leading tag removed, Indic text intact")
chk(_ev("what is (laughter) the capital")[0] == "what is the capital",
    "parenthesised tag removed mid-sentence")
chk(_ev("[background noise]")[0] == "", "a transcript that is only noise cleans to empty")
chk(_ev(psg_hi)[0] == psg_hi, "a clean query is returned untouched")
_long = "cost (including all applicable taxes and the delivery surcharge) total"
chk(_ev(_long)[0] == _long, "a long bracketed clause is content, not an annotation")
chk(_ev("a [b] c (d)")[1] == ["[b]", "(d)"], "removed tags are reported, not swallowed")

print(f"\n{'='*50}\n  {PASS} passed, {FAIL} failed\n{'='*50}")
sys.exit(1 if FAIL else 0)
