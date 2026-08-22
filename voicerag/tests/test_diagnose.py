#!/usr/bin/env python3
"""Tests for the oracle span search. Pure python, no deps."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diagnose_reader import best_span_f1  # noqa: E402
from src.evaluate_reader import token_f1  # noqa: E402
from src.extractability import normalise  # noqa: E402

PASS = FAIL = 0


def chk(c, l, d=""):
    global PASS, FAIL
    if c:
        PASS += 1
        print(f"  ok   {l}")
    else:
        FAIL += 1
        print(f"  FAIL {l}  {d}")


def brute(passage: str, gold: str) -> float:
    """Reference implementation: score every span from scratch."""
    w = normalise(passage, True).split()
    return max([0.0] + [token_f1(" ".join(w[i:j]), gold)
                        for i in range(len(w)) for j in range(i + 1, len(w) + 1)])


G = lambda s: normalise(s, True).split()  # noqa: E731

print("[exact recovery]")
f1, txt = best_span_f1("the average cost was 9438 dollars in 1980", G("9438 dollars"))
chk(abs(f1 - 1.0) < 1e-9, "verbatim span scores 1.0", f1)
chk(txt == "9438 dollars", "and returns the span itself", txt)

f1, _ = best_span_f1("Caribbean average low of 73.3 degrees to a high of 82.9",
                     G("average low of 73.3 degrees"))
chk(abs(f1 - 1.0) < 1e-9, "span at the start of a longer passage", f1)

print("\n[partial]")
f1, _ = best_span_f1("participants felt more rested after the trial", G("it improves sleep quality"))
chk(f1 == 0.0, "no shared content tokens -> 0.0", f1)

f1, _ = best_span_f1("the eyelid oil glands become infected by bacteria",
                     G("infected oil glands"))
chk(0.0 < f1 < 1.0, "reordered tokens score between 0 and 1", f1)

print("\n[agrees with brute force]")
CASES = [
    ("the quick brown fox jumps over the lazy dog", "brown fox jumps"),
    ("mumbai is the capital of maharashtra state in western india", "capital of maharashtra"),
    ("a b c d e f g h", "c e g"),
    ("styes are caused by infections of the eyelid oil glands", "infections of the eyelid"),
    ("one two three", "three two one"),
    ("repeated repeated repeated word", "repeated word"),
]
for psg, gold in CASES:
    got, _ = best_span_f1(psg, G(gold))
    want = brute(psg, gold)
    chk(abs(got - want) < 1e-9, f"{gold!r:30s} -> {got:.4f}", f"brute={want:.4f}")

print("\n[edge cases]")
chk(best_span_f1("", G("x")) == (0.0, ""), "empty passage")
chk(best_span_f1("some text", [])[0] == 0.0, "empty gold")
chk(best_span_f1("only", G("only"))[0] == 1.0, "single word both sides")

print("\n[the ceiling is a real bound]")
# The oracle must never be beaten by any concrete span -- that is what makes the
# ladder in diagnose_reader.py a valid decomposition.
psg = "annual rainfall in cherrapunji averages 11777 millimetres per year"
gold = "11777 millimetres"
ceil, _ = best_span_f1(psg, G(gold))
w = normalise(psg, True).split()
worst = max(token_f1(" ".join(w[i:j]), gold)
            for i in range(len(w)) for j in range(i + 1, len(w) + 1))
chk(ceil >= worst - 1e-9, "no span exceeds the oracle", f"{ceil} vs {worst}")


print("\n[the ladder is monotone]")
# oracle over a sentence <= oracle over the passage containing it <= oracle over all.
# If this ever inverts, the loss decomposition prints negative bars and the whole
# diagnosis is unreadable.
PSG = ("Cantaloupe vines take 90 days from seed to ripe fruit. "
       "Pollinated flowers develop into cantaloupes in up to 45 days.")
SENT_A = "Cantaloupe vines take 90 days from seed to ripe fruit."
SENT_B = "Pollinated flowers develop into cantaloupes in up to 45 days."
gt = G("90 days")
f_all, _ = best_span_f1(PSG, gt)
f_a, _ = best_span_f1(SENT_A, gt)
f_b, _ = best_span_f1(SENT_B, gt)
chk(f_a <= f_all + 1e-9, "sentence oracle <= passage oracle", f"{f_a} vs {f_all}")
chk(f_b <= f_all + 1e-9, "distractor sentence oracle <= passage oracle")
chk(f_a > f_b, "the answering sentence beats the distractor", f"{f_a} vs {f_b}")
chk(abs(f_a - 1.0) < 1e-9, "answering sentence is a perfect ceiling")

print("\n[a longer passage never lowers the ceiling]")
for extra in ("", " Melons need warm soil.", " Melons need warm soil. Water them weekly."):
    f, _ = best_span_f1(SENT_A + extra, gt)
    chk(abs(f - 1.0) < 1e-9, f"ceiling holds with {len(extra.split())} extra words")

print(f"\n{'='*50}\n  {PASS} passed, {FAIL} failed\n{'='*50}")

sys.exit(1 if FAIL else 0)
