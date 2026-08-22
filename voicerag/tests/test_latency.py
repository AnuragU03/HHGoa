#!/usr/bin/env python3
"""Percentile maths for requirement 4. P100 must be the true max."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_latency import pct, table  # noqa: E402

PASS = FAIL = 0


def chk(c, l, d=""):
    global PASS, FAIL
    if c:
        PASS += 1
        print(f"  ok   {l}")
    else:
        FAIL += 1
        print(f"  FAIL {l}  {d}")


V = [float(x) for x in range(1, 11)]          # 1..10

print("[the brief's percentiles, exactly]")
chk(pct(V, 1.0) == 10.0, "P100 is the MAX, not an interpolation", pct(V, 1.0))
chk(pct(V, 0.50) == 6.0, f"P50 -> {pct(V, .50)}")
chk(pct(V, 0.70) == 8.0, f"P70 -> {pct(V, .70)}")
chk(pct(V, 0.0) == 1.0, "P0 is the min")

print("\n[a slow tail cannot hide]")
tail = [10.0] * 99 + [5000.0]
chk(pct(tail, 1.0) == 5000.0, "one 5 s outlier shows up in P100")
chk(pct(tail, 0.70) == 10.0, "...and does not move P70")
chk(pct(tail, 0.50) == 10.0, "...or P50")

print("\n[edge cases]")
chk(pct([], 0.5) == 0.0, "empty list does not raise")
chk(pct([7.0], 1.0) == 7.0, "single sample")
chk(pct([7.0], 0.5) == 7.0, "single sample, any quantile")

print("\n[table()]")
t = table("x", [10.0, 20.0, 300.0], budget=200.0)
chk(t["p100"] == 300.0, "p100 reported")
chk(t["within_budget_pct"] == 66.7, f"budget share {t['within_budget_pct']}")
chk(set(t) >= {"stage", "n", "mean", "p50", "p70", "p100"},
    "reports exactly the fields the brief asks for")
chk("p95" not in t, "no P95 — the brief says P50/P70/P100")
t2 = table("y", [1.0, 2.0])
chk("within_budget_pct" not in t2, "budget share omitted when no budget given")

print("\n[monotonicity]")
import random  # noqa: E402
random.seed(0)
r = [random.random() * 100 for _ in range(500)]
chk(pct(r, .50) <= pct(r, .70) <= pct(r, 1.0), "P50 <= P70 <= P100")

print(f"\n{'='*50}\n  {PASS} passed, {FAIL} failed\n{'='*50}")
sys.exit(1 if FAIL else 0)
