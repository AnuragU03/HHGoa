# Results

Every number claimed in the README, `/about`, `/guardrails` and the writeup has a
file here behind it. These are the runs that survived the GPU pod; the scripts
that produced them are named per row.

| file | produced by | what it backs |
|---|---|---|
| `retrieval_eval.json` | `src/evaluate_retrieval.py` | the 7-strategy chunking table; FW nDCG@5 0.7052, and the equal-budget inversion |
| `reader_diagnosis.json` | `src/diagnose_reader.py` | the oracle ladder; `oracle_any` 0.7147 is the hard extractive ceiling |
| `extractability_english.json` | `src/extractability.py` | 45.9% of English answers appear verbatim |
| `extractability_translated.json` | `src/extractability.py` | **8.2%** verbatim on the served corpus — the ceiling's cause |
| `fertility.json` | `src/fertility.py` | per-language tokenizer fertility, 1.229× to 1.808×, which sets the word budgets |
| `reader_eval.json` | `src/evaluate_reader.py` | shipped reader F1 |
| `router_config.json` | `src/router.py` | `tau_extract` per language. **Sized from English extractability, not the served 8.2% — annotated and NOT wired in.** |
| `cpu_optimisation.json` | `scripts/optimize_cpu.py` | CPU rejected: `p100_within_budget` **false** for every config, best 303.5 ms at 12 threads |
| `latency_embed.json` | `scripts/bench_latency.py --embed-only` | CPU query embedding, P100 229.9 ms |

## Reading `latency_embed.json` correctly

It reports `within_budget_pct: 99.0`. That is 99% of **queries**, not a pass.
The task grades **P100**, which is 229.9 ms — over the 200 ms budget. Paired with
`cpu_optimisation.json`, the conclusion is that CPU serving does not meet the
target. The 200 ms result is a **GPU** result. Do not quote these two files as if
they showed otherwise.

## `other-runs/`

Earlier runs, kept rather than deleted. They disagree with the canonical files
above and the disagreements are informative:

- `retrieval_eval (1|2).json` cover 14 languages but at ~300 chunks per language
  — a smoke run, not the 400-query-per-language evaluation.
- `retrieval_eval (earlier).json` is 3 languages with FW at nDCG 0.6719, from a
  different index build. Every calibrated number moves when the index moves.
- `reader_diagnosis (earlier).json` reports `oracle_any` 0.8306 against the
  canonical 0.7147.

Quote only the canonical files, and only what the run that wrote them printed.
