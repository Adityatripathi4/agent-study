# Pilot runs

Early single-model runs (Qwen2.5-Coder-1.5B-Instruct, setups A, B and C only,
no Ct and no repair condition), made in November to check the pipeline and
choose between full and sanitized MBPP. They are kept for the record and are
not part of the report's main results, which come from
`results/raw_sanitized_<model>.jsonl`.

| file | what it is |
|---|---|
| `raw_full.jsonl` | full MBPP, task ids 11-30 |
| `raw_sanitized.jsonl` | sanitized MBPP, the same 20 task ids as the final sweep |
| `cost_benefit.png` | cost vs pass rate for `raw_full.jsonl` |
| `cost_benefit_sanitized.png` | cost vs pass rate for `raw_sanitized.jsonl` |

The scripts still read them, for example
`python name_check.py --glob 'results/pilot/raw_full.jsonl' --variant full`.
