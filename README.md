# Single Agent vs. Agent Team for Code Generation

Student project, Machine Learning Group, RPTU Kaiserslautern-Landau
(supervisor: Denys Senkin). Hand-in 16.12.2026.

Does splitting code generation between a planner agent and a coder agent beat a
single agent? Four architectures, four small open-weight models, 20 sanitized MBPP
problems, 3 runs each, with and without one repair attempt: 1,920 generations.

| | setup | what it is |
|---|---|---|
| **A** | single agent | task in, code out (the baseline) |
| **B** | plan, then code | one agent plans first (the control) |
| **C** | planner + coder | two agents; the coder sees only the plan |
| **Ct** | planner + coder | as C, but the coder also sees the task |

Each setup also runs with one repair attempt (`--retries 1`), recorded as
`A-r1`, `B-r1`, and so on: a failed attempt sees the test failures and tries once more.

Models: Qwen2.5-Coder-1.5B-Instruct, Qwen3-0.6B, Gemma 3 1B-it (forced to float32)
and Llama 3.2 1B-Instruct. All runs used one Apple M5 Pro (MPS, float32).

## Install

```bash
pip install -r requirements.txt
```

Llama 3.2 and Gemma 3 are gated on Hugging Face: run `huggingface-cli login` and
accept the licence on each model page first.

## Run the experiment

```bash
python run_experiment.py --mock --setups A --limit 5   # 2 s check of the pipeline, no model
./run_all.sh                                          # full sweep, all models and setups
MODELS="qwen25coder" RUNS=1 ./run_all.sh              # one model, quick pass
```

Results append to `results/raw_sanitized_<model>.jsonl`, one JSON line per
generation. A stopped run resumes where it left off.

## Reproduce the report

No GPU needed; everything is computed from the committed results.

```bash
python compare_models.py                 # Table 2 and the Figure 2 numbers
for m in qwen25coder qwen3 gemma3 llama32; do
  python analyze.py --variant sanitized --model $m    # Table 3 and p-values
done
python make_figures.py                   # Figures 1 and 2 -> results/figures/
python name_check.py --setups A C Ct     # wrong-function-name counts (Section 6.1)
```

Table 4 is each `-r1` row minus its base row in `compare_models.py`'s output.

## Files

| file | what it does |
|---|---|
| `config.py` | models, the frozen task ids, sampling settings, timeouts |
| `mbpp_data.py` | loads MBPP from `data/` |
| `setups.py` | the four architectures, their prompts and the repair step |
| `backends.py` | Hugging Face model wrapper, plus the mock backend |
| `sandbox.py`, `_harness.py` | extract the code and run it against the asserts |
| `run_experiment.py`, `run_all.sh` | run one configuration, or the full sweep |
| `report.py`, `analyze.py` | per-model summary, and paired bootstrap and McNemar tests |
| `compare_models.py` | all models side by side |
| `make_figures.py`, `name_check.py` | the report's figures and the Section 6.1 count |

| results | what it is |
|---|---|
| `results/raw_sanitized_<model>.jsonl` | the final 1,920 generations, 480 per model |
| `results/cross_model.csv`, `.png` | cross-model summary |
| `results/cost_benefit_<model>.png` | per-model cost against pass rate |
| `results/figures/` | Figures 1 and 2 of the report |
| `results/pilot/` | early single-model pilot runs, not used in the report |

Generated code runs in a subprocess with a timeout. That is enough for MBPP, but it
is not a real sandbox.
