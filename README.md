# Single Agent vs. Agent Team for Code Generation

Student project, ML Group RPTU (supervisor: Denys Senkin). Hand-in 16.12.2026.

Three ways to generate code, one model, 20 MBPP tasks, 3 runs each:

| | setup | what it is |
|---|---|---|
| **A** | single agent | task in, code out — the baseline |
| **B** | plan, then code | one agent told to plan first — **the control** |
| **C** | planner + coder | two agents; the coder sees **only the plan** |
| **Ct** | C, coder also sees the task | the leaky handoff — **the contrast** |

B is the point. If C beats A but not B, the gain came from planning, not from
having two agents.

C vs Ct is the second point. In C the coder works from the plan alone, so a
planner that paraphrases badly or invents a function name has no corrective.
Any gap between C and Ct is information lost in the handoff.

Each condition runs **one-shot and with one repair attempt** (`--retries 1`),
recorded as a separate condition (`C` vs `C-r1`). The repairing agent sees
its own code and the test failures; in C it still does *not* see the task —
though the failure text quotes the asserts, so the retry does leak the
function name. Stated in `setups.repair()` and worth a line in the report.

## The sweep

```bash
./run_all.sh                          # 4 models x 4 setups x 2 retry settings
MODELS="qwen25coder qwen3" ./run_all.sh
RUNS=1 ./run_all.sh                   # quick pass first
```

Models from the kickoff deck, each writing its own results file:

| short name | repo | notes |
|---|---|---|
| `qwen25coder` | Qwen/Qwen2.5-Coder-1.5B-Instruct | |
| `qwen3` | Qwen/Qwen3-0.6B | reasoning model; thinking is disabled at the template, and `<think>` blocks are stripped before code extraction |
| `llama32` | meta-llama/Llama-3.2-1B-Instruct | **gated** |
| `gemma3` | google/gemma-3-1b-it | **gated**; forced to fp32, it emits empty text in fp16 |

Gated models need `huggingface-cli login` and the licence accepted on the
model page, or the download 401s.

Results never mix: one file per (variant, model), and `report.py` refuses a
file containing more than one MBPP variant.

## Quick start

```bash
pip install torch transformers accelerate      # not needed for --mock

python run_experiment.py --mock --setups A --limit 5   # 2 s, no model, proves the pipeline
python run_experiment.py --setups A --limit 5          # week 1: real model, 5 tasks
python report.py
```

`--mock` swaps the model for canned answers. The rest of the pipeline is
identical, so you can check the plumbing before waiting on a GPU.

Week 3, the full experiment:

```bash
python run_experiment.py --setups A B C --runs 3       # 3 x 20 x 3 = 180 samples
python report.py --out results/summary.csv
```

Results append to `results/raw_<variant>.jsonl`, one JSON line per sample, flushed as
each finishes. Rerunning skips samples already in the file, so a killed job
resumes where it stopped. `--fresh` starts over (old file kept as `.bak`).

## Files

| file | what it does |
|---|---|
| `config.py` | every knob: model, the frozen task ids, temperature, timeouts |
| `mbpp_data.py` | downloads MBPP once to `data/mbpp.jsonl`, returns the frozen 20 |
| `sandbox.py` | pulls code out of the reply, runs it against MBPP's asserts |
| `_harness.py` | the throwaway subprocess that actually executes it |
| `backends.py` | transformers model wrapper, plus the mock backend |
| `setups.py` | the three conditions and their prompts |
| `run_experiment.py` | the driver: setups x tasks x runs -> JSONL |
| `report.py` | pass rate, variance, tokens, cost per solved task |
| `colab_week1.ipynb` | the same thing on a free Colab T4 |

## Full vs sanitized MBPP

Two versions of the benchmark, switched with `--variant`:

```bash
python run_experiment.py --setups A B C --runs 3                       # full (default)
python run_experiment.py --setups A B C --runs 3 --variant sanitized
python report.py --variant sanitized
```

| | full | sanitized |
|---|---|---|
| problems | 974 | 427, hand-verified by the MBPP authors |
| fields | `text`, `test_setup_code` | `prompt`, `test_imports` |
| our 20 task IDs | 11–30 | 11, 12, 14, 16–20, 56–59, 61–68 |

The loader normalises both to the same shape, so nothing downstream changes.

**The two task sets are different problems and cannot be compared.** Sanitized
drops more than half of MBPP, including IDs 13, 15 and 21–55, so its "first 20
of the test split" lands on different tasks. Results go to
`results/raw_<variant>.jsonl` and `report.py` refuses to summarise a file that
mixes them. Switching variants means re-running everything.

Note that sanitized rewords many prompts but not all of them — task 14
("volume of a triangular prism") is byte-identical in both, so switching does
not fix that one.

## What gets measured

Every sample records: `passed`, `status`, asserts passed / total, prompt and
completion tokens, number of model calls, wall seconds, model seconds, the
extracted code, the raw reply, and (setup C) the planner's plan. That covers
all four metrics from the kickoff deck — pass rate, cost, run time, variance
across the 3 runs — and keeps the raw text for the qualitative part in week 4.

`report.py` also lists the tasks where the setups disagree. Those are the
cases to read by hand for the report.

`status` tells you *how* a sample failed, which matters more than the pass
rate when debugging: `tests_failed` (code ran, asserts didn't hold),
`candidate_error` (didn't even parse — usually a truncated reply, raise
`MAX_NEW_TOKENS`), `timeout`, `empty_code` (nothing extractable — check the
prompt or, on Gemma, the fp16 bug), `setup_error`, `harness_error`.

## Analysis

```bash
python compare_models.py --plot results/cross_model.png --csv results/cross_model.csv
```

`compare_models.py` is the cross-model view and the one the report is built
on: pass rate, tokens and cost for every condition and every model in one
table, each architecture's change against the single-agent baseline, and a
two-panel figure -- all conditions grouped by model, and baseline ability
against what the two-agent split costs.

The per-model tools below describe one model each.


```bash
pip install matplotlib                    # only needed for the plot
python analyze.py --plot results/cost_benefit.png
python analyze.py --variant sanitized
```

`report.py` describes the runs; `analyze.py` decides whether the differences
between setups are real. Comparing two percentages on 20 tasks tells you
nothing, so both tests here are **paired** -- every setup solves the same
tasks, so they are compared task by task and the task-to-task spread cancels:

- **paired bootstrap** -- resamples the 20 tasks 10,000 times to put a 95%
  confidence interval on the mean difference in per-task pass rate. An
  interval containing 0 means the data does not support a difference.
- **exact McNemar** -- counts tasks one setup solves and the other does not
  (majority of its runs), and tests those disagreements directly. Only the
  disagreements carry information.

It also reports the marginal cost: *extra tokens per extra task solved*,
which is usually far higher than the average tokens-per-solved-task and is
the honest way to state what the extra compute bought.

## Decisions baked in, and why

- **Task set:** the first 20 tasks of MBPP's official test split (IDs 11–510),
  frozen in `config.py`. Don't reshuffle mid-project.
- **Model:** `Qwen2.5-Coder-1.5B-Instruct`. Small enough for a V100 or a free
  Colab T4, and a code model. The same model runs in all three setups.
- **Sampling, not greedy:** `temperature=0.6`. The 3 runs per task are
  supposed to differ — that variance is one of the four metrics — so decoding
  has to be stochastic. Seeded per run (`SEED_BASE + run`) so it still
  reproduces.
- **Tests shown in the prompt.** MBPP asserts call a specific function name.
  Without showing them, the model invents its own name and almost everything
  fails for the wrong reason. Standard MBPP practice.
- **No retry loop anywhere.** One shot per setup, so A/B/C stay comparable.
- **transformers, not vLLM.** Recent vLLM releases dropped V100 support.

## Open questions for the Monday meeting

1. Task set — first 20 of the test split, or sampled? (currently 11–30)
2. Temperature — is the variance across the 3 runs meant to come from
   sampling? (currently 0.6; greedy would make all 3 runs identical)
3. Setup C — should the coder see the original task, or only the planner's
   plan? (`config.CODER_SEES_TASK`, currently `True`)
4. Any retry/repair loop, or strictly one shot per setup? (currently one shot)

## Elwetritsch

`slurm/SETUP.md` has the full walkthrough: build the environment on a login
node (uv or conda only), pre-download the model, then

```bash
sbatch slurm/run_experiment.sbatch                     # full
VARIANT=sanitized sbatch slurm/run_experiment.sbatch   # sanitized
sbatch --partition=gpuidle slurm/run_experiment.sbatch # shortest queue
```

The job is resumable and `--requeue` is set, so preemption on an `idle`
partition costs you nothing -- resubmit and it continues.

## Elwetritsch notes

From the kickoff deck, worth getting right the first time:

- Nothing installs system-wide. Use conda or uv.
  `module load anaconda3/latest` — and **do not run `conda init`**, it edits
  `.bashrc` and can break login. Source the profile script inside each job.
- GPU jobs: partition `gpu`, `#SBATCH --gres=gpu:V100:1`,
  `module load nvidia/latest`.
- Compute nodes may have no internet. From a login node first:
  `python mbpp_data.py` (caches the dataset) and pre-download the model
  (`huggingface-cli download Qwen/Qwen2.5-Coder-1.5B-Instruct`) into the
  shared filesystem.
- Avoid hybrid architectures (Qwen3.5 / Granite 4.0-H / LFM2) — their kernels
  target newer GPUs. The suggested models are all plain decoder-only.
- Gemma 3 produces empty output in fp16. `config.FORCE_FP32_SUBSTRINGS`
  already forces fp32 for it.

## Caveat on the sandbox

Generated code runs in a subprocess with a timeout, in a temp directory. That
handles the realistic failure modes — crashes and infinite loops — but it is
not real isolation. Fine for MBPP, not something to reuse on untrusted code.
