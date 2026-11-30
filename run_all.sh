#!/bin/bash
# Full sweep on sanitized MBPP:
#   4 models x 4 setups (A, B, C, Ct) x {one-shot, one repair} x 20 tasks x 3 runs
#
#   ./run_all.sh                        # everything
#   MODELS="qwen25coder qwen3" ./run_all.sh
#   RUNS=1 ./run_all.sh                 # quick pass first
#
# No --fresh anywhere: safe to stop with Ctrl-C and rerun, it resumes from
# the last completed sample. Each model writes its own results file.

set -u
MODELS=${MODELS:-"qwen25coder qwen3 llama32 gemma3"}
SETUPS=${SETUPS:-"A B C Ct"}
RUNS=${RUNS:-3}
DTYPE=${DTYPE:-float32}

for m in $MODELS; do
  repo=$(python -c "import config; print(config.MODELS['$m'])" 2>/dev/null) || {
      echo "!! unknown model '$m' -- skipping"; continue; }
  for r in 0 1; do
    echo
    echo "=================================================================="
    echo "  $m  ($repo)   retries=$r"
    echo "=================================================================="
    python run_experiment.py \
        --setups $SETUPS \
        --runs "$RUNS" \
        --variant sanitized \
        --model "$repo" \
        --dtype "$DTYPE" \
        --retries "$r" \
      || echo "!! $m retries=$r did not finish -- continuing with the next"
  done
  python report.py --variant sanitized --model "$m" || true
done

echo
echo "all done. Per-model files:"
ls -la results/raw_sanitized_*.jsonl
