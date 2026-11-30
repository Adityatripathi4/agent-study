#!/bin/bash
# Full experiment on Elwetritsch. Submit from the project root:
#
#     sbatch slurm/run_experiment.sbatch
#     sbatch --partition=gpuidle slurm/run_experiment.sbatch     # override
#
# Resumable by design: no --fresh, so a preempted or requeued job picks up
# from the last completed sample instead of starting over.

#SBATCH --job-name=agent-study
#SBATCH --partition=informatik-mind     # your group partition (V100).
                                        # gpuidle = 90 nodes, shortest queue,
                                        # but preemptible. gpu = 34 nodes.
#SBATCH --gres=gpu:1                    # any GPU. For a specific card:
                                        #   --gres=gpu:V100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue                       # matters on preemptible partitions
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.out

set -euo pipefail
mkdir -p slurm/logs

echo "host     : $(hostname)"
echo "partition: ${SLURM_JOB_PARTITION:-?}"
echo "job      : ${SLURM_JOB_ID:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# --- modules -----------------------------------------------------------
# Names vary; run `module avail` on a login node and adjust if these fail.
module load nvidia/latest 2>/dev/null || echo "note: nvidia module not loaded"

# --- environment -------------------------------------------------------
# Built once on a LOGIN node (see slurm/SETUP.md). Nothing is installed here.
source .venv/bin/activate

# Compute nodes may have no internet. The dataset ships in data/, and the
# model must already be in the HF cache -- fail loudly rather than hang.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

VARIANT="${VARIANT:-full}"

echo "--- starting: variant=$VARIANT ---"
srun python run_experiment.py \
    --setups A B C \
    --runs 3 \
    --variant "$VARIANT" \
    --dtype float16

python report.py --variant "$VARIANT"
python analyze.py --variant "$VARIANT" --plot "results/cost_benefit_$VARIANT.png"
echo "--- done ---"
