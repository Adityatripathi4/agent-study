# Running on Elwetritsch

Do steps 1-4 on a **login node** (it has internet; compute nodes may not).

## 1. Get the code there

```bash
ssh <your-rptu-login>@elwetritsch.hpc.uni-kl.de     # check the official docs
                                                    # for the current hostname
git clone <your-repo> agent-study && cd agent-study
```

No repo yet? `scp -r agent-study <login>@<host>:~/` from your Mac.

## 2. Build the environment

Nothing can be installed system-wide — uv or conda only.

**uv** (simplest):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv .venv
source .venv/bin/activate
~/.local/bin/uv pip install torch transformers matplotlib
```

**conda** (if uv isn't available):
```bash
module load anaconda3/latest
# Do NOT run `conda init` -- it edits .bashrc and can break login.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -p ./.venv python=3.11
conda activate ./.venv
pip install torch transformers matplotlib
```

## 3. Pre-download everything

Compute nodes may be offline, and the sbatch sets `HF_HUB_OFFLINE=1`, so
anything missing fails fast instead of hanging for an hour.

```bash
python mbpp_data.py full          # dataset ships in data/, this just verifies
python mbpp_data.py sanitized
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
r='Qwen/Qwen2.5-Coder-1.5B-Instruct'
AutoTokenizer.from_pretrained(r); AutoModelForCausalLM.from_pretrained(r)
print('cached')"
```

## 4. Check what you can actually use

```bash
sinfo -o "%20P %12G %6D %10t"      # partitions, GPU types, nodes, state
squeue -p gpuidle | wc -l           # how busy
```

Partitions seen on Elwetritsch: `informatik-mind` (your group, V100),
`gpu` (34 nodes), `gpuidle` (90 nodes, preemptible — shortest queue),
`dgx` and `b200idle` (newest hardware, 1 node each).

A 1.5B model needs ~3GB in fp16. Any GPU here is more than enough, so
pick for queue length, not for the fastest card.

## 5. Submit

```bash
sbatch slurm/run_experiment.sbatch                        # full, group partition
VARIANT=sanitized sbatch slurm/run_experiment.sbatch      # sanitized
sbatch --partition=gpuidle slurm/run_experiment.sbatch    # shorter queue

squeue -u $USER
tail -f slurm/logs/agent-study-<jobid>.out
```

Preempted on an `idle` partition? Just resubmit — the run appends to JSONL
after every sample and skips completed work, so it continues where it stopped.

## Note on timings

`s/task` is hardware-dependent. Pass rates and token counts transfer between
machines; seconds do not. **Every number in the report's timing column must
come from the same machine.** Decide which one that is before you write up.
