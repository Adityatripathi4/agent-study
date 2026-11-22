"""Single knobs file. Everything the experiment depends on lives here."""

# ---------------------------------------------------------------- model
# One model for all three setups (A, B, C). Changing this invalidates results.
MODEL_ID = "Qwen2.5-Coder-1.5B-Instruct"
MODEL_REPO = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Gemma 3 emits empty text in fp16 -> force fp32 for it (1B still fits a V100).
FORCE_FP32_SUBSTRINGS = ("gemma",)

# ---------------------------------------------------------- generation
# do_sample=True is deliberate: the 3 runs per task are supposed to differ,
# and sampling is where that variance comes from. Seed = SEED_BASE + run_index
# so each run is still reproducible.
TEMPERATURE = 0.6
TOP_P = 0.95
MAX_NEW_TOKENS = 1024      # per model call; B needs room for plan + code
SEED_BASE = 1000

# ------------------------------------------------------------- dataset
# "full"      -- the original 974 problems (what most papers report on)
# "sanitized" -- 427 problems hand-verified by the MBPP authors, many prompts
#                reworded. Different task_ids, so the two task sets are NOT
#                comparable; never mix results from both in one file.
MBPP_VARIANT = "full"

# task_ids 11-510 are the official *test* split in both variants.
# Each list is the first 20 test-split tasks available in that variant.
# Frozen -- do not reshuffle mid-project.
TASK_IDS_FULL = list(range(11, 31))
TASK_IDS_SANITIZED = [11, 12, 14, 16, 17, 18, 19, 20, 56, 57,
                      58, 59, 61, 62, 63, 64, 65, 66, 67, 68]

MBPP_SOURCES = {
    "full": {
        "cache": "data/mbpp.jsonl",
        "url": ("https://raw.githubusercontent.com/google-research/"
                "google-research/master/mbpp/mbpp.jsonl"),
        "format": "jsonl",
    },
    "sanitized": {
        "cache": "data/mbpp_sanitized.json",
        "url": ("https://raw.githubusercontent.com/google-research/"
                "google-research/master/mbpp/sanitized-mbpp.json"),
        "format": "json",
    },
}


def task_ids(variant: str = None):
    variant = variant or MBPP_VARIANT
    return (TASK_IDS_FULL if variant == "full" else TASK_IDS_SANITIZED)[:]

# ----------------------------------------------------------- execution
TEST_TIMEOUT_S = 10        # per task, for the whole generated-code + asserts run

# --------------------------------------------------------------- setup C
# Open question for the supervisor: should the coder see the original task
# text, or only the planner's plan? Flip this to False to test the other way.
CODER_SEES_TASK = True

# --------------------------------------------------------------- output
# One file per variant: results from full and sanitized must never be mixed.
def results_path(variant: str = None) -> str:
    return f"results/raw_{variant or MBPP_VARIANT}.jsonl"
