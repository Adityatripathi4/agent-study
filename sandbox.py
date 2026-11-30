"""Execute generated code against MBPP's own asserts. No manual grading."""
import json, os, re, shutil, subprocess, sys, tempfile
import config

_HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_harness.py")
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)


def _compiles(src: str) -> bool:
    try:
        compile(src, "<candidate>", "exec")
        return True
    except SyntaxError:
        return False


def extract_code(raw: str) -> str:
    """Pull python out of a chat reply.

    Models fence their code, but not only their code: setup B writes a plan
    first and sometimes fences part of it, which used to get glued onto the
    real implementation and break the parse. So build several candidate
    readings and return the first that actually compiles:

      1. every fenced block concatenated  (imports in one, function in next)
      2. the last fenced block            (plan fenced, code last)
      3. the longest fenced block         (the implementation, usually)
      4. the whole reply                  (model emitted bare code)

    If none compile, fall back to candidate 1 (or the raw reply) so the run
    still records an honest candidate_error rather than silently passing.
    """
    if not raw:
        return ""
    # Reasoning models (Qwen3) wrap their scratchpad in <think>...</think>.
    # Anything before the final close tag is deliberation, not the answer.
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[1]
    blocks = [m.group(1).strip() for m in _FENCE.finditer(raw)]
    blocks = [b for b in blocks if b]

    candidates = []
    if blocks:
        candidates.append("\n\n".join(blocks))
        if len(blocks) > 1:
            candidates.append(blocks[-1])
            candidates.append(max(blocks, key=len))
    candidates.append(raw.strip())

    for cand in candidates:
        if cand and _compiles(cand):
            return cand
    return candidates[0] if candidates else ""


def run_tests(code: str, task: dict, timeout_s: int = None) -> dict:
    """-> {passed, status, n_passed, n_total, failures}

    status: ok | candidate_error | setup_error | timeout | empty_code | harness_error
    """
    timeout_s = timeout_s or config.TEST_TIMEOUT_S
    base = {"passed": False, "status": "ok", "n_passed": 0,
            "n_total": len(task.get("test_list", [])), "failures": []}

    if not code.strip():
        return {**base, "status": "empty_code"}

    workdir = tempfile.mkdtemp(prefix="mbpp_")
    try:
        shutil.copy(_HARNESS, os.path.join(workdir, "_harness.py"))
        payload = {"code": code,
                   "test_setup_code": task.get("test_setup_code", ""),
                   "test_list": task["test_list"]}
        with open(os.path.join(workdir, "payload.json"), "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

        try:
            proc = subprocess.run(
                [sys.executable, "_harness.py"],
                cwd=workdir, capture_output=True, text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {**base, "status": "timeout",
                    "failures": [f"no result within {timeout_s}s"]}

        for line in proc.stdout.splitlines():
            if line.startswith("###RESULT###"):
                res = json.loads(line[len("###RESULT###"):])
                res["passed"] = (res["status"] == "ok"
                                 and res["n_total"] > 0
                                 and res["n_passed"] == res["n_total"])
                return res

        return {**base, "status": "harness_error",
                "failures": [(proc.stderr or "no output")[-500:]]}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
