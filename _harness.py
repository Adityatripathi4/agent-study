"""Runs inside a throwaway subprocess. Reads payload.json next to itself.

Prints exactly one line starting with ###RESULT### containing JSON.
Never imported by the main program.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "payload.json"), encoding="utf-8") as fh:
    payload = json.load(fh)

result = {"status": "ok", "n_total": 0, "n_passed": 0, "failures": []}


def emit_and_exit():
    sys.stdout.write("###RESULT###" + json.dumps(result) + "\n")
    sys.stdout.flush()
    sys.exit(0)


ns = {"__name__": "__candidate__"}

# 1. the model's code
try:
    exec(compile(payload["code"], "<candidate>", "exec"), ns)
except BaseException as exc:                       # noqa: BLE001
    result["status"] = "candidate_error"
    result["failures"].append(f"{type(exc).__name__}: {exc}")
    emit_and_exit()

# 2. MBPP's optional setup code (defines helpers some tasks need)
setup = payload.get("test_setup_code") or ""
if setup.strip():
    try:
        exec(compile(setup, "<setup>", "exec"), ns)
    except BaseException as exc:                   # noqa: BLE001
        result["status"] = "setup_error"
        result["failures"].append(f"{type(exc).__name__}: {exc}")
        emit_and_exit()

# 3. each assert separately, so we learn 2/3 vs 0/3
for test in payload["test_list"]:
    result["n_total"] += 1
    try:
        exec(compile(test, "<test>", "exec"), ns)
        result["n_passed"] += 1
    except BaseException as exc:                   # noqa: BLE001
        result["failures"].append(f"{test}  ->  {type(exc).__name__}: {exc}")

emit_and_exit()
