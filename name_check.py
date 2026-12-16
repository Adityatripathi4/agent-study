"""Count failures where the generated code never defines the function the tests call.

    python name_check.py                    # final sweep, setups A and C
    python name_check.py --setups A C Ct
    python name_check.py --glob 'results/pilot/raw_*.jsonl' --variant full

This is the "wrong function name" check from the report's Section 6.1. A
failure counts as a name mismatch when the code defines at least one function
but not the one MBPP's first assert calls (for example the planner writing
binomial_coeff when the test calls binomial_Coeff). Failures with no function
at all are left out: those are extraction or syntax failures, not handoff errors.
"""
import argparse, collections, glob, json, re

CALL = re.compile(r"assert\s+(?:not\s+)?\(?\s*(?:set\()?\s*(?:math\.isclose\()?\s*([A-Za-z_]\w*)\s*\(")
DEF = re.compile(r"^\s*def\s+(\w+)", re.M)


def expected_names(variant):
    if variant == "sanitized":
        tasks = json.load(open("data/mbpp_sanitized.json"))
    else:
        tasks = [json.loads(l) for l in open("data/mbpp.jsonl")]
    return {t["task_id"]: CALL.search(t["test_list"][0]).group(1) for t in tasks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="results/raw_sanitized_*.jsonl")
    ap.add_argument("--variant", default="sanitized", choices=["sanitized", "full"])
    ap.add_argument("--setups", nargs="+", default=["A", "C"])
    ap.add_argument("--examples", type=int, default=3)
    a = ap.parse_args()
    want = expected_names(a.variant)

    fails, wrong = collections.Counter(), collections.Counter()
    examples = collections.defaultdict(list)
    for path in sorted(glob.glob(a.glob)):
        for line in open(path):
            d = json.loads(line)
            if d["passed"] or d["setup"] not in a.setups:
                continue
            model = d.get("model_slug") or d.get("model", "?")
            fails[(model, d["setup"])] += 1
            defs = DEF.findall(d.get("code") or "")
            name = want[d["task_id"]]
            if defs and name not in defs:
                wrong[(model, d["setup"])] += 1
                examples[d["setup"]].append((model, d["task_id"], name, defs[0]))

    models = sorted({m for m, _ in fails})
    print("wrong-name failures / all failures, per setup\n")
    print(f"{'model':14s}" + "".join(f"{s:>16s}" for s in a.setups))
    for m in models:
        print(f"{m:14s}" + "".join(f"{wrong[(m, s)]:>6d} of {fails[(m, s)]:<4d}  " for s in a.setups))
    print(f"{'total':14s}" + "".join(
        f"{sum(wrong[(m, s)] for m in models):>6d} of {sum(fails[(m, s)] for m in models):<4d}  "
        for s in a.setups))
    print("\nexamples")
    for s in a.setups:
        for model, tid, name, got in examples[s][:a.examples]:
            print(f"  {s:3s} {model:12s} task {tid:<4d} tests call {name!r}, code defines {got!r}")


if __name__ == "__main__":
    main()
