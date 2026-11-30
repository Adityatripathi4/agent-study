"""Turn results/raw.jsonl into the numbers for the report. Stdlib only.

    python report.py
    python report.py --out results/summary.csv
"""
import argparse, collections, json, os, statistics


def load(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarise(rows):
    by_setup = collections.defaultdict(list)
    for r in rows:
        by_setup[r["setup"]].append(r)

    out = []
    for setup in sorted(by_setup):
        rs = by_setup[setup]
        runs = collections.defaultdict(list)
        for r in rs:
            runs[r["run"]].append(r)
        per_run = [100.0 * sum(x["passed"] for x in v) / len(v)
                   for _, v in sorted(runs.items())]

        n_solved = sum(r["passed"] for r in rs)
        tok = sum(r["total_tokens"] for r in rs)
        out.append({
            "setup": setup,
            "samples": len(rs),
            "tasks": len({r["task_id"] for r in rs}),
            "runs": len(runs),
            "pass_rate": round(statistics.mean(per_run), 1),
            "pass_sd": round(statistics.stdev(per_run), 1) if len(per_run) > 1 else 0.0,
            "per_run": [round(p, 1) for p in per_run],
            "mean_tokens": round(tok / len(rs), 1),
            "mean_seconds": round(statistics.mean(r["wall_seconds"] for r in rs), 2),
            "mean_calls": round(statistics.mean(r["n_calls"] for r in rs), 2),
            "tokens_per_solved": round(tok / n_solved, 1) if n_solved else None,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--model", default=None,
                    help="short name (qwen25coder, qwen3, llama32, gemma3) "
                         "or HF repo id")
    ap.add_argument("--path", default=None)
    ap.add_argument("--out", default=None, help="also write a CSV here")
    args = ap.parse_args()

    import config
    if args.path is None:
        repo = config.MODELS.get(args.model, args.model)
        args.path = config.results_path(args.variant, repo)
        if not os.path.exists(args.path) and os.path.exists("results/raw.jsonl"):
            args.path = "results/raw.jsonl"      # pre-variant results file
    if not os.path.exists(args.path):
        raise SystemExit(f"no results at {args.path} -- run run_experiment.py first")
    rows = load(args.path)

    variants = {r.get("variant", "unknown") for r in rows}
    if len(variants) > 1:
        raise SystemExit(f"{args.path} mixes MBPP variants {sorted(variants)} -- "
                         "task sets differ, so these cannot be compared. "
                         "Rerun with --fresh.")
    print(f"MBPP variant: {sorted(variants)[0]}   ({args.path})\n")
    table = summarise(rows)

    hdr = (f"{'setup':<6}{'pass %':>8}{'sd':>6}{'per-run':>22}"
           f"{'tok/task':>10}{'tok/solved':>12}{'s/task':>9}{'calls':>7}{'n':>5}")
    print(hdr)
    print("-" * len(hdr))
    for r in table:
        print(f"{r['setup']:<6}{r['pass_rate']:>8.1f}{r['pass_sd']:>6.1f}"
              f"{str(r['per_run']):>22}{r['mean_tokens']:>10.0f}"
              f"{str(r['tokens_per_solved']):>12}{r['mean_seconds']:>9.2f}"
              f"{r['mean_calls']:>7.2f}{r['samples']:>5}")

    # truncation: a generation that ran out of budget mid-answer
    trunc = collections.Counter(r["setup"] for r in rows if r.get("truncated"))
    if trunc:
        print("\ntruncated generations (hit max_new_tokens)")
        for setup in sorted(trunc):
            n = sum(1 for r in rows if r["setup"] == setup)
            print(f"  {setup}  {trunc[setup]}/{n}  "
                  f"-- raise MAX_NEW_TOKENS and rerun this setup")

    # where the failures come from
    print("\nfailure modes")
    def mode(r):
        return "tests_failed" if r["status"] == "ok" else r["status"]
    modes = collections.Counter((r["setup"], mode(r))
                                for r in rows if not r["passed"])
    for (setup, status), n in sorted(modes.items()):
        print(f"  {setup}  {status:<18} {n}")

    # tasks where the setups disagree -- the qualitative part of week 4
    by_task = collections.defaultdict(dict)
    for r in rows:
        by_task[r["task_id"]].setdefault(r["setup"], []).append(r["passed"])
    disagree = []
    for tid, per_setup in sorted(by_task.items()):
        rates = {s: sum(v) / len(v) for s, v in per_setup.items()}
        if len(rates) > 1 and len(set(rates.values())) > 1:
            disagree.append((tid, rates))
    if disagree:
        print("\ntasks where setups disagree (look at these by hand)")
        for tid, rates in disagree:
            print(f"  task {tid}: " + "  ".join(
                f"{s}={v:.2f}" for s, v in sorted(rates.items())))

    if args.out:
        import csv
        keys = [k for k in table[0] if k != "per_run"]
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(table)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
