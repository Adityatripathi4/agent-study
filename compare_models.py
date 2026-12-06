"""Cross-model view: one table and one figure covering every model at once.

`report.py` and `analyze.py` each describe a single model. This puts the four
side by side, which is where the main result of the project actually lives:
the same architectures behave differently depending on the model underneath.

    python compare_models.py
    python compare_models.py --plot results/cross_model.png
    python compare_models.py --csv results/cross_model.csv

Reads every results/raw_sanitized_<model>.jsonl it can find.
"""
import argparse, collections, glob, json, os, re, statistics

# display order: baseline first, then more structure, retries beside each
ORDER = ["A", "A-r1", "B", "B-r1", "C", "C-r1", "Ct", "Ct-r1"]

LABELS = {
    "A": "single agent",
    "B": "plan, then code",
    "C": "planner + coder (plan only)",
    "Ct": "planner + coder (plan + task)",
}


def load(pattern="results/raw_sanitized_*.jsonl"):
    """{model_slug: [rows]} -- one file per model."""
    out = {}
    for path in sorted(glob.glob(pattern)):
        m = re.search(r"raw_sanitized_(.+)\.jsonl$", os.path.basename(path))
        if not m:
            continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        if rows:
            out[m.group(1)] = rows
    return out


def per_model_stats(rows):
    """{condition: {pass, tokens, seconds, per_solved, runs:[...] }}"""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["setup"]].append(r)

    stats = {}
    for cond, rs in by.items():
        runs = collections.defaultdict(list)
        for r in rs:
            runs[r["run"]].append(r["passed"])
        per_run = [100 * sum(v) / len(v) for _, v in sorted(runs.items())]
        solved = sum(r["passed"] for r in rs)
        tok = sum(r["total_tokens"] for r in rs)
        stats[cond] = {
            "pass": statistics.mean(per_run),
            "sd": statistics.stdev(per_run) if len(per_run) > 1 else 0.0,
            "tokens": tok / len(rs),
            "seconds": statistics.mean(r["wall_seconds"] for r in rs),
            "per_solved": tok / solved if solved else float("nan"),
            "n": len(rs),
        }
    return stats


def table(models, stats, key, fmt, title):
    names = list(models)
    width = max(14, max(len(n) for n in names) + 2)
    head = f"{'condition':<10}" + "".join(f"{n:>{width}}" for n in names)
    print(f"\n{title}")
    print(head)
    print("-" * len(head))
    for cond in ORDER:
        if not any(cond in stats[n] for n in names):
            continue
        line = f"{cond:<10}"
        for n in names:
            v = stats[n].get(cond)
            line += f"{(fmt(v[key]) if v else '-'):>{width}}"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="results/raw_sanitized_*.jsonl")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    data = load(args.glob)
    if not data:
        raise SystemExit(f"no result files matching {args.glob}")

    stats = {m: per_model_stats(rows) for m, rows in data.items()}
    # strongest baseline first -- makes the capability trend readable
    models = sorted(stats, key=lambda m: -stats[m].get("A", {}).get("pass", 0))

    total = sum(len(r) for r in data.values())
    print(f"MBPP sanitized | {len(models)} models | {total} samples")
    for m in models:
        print(f"  {m:<14} {sum(1 for _ in data[m]):>4} samples, "
              f"baseline A = {stats[m]['A']['pass']:.1f}%")

    table(models, stats, "pass", lambda v: f"{v:.1f}", "pass rate %")
    table(models, stats, "tokens", lambda v: f"{v:.0f}", "tokens per task")
    table(models, stats, "per_solved", lambda v: f"{v:.0f}",
          "tokens per task actually solved")

    # ---- the headline: what each architecture costs relative to A
    print("\nchange vs the single agent (percentage points)")
    names = models
    width = max(14, max(len(n) for n in names) + 2)
    head = f"{'condition':<10}" + "".join(f"{n:>{width}}" for n in names)
    print(head)
    print("-" * len(head))
    for cond in ORDER:
        if cond == "A":
            continue
        line = f"{cond:<10}"
        for n in names:
            v, base = stats[n].get(cond), stats[n].get("A")
            line += (f"{v['pass'] - base['pass']:>+{width}.1f}"
                     if v and base else f"{'-':>{width}}")
        print(line)

    # ---- does the team ever win?
    print("\nbest condition per model")
    for m in models:
        best = max(stats[m], key=lambda c: stats[m][c]["pass"])
        a = stats[m]["A"]["pass"]
        print(f"  {m:<14} {best:<7} {stats[m][best]['pass']:.1f}%"
              f"   (single agent {a:.1f}%)")

    # ---- the interaction, stated plainly
    print("\ncost of the two-agent team (C - A), by baseline ability")
    for m in models:
        if "C" not in stats[m]:
            continue
        a, c = stats[m]["A"]["pass"], stats[m]["C"]["pass"]
        tok = stats[m]["C"]["tokens"] / stats[m]["A"]["tokens"]
        print(f"  {m:<14} baseline {a:>5.1f}%   team {c:>5.1f}%   "
              f"{c - a:>+6.1f} pp   {tok:>4.1f}x tokens")

    if args.csv:
        import csv
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "condition", "pass_pct", "sd",
                        "tokens_per_task", "seconds_per_task",
                        "tokens_per_solved", "n"])
            for m in models:
                for cond in ORDER:
                    v = stats[m].get(cond)
                    if v:
                        w.writerow([m, cond, round(v["pass"], 1),
                                    round(v["sd"], 1), round(v["tokens"], 1),
                                    round(v["seconds"], 2),
                                    round(v["per_solved"], 1), v["n"]])
        print(f"\nwrote {args.csv}")

    if args.plot:
        write_plot(models, stats, args.plot)


def write_plot(models, stats, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[plot] matplotlib not installed -- pip install matplotlib")
        return

    conds = [c for c in ORDER if any(c in stats[m] for m in models)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # left: every condition, grouped by model
    n = len(models)
    width = 0.8 / n
    xs = range(len(conds))
    for i, m in enumerate(models):
        ys = [stats[m].get(c, {}).get("pass", 0) for c in conds]
        es = [stats[m].get(c, {}).get("sd", 0) for c in conds]
        ax1.bar([x + i * width - 0.4 + width / 2 for x in xs], ys,
                width, yerr=es, capsize=2, label=m)
    ax1.set_xticks(list(xs))
    ax1.set_xticklabels(conds, rotation=45, ha="right")
    ax1.set_ylabel("pass rate %")
    ax1.set_title("Every condition, every model\nerror bars = spread across runs",
                  fontsize=11)
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=.3)

    # right: the interaction -- baseline ability vs what the team costs
    for m in models:
        if "C" not in stats[m]:
            continue
        a, c = stats[m]["A"]["pass"], stats[m]["C"]["pass"]
        ax2.scatter(a, c - a, s=90)
        ax2.annotate(f"  {m}", (a, c - a), va="center", fontsize=9)
    ax2.axhline(0, color="black", lw=1)
    ax2.set_xlabel("single-agent pass rate %  (baseline ability)")
    ax2.set_ylabel("team minus single agent  (percentage points)")
    ax2.set_title("What splitting the work costs\nbelow the line = the team is worse",
                  fontsize=11)
    ax2.grid(alpha=.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"\n[plot] wrote {out}")


if __name__ == "__main__":
    main()
