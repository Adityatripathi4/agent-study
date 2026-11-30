"""Week 4 analysis: is the difference between setups real, and what did it cost?

    python analyze.py                       # full variant
    python analyze.py --variant sanitized
    python analyze.py --plot results/cost_benefit.png

Comparing two percentages tells you nothing on 20 tasks. Everything here is
*paired*: each task is solved by every setup, so the setups are compared task
by task and the task-to-task spread cancels out.

Two tests, because they answer different questions:

  paired bootstrap   -- resamples the 20 tasks 10,000 times to put a
                        confidence interval on the mean difference in
                        per-task pass rate. If the interval contains 0,
                        the data does not support a difference.
  exact McNemar      -- counts tasks one setup solves and the other does not
                        (majority of its runs). Only the disagreements carry
                        information, so this is the direct test of "does
                        setup X solve tasks setup Y cannot".

Stdlib only. The plot needs matplotlib and is skipped if it is missing.
"""
import argparse, collections, json, math, os, random, statistics

BOOTSTRAP_N = 10_000
SEED = 0


# ----------------------------------------------------------------- loading
def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def per_task_rates(rows):
    """{setup: {task_id: pass rate across runs}}"""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        acc[r["setup"]][int(r["task_id"])].append(bool(r["passed"]))
    return {s: {t: sum(v) / len(v) for t, v in d.items()} for s, d in acc.items()}


# -------------------------------------------------------------- statistics
def paired_bootstrap(rates_x, rates_y, tasks, n=BOOTSTRAP_N, seed=SEED):
    """95% CI for mean(x - y) over tasks, resampling whole tasks."""
    diffs = [rates_x[t] - rates_y[t] for t in tasks]
    observed = statistics.mean(diffs)
    rng = random.Random(seed)
    k = len(diffs)
    means = []
    for _ in range(n):
        means.append(sum(diffs[rng.randrange(k)] for _ in range(k)) / k)
    means.sort()
    lo = means[int(0.025 * n)]
    hi = means[int(0.975 * n) - 1]
    return observed, lo, hi


def mcnemar_exact(rates_x, rates_y, tasks, threshold=0.5):
    """Tasks solved by one setup and not the other (majority of runs).

    Returns (b, c, p) where b = x solves and y does not, c = the reverse.
    Two-sided exact binomial test on the discordant pairs.
    """
    b = sum(1 for t in tasks
            if rates_x[t] > threshold >= rates_y[t])
    c = sum(1 for t in tasks
            if rates_y[t] > threshold >= rates_x[t])
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) * (0.5 ** n)
    return b, c, min(1.0, 2 * tail)


# ------------------------------------------------------------------ output
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--model", default=None,
                    help="short name or HF repo id")
    ap.add_argument("--path", default=None)
    ap.add_argument("--plot", default=None, metavar="PNG",
                    help="also write the cost-vs-benefit chart here")
    args = ap.parse_args()

    import config
    repo = config.MODELS.get(args.model, args.model)
    path = args.path or config.results_path(args.variant, repo)
    if not os.path.exists(path) and os.path.exists("results/raw.jsonl"):
        path = "results/raw.jsonl"
    if not os.path.exists(path):
        raise SystemExit(f"no results at {path}")

    rows = load(path)
    variants = {r.get("variant", "unknown") for r in rows}
    if len(variants) > 1:
        raise SystemExit(f"{path} mixes variants {sorted(variants)} -- cannot compare")

    rates = per_task_rates(rows)
    setups = sorted(rates)
    tasks = sorted(set.intersection(*(set(rates[s]) for s in setups)))
    n_runs = len({r["run"] for r in rows})

    print(f"MBPP {sorted(variants)[0]} | {len(tasks)} tasks | {n_runs} runs "
          f"| {len(rows)} samples | {path}\n")

    # ---- headline per setup
    print(f"{'setup':<7}{'pass %':>8}{'tokens/task':>13}{'s/task':>9}"
          f"{'tokens/solved':>15}")
    print("-" * 52)
    stats = {}
    for s in setups:
        rs = [r for r in rows if r["setup"] == s]
        solved = sum(r["passed"] for r in rs)
        tok = sum(r["total_tokens"] for r in rs)
        stats[s] = {
            "pass": 100 * statistics.mean(rates[s][t] for t in tasks),
            "tokens": tok / len(rs),
            "seconds": statistics.mean(r["wall_seconds"] for r in rs),
            "per_solved": tok / solved if solved else float("nan"),
        }
        v = stats[s]
        print(f"{s:<7}{v['pass']:>8.1f}{v['tokens']:>13.0f}"
              f"{v['seconds']:>9.2f}{v['per_solved']:>15.0f}")

    # ---- pairwise, paired
    print("\npaired comparisons (positive = first setup better)")
    print(f"{'pair':<9}{'diff pp':>9}{'95% CI':>20}{'solves':>9}"
          f"{'loses':>7}{'p':>9}   verdict")
    print("-" * 78)
    for i, x in enumerate(setups):
        for y in setups[i + 1:]:
            obs, lo, hi = paired_bootstrap(rates[x], rates[y], tasks)
            b, c, p = mcnemar_exact(rates[x], rates[y], tasks)
            sig = lo > 0 or hi < 0
            verdict = ("difference supported" if sig and p < 0.05 else
                       "CI excludes 0 but McNemar n.s." if sig else
                       "not supported -- CI includes 0")
            print(f"{x+' vs '+y:<9}{100*obs:>+9.1f}"
                  f"{f'[{100*lo:+.1f}, {100*hi:+.1f}]':>20}"
                  f"{b:>9}{c:>7}{p:>9.3f}   {verdict}")

    # ---- what the extra compute bought
    print("\ncost of the difference")
    base = setups[0]
    for s in setups[1:]:
        d_pass = stats[s]["pass"] - stats[base]["pass"]
        d_tok = stats[s]["tokens"] - stats[base]["tokens"]
        if abs(d_pass) < 1e-9:
            print(f"  {s} vs {base}: +{d_tok:.0f} tokens/task for no gain")
            continue
        # total extra tokens / extra tasks solved, over the same task set:
        #   (d_tok * N) / ((d_pass/100) * N)  =  d_tok * 100 / d_pass
        per_extra_task = d_tok * 100 / d_pass
        print(f"  {s} vs {base}: {d_pass:+.1f} pp for {d_tok:+.0f} tokens/task"
              f"  ->  ~{abs(per_extra_task):,.0f} extra tokens per extra task solved")

    # ---- tasks that separate the setups
    print("\ntasks where setups disagree (the qualitative section)")
    any_dis = False
    for t in tasks:
        vals = {s: rates[s][t] for s in setups}
        if len(set(vals.values())) > 1:
            any_dis = True
            print("  task %-4d %s" % (t, "  ".join(
                f"{s}={vals[s]:.2f}" for s in setups)))
    if not any_dis:
        print("  (none)")

    # ---- truncation sanity check
    trunc = collections.Counter(r["setup"] for r in rows if r.get("truncated"))
    if trunc:
        print("\nWARNING: truncated generations -- these score as failures")
        for s in sorted(trunc):
            total = sum(1 for r in rows if r["setup"] == s)
            print(f"  {s}: {trunc[s]}/{total}. Raise MAX_NEW_TOKENS and rerun.")

    if args.plot:
        write_plot(stats, rates, tasks, rows, setups, args.plot)


def write_plot(stats, rates, tasks, rows, setups, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[plot] matplotlib not installed -- pip install matplotlib")
        return

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for s in setups:
        runs = collections.defaultdict(list)
        for r in rows:
            if r["setup"] == s:
                runs[r["run"]].append(r["passed"])
        per_run = [100 * sum(v) / len(v) for v in runs.values()]
        err = statistics.stdev(per_run) if len(per_run) > 1 else 0.0
        ax.errorbar(stats[s]["tokens"], stats[s]["pass"], yerr=err,
                    fmt="o", markersize=9, capsize=4)
        ax.annotate(f"  {s}", (stats[s]["tokens"], stats[s]["pass"]),
                    va="center", fontsize=11)

    ax.set_xlabel("mean tokens per task  (cost)")
    ax.set_ylabel("pass rate %  (benefit)")
    ax.set_title("Cost vs benefit per setup\n"
                 "error bars = spread across runs", fontsize=11)
    ax.grid(alpha=.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"\n[plot] wrote {out}")


if __name__ == "__main__":
    main()
