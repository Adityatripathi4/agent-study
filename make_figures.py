"""Draw the two figures used in the report from the committed results.

    python make_figures.py                  # writes results/figures/fig1_penalty.pdf, fig2_cost.pdf
    python make_figures.py --out somewhere/

Reads results/raw_sanitized_<model>.jsonl for the four models of the final
sweep. Nothing is hard-coded: every bar is computed from the raw samples.
"""
import argparse, collections, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = [("qwen25coder", "Qwen2.5-Coder 1.5B"), ("qwen3", "Qwen3 0.6B"),
          ("gemma3", "Gemma 3 1B"), ("llama32", "Llama 3.2 1B")]
BLUE, GREY, LIGHT = "#1f6feb", "#b4b1a8", "#9ec3f5"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(slug, results_dir):
    """pass rate (%) and tokens per solved problem for every condition."""
    passed, total, tokens = collections.Counter(), collections.Counter(), collections.Counter()
    with open(os.path.join(results_dir, f"raw_sanitized_{slug}.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            s = d["setup"]
            total[s] += 1
            passed[s] += bool(d["passed"])
            tokens[s] += d["total_tokens"]
    rate = {s: 100 * passed[s] / total[s] for s in total}
    per_solved = {s: tokens[s] / passed[s] if passed[s] else float("nan") for s in total}
    return rate, per_solved


def fig1(rates, out):
    labels = [name for _, name in MODELS]
    delta = {k: [round(r[k] - r["A"], 1) for r in rates] for k in ("B", "C", "Ct")}
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    x = np.arange(len(labels)); w = 0.26
    for i, (key, colour) in enumerate(zip(["B", "C", "Ct"], [GREY, BLUE, LIGHT])):
        pos = x + (i - 1) * w
        ax.bar(pos, delta[key], w, label=key, color=colour, zorder=3)
        for p, v in zip(pos, delta[key]):
            ax.annotate(f"{v:+.1f}" if v else "0.0", (p, v),
                        textcoords="offset points", xytext=(0, 3 if v >= 0 else -11),
                        ha="center", fontsize=6.5, color="#333333")
    ax.axhline(0, color="#333333", lw=0.9, zorder=4)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("change against single agent (pp)", fontsize=7.5)
    ax.set_ylim(-36, 17); ax.set_yticks([-30, -20, -10, 0, 10])
    ax.tick_params(axis="y", labelsize=7)
    ax.spines["bottom"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.04), fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_penalty.pdf")); plt.close(fig)
    return delta


def fig2(costs, out):
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    gap, row = 2, 0
    labels, values, colours, ypos, heads = [], [], [], [], []
    for (_, name), cost in zip(MODELS, costs):
        heads.append((name, row - 1.15))
        for setup in ["Ct", "C", "B", "A"]:
            labels.append(setup); values.append(round(cost[setup])); ypos.append(row)
            colours.append(BLUE if setup == "A" else GREY)
            row += 1
        row += gap
    y = np.array(ypos, dtype=float)
    ax.barh(y, values, color=colours, height=0.74, zorder=3)
    for yi, v in zip(y, values):
        ax.annotate(f"{v:,}", (v, yi), textcoords="offset points", xytext=(4, 0),
                    va="center", fontsize=6.5, color="#333333")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(row - gap - 0.4, -2.0)
    ax.set_xlabel("tokens per problem actually solved", fontsize=7.5)
    ax.set_xlim(0, max(values) * 1.16); ax.tick_params(axis="x", labelsize=7)
    ax.spines["left"].set_visible(False)
    for name, yh in heads:
        ax.annotate(name, (-0.038, yh), xycoords=("axes fraction", "data"),
                    fontsize=7.5, fontweight="bold", color="#222222", va="center")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_cost.pdf")); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=os.path.join("results", "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    loaded = [load(slug, a.results) for slug, _ in MODELS]
    delta = fig1([r for r, _ in loaded], a.out)
    fig2([c for _, c in loaded], a.out)
    for k, v in delta.items():
        print(f"  {k:3s} vs A (pp): " + "  ".join(f"{x:+5.1f}" for x in v))
    print(f"figures written to {a.out}/")


if __name__ == "__main__":
    main()
