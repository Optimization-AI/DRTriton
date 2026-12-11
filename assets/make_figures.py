"""Draw the README figures (light and dark SVG) from the numbers below.

    python assets/make_figures.py

Sources: KernelBench numbers are from Table 2 of the paper (arXiv:2603.21465), except DRTriton,
whose Level 2 value was re-checked on an A100 (evaluation/README.md). Synthetic-benchmark numbers are
from Table 1 of the paper.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230", context="#c9c9c9"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 s1="#338ced", s2="#e76624", context="#474747"),
}

# KernelBench Level 2: % of tasks faster than PyTorch eager
FASTER_L2 = [("Qwen-3-Coder-480B", 14), ("AutoTriton", 14), ("DeepSeek-R1", 15),
             ("Claude-Sonnet-4.5", 19), ("GPT-5.2", 23), ("DRTriton-7B + search", 92)]

# Test-time search on KernelBench, % of tasks faster than PyTorch eager: (without, with)
SEARCH = {"Claude-Sonnet-4.5": {"Level 2": (19, 68), "Level 3": (12, 64)},
          "AutoTriton": {"Level 2": (14, 32), "Level 3": (14, 48)}}

# Synthetic benchmark accuracy (%) by operators per program: (without search, with search)
SYNTH = {"1": (87, 87), "2": (75, 96), "5": (15, 99), "20": (0, 99)}


def bar(ax, x, y0, w, h, color, horizontal=False, radius=0.35):
    """A bar with a rounded data end and a square end on the baseline."""
    if h <= 0:
        return
    if horizontal:
        r = min(radius * w, h)
        ax.add_patch(FancyBboxPatch((y0, x), h, w, boxstyle=f"round,pad=0,rounding_size={r}", fc=color, ec="none", mutation_aspect=1))
        ax.add_patch(plt.Rectangle((y0, x), min(h, r * 2), w, fc=color, ec="none"))
    else:
        r = min(radius * w, h)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=color, ec="none", mutation_aspect=1))
        ax.add_patch(plt.Rectangle((x, y0), w, min(h, r * 2), fc=color, ec="none"))


def style(ax, t, grid_axis="y"):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=t["ink2"], length=0, labelsize=10)
    ax.grid(axis=grid_axis, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def new_fig(t, w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(t["surface"])
    plt.rcParams["font.family"] = "DejaVu Sans"
    return fig, ax


def legend(fig, t, x, y):
    for i, (label, c) in enumerate((("Without search", t["s2"]), ("With search", t["s1"]))):
        xx = x + i * 0.24
        fig.patches.append(FancyBboxPatch((xx, y - 0.012), 0.022, 0.035, boxstyle="round,pad=0,rounding_size=0.004",
                                          fc=c, ec="none", transform=fig.transFigure, figure=fig))
        fig.text(xx + 0.032, y + 0.005, label, color=t["ink2"], fontsize=10, va="center")


def fig_kernelbench(t, mode):
    fig, ax = new_fig(t, 6.4, 3.2)
    style(ax, t, "x")
    for i, (name, v) in enumerate(FASTER_L2):
        ours = name.startswith("DRTriton")
        bar(ax, i - 0.32, 0, 0.64, v, t["s1"] if ours else t["context"], horizontal=True, radius=0.25)
        ax.text(v + 1.5, i, f"{v}%", va="center", fontsize=10, color=t["ink"], fontweight="bold" if ours else "normal")
    ax.set_yticks(range(len(FASTER_L2)), [n for n, _ in FASTER_L2])
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith("DRTriton"):
            lab.set_color(t["ink"]); lab.set_fontweight("bold")
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(FASTER_L2) - 0.4)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.axvline(0, color=t["axis"], linewidth=1)
    fig.text(0.02, 0.95, "KernelBench Level 2: kernels faster than PyTorch eager",
             color=t["ink"], fontsize=11.5, fontweight="bold", va="top")
    fig.text(0.02, 0.875, "Baselines without search; numbers from the paper (Table 2)", color=t["ink2"], fontsize=9.5, va="top")
    fig.subplots_adjust(left=0.31, right=0.95, top=0.78, bottom=0.1)
    fig.savefig(OUT / f"kernelbench_l2_{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def grouped(ax, t, groups, ymax=100):
    w = 0.36
    for i, (_, (a, b)) in enumerate(groups):
        for x, v, c in ((i - w / 2 - 0.02, a, t["s2"]), (i + w / 2 + 0.02, b, t["s1"])):
            bar(ax, x - w / 2, 0, w, v, c)
            ax.text(x, v + 2, f"{v}", ha="center", va="bottom", fontsize=9.5, color=t["ink"])
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4); ax.set_ylim(0, ymax + 8)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.axhline(0, color=t["axis"], linewidth=1)


def fig_search(t, mode):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True)
    fig.patch.set_facecolor(t["surface"])
    for ax, (model, levels) in zip(axes, SEARCH.items()):
        style(ax, t)
        grouped(ax, t, list(levels.items()))
        ax.set_title(model, color=t["ink"], fontsize=10.5, pad=6)
    fig.text(0.02, 0.95, "Test-time search with other models on KernelBench", color=t["ink"], fontsize=11.5, fontweight="bold", va="top")
    fig.text(0.02, 0.875, "% of tasks where the kernel is faster than PyTorch eager; numbers from the paper (Table 2)",
             color=t["ink2"], fontsize=9.5, va="top")
    legend(fig, t, 0.02, 0.06)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.7, bottom=0.2, wspace=0.12)
    fig.savefig(OUT / f"search_kernelbench_{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


def fig_synth(t, mode):
    fig, ax = new_fig(t, 6.4, 3.2)
    style(ax, t)
    grouped(ax, t, list(SYNTH.items()))
    ax.set_xlabel("Operators per program", color=t["ink2"], fontsize=10, labelpad=6)
    fig.text(0.02, 0.95, "DRTriton-7B on the synthetic benchmark: correct kernels", color=t["ink"], fontsize=11.5, fontweight="bold", va="top")
    fig.text(0.02, 0.875, "% of programs converted correctly; numbers from the paper (Table 1)", color=t["ink2"], fontsize=9.5, va="top")
    legend(fig, t, 0.02, 0.78)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.68, bottom=0.18)
    fig.savefig(OUT / f"search_synthetic_{mode}.svg", facecolor=t["surface"])
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["svg.fonttype"] = "none"
    for mode, t in THEMES.items():
        fig_kernelbench(t, mode)
        fig_search(t, mode)
        fig_synth(t, mode)
