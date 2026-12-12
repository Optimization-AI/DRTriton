"""Draw the README figures (light and dark SVG) from the numbers below.

    python assets/make_figures.py

Sources: KernelBench numbers are from Table 2 of the paper (arXiv:2603.21465), except DRTriton,
whose Level 2 value was re-checked on an A100 (evaluation/README.md).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230", s3="#00b894", context="#c9c9c9"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 s1="#338ced", s2="#e76624", s3="#00a888", context="#474747"),
}

# KernelBench Level 2: % of tasks faster than PyTorch eager and than torch.compile
# (name, vs eager, vs torch.compile, uses test-time search)
FASTER_L2 = [("Qwen-3-Coder-480B", 14, 1, False), ("AutoTriton", 14, 12, False), ("DeepSeek-R1", 15, 8, False),
             ("Claude-Sonnet-4.5", 19, 12, False), ("GPT-5.2", 23, 11, False), ("AutoTriton + search", 32, 19, True),
             ("Claude-Sonnet-4.5 + search", 68, 42, True), ("DRTriton-7B + search", 92, 56, True)]

# Test-time search on KernelBench, % of tasks faster than PyTorch eager: (without, with)
SEARCH = {"Claude-Sonnet-4.5": {"Level 2": (19, 68), "Level 3": (12, 64)},
          "AutoTriton": {"Level 2": (14, 32), "Level 3": (14, 48)}}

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


def legend(fig, t, x, y, items=None):
    items = items or (("Without search", t["s2"]), ("With search", t["s1"]))
    for i, (label, c) in enumerate(items):
        xx = x + i * 0.24
        fig.patches.append(FancyBboxPatch((xx, y - 0.012), 0.022, 0.035, boxstyle="round,pad=0,rounding_size=0.004",
                                          fc=c, ec="none", transform=fig.transFigure, figure=fig))
        fig.text(xx + 0.032, y + 0.005, label, color=t["ink2"], fontsize=10, va="center")


def fig_kernelbench(t, mode):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    fig.patch.set_facecolor(t["surface"])
    for ax, col, title in ((axes[0], 1, "vs PyTorch eager"), (axes[1], 2, "vs torch.compile")):
        style(ax, t, "x")
        for i, row in enumerate(FASTER_L2):
            name, v, search = row[0], row[col], row[3]
            ours = name.startswith("DRTriton")
            bar(ax, i - 0.32, 0, 0.64, v, t["s3"] if ours else t["s1"] if search else t["s2"], horizontal=True, radius=0.25)
            ax.text(v + 2, i, f"{v}%", va="center", fontsize=9.5, color=t["ink"], fontweight="bold" if ours else "normal")
        ax.set_xlim(0, 115); ax.set_ylim(-0.6, len(FASTER_L2) - 0.4)
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.axvline(0, color=t["axis"], linewidth=1)
        ax.set_title(title, color=t["ink"], fontsize=10.5, pad=6, loc="left")
    axes[0].set_yticks(range(len(FASTER_L2)), [r[0] for r in FASTER_L2])
    for lab in axes[0].get_yticklabels():
        if lab.get_text().startswith("DRTriton"):
            lab.set_color(t["ink"]); lab.set_fontweight("bold")
    fig.text(0.02, 0.96, "KernelBench Level 2: tasks where the kernel is faster than PyTorch",
             color=t["ink"], fontsize=11.5, fontweight="bold", va="top")
    fig.text(0.02, 0.905, "Numbers from the paper (Table 2)", color=t["ink2"], fontsize=9.5, va="top")
    legend(fig, t, 0.02, 0.835, (("Without search", t["s2"]), ("With search", t["s1"]), ("DRTriton-7B + search", t["s3"])))
    fig.subplots_adjust(left=0.31, right=0.98, top=0.72, bottom=0.08, wspace=0.08)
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


if __name__ == "__main__":
    plt.rcParams["svg.fonttype"] = "none"
    for mode, t in THEMES.items():
        fig_kernelbench(t, mode)
        fig_search(t, mode)
