"""Figure 2 (headline advantage): draw from the tables written by prepare.py.

Panels a-b: per-image Sparse-RS / BBHT first-hit cost ratio against marked-state density.
Panels c-d: attack success rate within the query budget, same settings.
Output: panel_bbht_cross_setting_asr_classic.{pdf,svg,png} in this directory.
"""
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

OUT = Path(__file__).resolve().parent
STEM = "panel_bbht_cross_setting_asr_classic"

def read(name):
    path = OUT / "data" / name
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))

points = read("image_cost_ratios.csv")
curves = read("discovery_curves.csv")
assert len(points) == 300 and len(curves) == 1704

# Field mapping: rho -> overview x; Sparse_RS_over_BBHT -> overview y;
# budget -> lower x; success_probability / ci_low / ci_high -> lower y / CI.
# Probabilities remain in [0,1] internally and are displayed as percentages.
settings = [
    ("UCI-Gray1-1pixel", "UCI digits\nMLP\n" + r"$K=1$, $n=7$", "#269374", "o"),
    ("CIFAR10-RGB111-ResNet20-1pixel", "CIFAR-10\nResNet-20\n" + r"$K=1$, $n=13$", "#287CAB", "s"),
    ("ImageNet-RGB111-ResNet50-1pixel", "ImageNet\nResNet-50\n" + r"$K=1$, $n=19$", "#8655A2", "^"),
    ("UCI-Gray1-2pixel", "UCI digits\nMLP\n" + r"$K=2$, $n=14$", "#BA7F24", "D"),
    ("UCI-Gray1-3pixel", "UCI digits\nMLP\n" + r"$K=3$, $n=21$", "#C55A43", "v"),
    ("CIFAR10-RGB111-2pixCorr-ResNet20-2pixel", "CIFAR-10\nResNet-20\n" + r"$K=2$ (corr.), $n=23$", "#287CAB", "s"),
]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 8,
    "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "axes.linewidth": .8, "axes.spines.top": True, "axes.spines.right": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "legend.frameon": False, "savefig.dpi": 600,
    "xtick.direction": "out", "ytick.direction": "out",
})
fig = plt.figure(figsize=(180 / 25.4, 155 / 25.4), facecolor="white")
grid = fig.add_gridspec(2, 2, left=.108, right=.982, bottom=.13, top=.865,
                       wspace=.25, hspace=.49)
axs = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
plotted_points = []
plotted_curves = []

for col, title in enumerate(["Single-pixel attacks", "Multi-pixel attacks"]):
    top, bottom = axs[col], axs[col + 2]
    group = settings[col * 3:(col + 1) * 3]
    top.set(xscale="log", yscale="log", xlim=(1e-7, 1), ylim=(.3, 3000),
            xlabel=r"Marked-state density, $\rho=M/N$")
    top.set_xticks([10. ** e for e in range(-7, 1)])
    top.set_yticks([1, 10, 100, 1000])
    top.xaxis.set_minor_locator(LogLocator(base=10, subs=list(range(2, 10)), numticks=100))
    top.yaxis.set_minor_locator(LogLocator(base=10, subs=list(range(2, 10)), numticks=100))
    top.xaxis.set_minor_formatter(NullFormatter())
    top.yaxis.set_minor_formatter(NullFormatter())
    top.axhline(1, color="#555555", ls=(0, (4, 3)), lw=.95, zorder=2)
    top.text(.5, 1.28, title, transform=top.transAxes,
             ha="center", va="bottom", fontsize=10)

    bottom.set(xscale="log", xlim=(1, 100000), ylim=(-.025, 1.035),
               xlabel=r"Oracle-query budget, $B$")
    bottom.set_xticks([1, 10, 100, 1000, 10000, 100000])
    bottom.set_yticks([0, .25, .5, .75, 1])
    bottom.set_yticklabels(["0", "25", "50", "75", "100"])
    bottom.xaxis.set_minor_locator(LogLocator(base=10, subs=list(range(2, 10)), numticks=100))
    bottom.xaxis.set_minor_formatter(NullFormatter())
    bottom.yaxis.set_minor_locator(AutoMinorLocator(5))
    bottom.set_title("Attack success within the query budget", pad=10, fontsize=9)
    for budget in [100, 1000]:
        bottom.axvline(budget, color="#999999", ls=(0, (2, 3)), lw=.65, zorder=1)

    handles = []
    for ds, label, color, marker in group:
        selected = [p for p in points if p["setting"] == ds]
        x = [float(p["rho"]) for p in selected]
        y = [float(p["Sparse_RS_over_BBHT"]) for p in selected]
        assert len(selected) == 50
        assert all(math.isfinite(v) and v > 0 for v in x + y)
        assert all(.3 < v < 3000 for v in y)
        top.scatter(x, y, c=color, marker=marker, s=23,
                    edgecolor="white", linewidth=.4, alpha=.88, zorder=4)
        plotted_points.extend((ds, p["image_index"], xi, yi)
                              for p, xi, yi in zip(selected, x, y))
        handles.append(Line2D([0], [0], color=color, marker=marker, ls="none",
                              ms=4.5, label=label))
        for method in ["Sparse-RS", "BBHT-only"]:
            rows = sorted((r for r in curves if r["setting"] == ds and r["method"] == method),
                          key=lambda r: int(r["budget"]))
            budgets = [int(r["budget"]) for r in rows]
            means = [float(r["success_probability"]) for r in rows]
            low = [float(r["ci_low"]) for r in rows]
            high = [float(r["ci_high"]) for r in rows]
            assert all(-1e-12 <= lo <= m + 1e-12 and m <= hi + 1e-12 and hi <= 1 + 1e-12
                       for lo, m, hi in zip(low, means, high))
            assert all(a < b for a, b in zip(budgets, budgets[1:]))
            assert all(a <= b + 1e-12 for a, b in zip(means, means[1:]))
            is_bbht = method == "BBHT-only"
            bottom.fill_between(budgets, low, high, color=color,
                                alpha=.10 if is_bbht else .045, linewidth=0, zorder=1)
            bottom.plot(budgets, means, color=color, lw=1.65 if is_bbht else 1.15,
                        ls="-" if is_bbht else (0, (4, 2.5)),
                        alpha=1 if is_bbht else .85, zorder=4 if is_bbht else 3)
            indexes = [j for j, budget in enumerate(budgets) if budget in [10, 100, 1000, 10000]]
            bottom.plot([budgets[j] for j in indexes], [means[j] for j in indexes],
                        ls="none", marker=marker, ms=3.6, mec=color, mew=.7,
                        mfc=color if is_bbht else "white", zorder=5)
            plotted_curves.extend((ds, method, b, m, lo, hi)
                                  for b, m, lo, hi in zip(budgets, means, low, high))
    top.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.02),
               ncol=3, frameon=False, fontsize=7.1, handletextpad=.25,
               columnspacing=.55, handlelength=1)
    for ax in [top, bottom]:
        ax.set_axisbelow(True)
        ax.tick_params(which="major", length=3.2, width=.8, pad=3)
        ax.tick_params(which="minor", length=1.6, width=.45)
        ax.grid(which="major", color="#bfc2c5", lw=.45, alpha=.65)
        ax.grid(which="minor", color="#d3d5d7", lw=.28, alpha=.55)

axs[0].set_ylabel("First-hit cost ratio\nSparse-RS / BBHT", labelpad=4)
axs[2].set_ylabel("Attack success rate (%)", labelpad=4)
for i, ax in enumerate(axs):
    ax.text(-.16, 1.04, "abcd"[i], transform=ax.transAxes,
            ha="left", va="bottom", fontsize=10, fontweight="bold")
fig.legend(handles=[
    Line2D([0], [0], color="#444444", ls="-", lw=1.65, marker="o", ms=4,
           mfc="#444444", label="BBHT (quantum; filled markers)"),
    Line2D([0], [0], color="#444444", ls=(0, (4, 2.5)), lw=1.15, marker="o", ms=4,
           mfc="white", label="Sparse-RS (classical; open markers)")],
    loc="lower center", bbox_to_anchor=(.54, .018), ncol=2, frameon=False,
    fontsize=8, handlelength=2.6, columnspacing=2)

assert len(plotted_points) == 300 and len(plotted_curves) == 1704
fig.savefig(OUT / (STEM + ".pdf"), dpi=600, facecolor="white")
fig.savefig(OUT / (STEM + ".svg"), dpi=600, facecolor="white")
fig.savefig(OUT / (STEM + ".png"), dpi=600, facecolor="white")
plt.close(fig)

print("Figure 2:", len(plotted_points), "image-setting points,", len(plotted_curves), "curve rows.")
