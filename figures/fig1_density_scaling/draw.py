"""Figure 1 (density scaling): draw from data/source_data.csv written by prepare.py.

Mean first-hit queries (restricted at H = 1e5) against marked-state density, with the
reference curves 1/rho, 4.5/sqrt(rho) and the counting reference; panel a has an inset
on the crossover region. Output: panel_first_hit_bbht_crossover_inset.{pdf,svg,png} and
data/reference_curves.csv.
"""
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FixedFormatter
import numpy as np

OUT = Path(__file__).resolve().parent
STEM = "panel_first_hit_bbht_crossover_inset"
with (OUT / "data" / "source_data.csv").open(newline="") as handle:
    points = list(csv.DictReader(handle))
assert len(points) == 77

# Explicit field mapping: rho_geomean -> x; restricted_mean_queries_H1e5 -> y;
# ci_low / ci_high -> percentile CI; n_images -> independent image count.
SETTINGS = [
    ("ImageNet-RGB111-ResNet50-1pixel", 19, "ImageNet (single-pixel attack)",
     r"Attack target: ResNet-50, $n=19$"),
    ("CIFAR10-RGB111-2pixCorr-ResNet20-2pixel", 23, "CIFAR-10 (two-pixel attack)",
     r"Attack target: ResNet-20, $n=23$"),
]
METHODS = ["BBHT-only", "GAS-BBHT", "Sparse-RS", "Counting + Grover",
           "Uniform (S2)", "BruSLe", "OnePixelDE"]
STYLES = {
    "BBHT-only": ("#d62728", "-", "s", 1.65, 4.8, 10),
    "GAS-BBHT": ("#858585", "--", "D", 1.0, 3.7, 4),
    "Sparse-RS": ("#1f77b4", "-", "^", 1.45, 4.8, 8),
    "Counting + Grover": ("#2ca02c", "-", "o", 1.3, 4.5, 5),
    "Uniform (S2)": ("#536171", ":", "v", 1.0, 3.7, 3),
    "BruSLe": ("#d08a21", "-", "P", 1.0, 3.7, 3),
    "OnePixelDE": ("#9467bd", "-.", "X", 1.0, 3.7, 3),
}
DISPLAY = {"BBHT-only": "BBHT", "Counting + Grover": "Vanilla Grover", "Uniform (S2)": "Uniform sampling (S2)",
           "BruSLe": "BruSLe (ImageNet)", "OnePixelDE": "OnePixelDE (ImageNet)"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 8.0,
    "axes.labelsize": 8.5, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "axes.linewidth": 0.8, "axes.spines.top": True, "axes.spines.right": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "legend.frameon": False, "savefig.dpi": 600,
    "xtick.direction": "out", "ytick.direction": "out",
})
fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 110 / 25.4))
fig.subplots_adjust(left=.102, right=.982, bottom=.275, top=.815, wspace=.25)
plotted = []
intervals = []
reference_rows = []
annotation_clearances = {}

for panel, (ax, (dataset, n, title, subtitle)) in enumerate(zip(axes, SETTINGS)):
    ax.set(xscale="log", yscale="log", xlim=(1e-7, 1), ylim=(1, 170000),
           xlabel=r"Marked-state density, $\rho=M/N$")
    ax.set_xticks([10.0 ** e for e in range(-7, 1)])
    ax.set_yticks([1, 10, 100, 1000, 10000, 100000])
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=list(range(2, 10)), numticks=100))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=list(range(2, 10)), numticks=100))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="major", length=3.2, width=.8, pad=3)
    ax.tick_params(which="minor", length=1.7, width=.45)
    ax.set_axisbelow(True)
    # Grid segments are placed after text is measured, with real gaps at labels.
    ax.grid(False, which="both")

    xs = [10 ** (-7 + i * 7 / 599) for i in range(600)]
    uniform = [1 / x for x in xs]
    bbht = [4.5 / math.sqrt(x) for x in xs]
    counting = [math.sqrt(2 ** n) + math.pi ** 2 / (2 * math.sqrt(x)) for x in xs]
    ax.fill_between(xs, 1, counting, facecolor="#a5a5a5", alpha=.38, zorder=-5)
    # Bound the visible path explicitly, instead of leaving out-of-frame PDF
    # geometry under the panel titles. The displayed reference is unchanged.
    visible_uniform_x = [1 / 170000] + [x for x in xs if x > 1 / 170000]
    ax.plot(visible_uniform_x, [1 / x for x in visible_uniform_x],
            color="#999999", ls="--", lw=.95, alpha=.8, zorder=1)
    ax.plot(xs, bbht, color="#d62728", ls="--", lw=1.15, alpha=.9, zorder=2)
    ax.plot(xs, counting, color="#555555", ls="--", lw=1.15, alpha=.9, zorder=2)
    # Horizon reference is drawn after annotation clearances are measured.
    horizon_label = ax.text(.035 if panel == 0 else .975,
            .31 if panel == 0 else .88, r"$H=10^5$", transform=ax.transAxes,
            ha="left" if panel == 0 else "right", va="top",
            fontsize=7.8, color="#555555")
    # Empty lower-left region; this label does not cover measured data or CIs.
    zone_label = ax.text(.035, .085, "Vanilla Grover dead zone\n(before counting completes)",
            transform=ax.transAxes, fontsize=7.6, color="#444444", fontstyle="italic",
            va="bottom", bbox=dict(boxstyle="round,pad=.3", fc="white", ec="#888888", lw=.6, alpha=.9))
    annotation_clearances[ax] = [horizon_label, zone_label]
    for x, u, b, c in zip(xs, uniform, bbht, counting):
        reference_rows.append({"dataset": dataset, "n": n, "rho": x,
            "uniform_reference": u, "BBHT_upper_bound_reference": b, "counting_reference": c})

    for method in METHODS:
        rows = sorted((r for r in points if r["dataset"] == dataset and r["method"] == method),
                      key=lambda r: float(r["rho_bin_lower"]))
        if not rows:
            # Only the ImageNet cohort has the two added classical competitors.
            assert dataset.startswith("CIFAR") and method in ["BruSLe", "OnePixelDE"]
            continue
        color, ls, marker, lw, ms, z = STYLES[method]
        x = [float(r["rho_geomean"]) for r in rows]
        y = [float(r["restricted_mean_queries_H1e5"]) for r in rows]
        if not all(math.isfinite(v) and v > 0 for v in x + y):
            raise ValueError("All logarithmic-axis observations must be finite and positive")
        assert all(left < right for left, right in zip(x, x[1:]))
        ax.plot(x, y, color=color, ls=ls, lw=lw, zorder=z)
        for r, xi, yi in zip(rows, x, y):
            full = r["low_n"] == "False"
            assert full == (int(r["n_images"]) >= 5)
            if method in ["BBHT-only", "Sparse-RS"] and full:
                low, high = float(r["ci_low"]), float(r["ci_high"])
                assert 0 < low <= yi <= high
                ax.errorbar(xi, yi, yerr=[[yi - low], [high - yi]], fmt="none",
                            ecolor=color, elinewidth=.8, capsize=2.0, capthick=.7,
                            alpha=.9, zorder=z - .3)
                intervals.append((dataset, method, xi, low, high))
            ax.plot(xi, yi, ls="none", marker=marker, ms=ms,
                    mec="white" if full else color, mfc=color if full else "white",
                    mew=.7 if full else .9, zorder=z + .1)
            plotted.append((dataset, method, xi, yi))
    ax.text(.5, 1.17, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.4)
    ax.text(.5, 1.09, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.1)
    ax.text(-.14, 1.17, "ab"[panel], transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, fontweight="bold")
    for r in points:
        if r["dataset"] == dataset and r["method"] == "BBHT-only":
            ax.text(float(r["rho_geomean"]), 1.012, r["n_images"],
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5, color="#555555")


# Inset: keep only the five comparison
# curves that approach/cross near rho=1e-3 and cost=1e3. Log-log geometry is
# exactly the same as the main panel; crossings are between saved bin means.
INSET_METHODS = ["Counting + Grover", "Uniform (S2)", "BruSLe", "OnePixelDE", "Sparse-RS"]
INSET_X = (2.8e-4, 6e-3)
INSET_Y = (100, 5000)
inset = axes[0].inset_axes([.57, .65, .40, .27], zorder=30)
inset.set(xscale="log", yscale="log", xlim=INSET_X, ylim=INSET_Y)
inset.xaxis.set_major_locator(FixedLocator([3e-4, 1e-3, 5e-3]))
inset.xaxis.set_major_formatter(FixedFormatter([r"$3\!\times\!10^{-4}$", r"$10^{-3}$", r"$5\!\times\!10^{-3}$"]))
inset.yaxis.set_major_locator(FixedLocator([1000, 3000]))
inset.yaxis.set_major_formatter(FixedFormatter(["1000", "3000"]))
inset.xaxis.set_minor_locator(LogLocator(base=10, subs=list(range(2, 10)), numticks=100))
inset.yaxis.set_minor_locator(LogLocator(base=10, subs=list(range(2, 10)), numticks=100))
inset.xaxis.set_minor_formatter(NullFormatter())
inset.yaxis.set_minor_formatter(NullFormatter())
inset.xaxis.tick_top()
inset.get_xticklabels()[-1].set_ha("right")
inset.tick_params(which="major", labelsize=7.3, length=2.2, width=.6, pad=1.8)
inset.tick_params(which="minor", length=1.2, width=.35)
inset.set_axisbelow(True)
inset.grid(which="major", color="#bfc2c5", lw=.4, alpha=.65)
inset.grid(which="minor", color="#d3d5d7", lw=.25, alpha=.45)
for spine in inset.spines.values():
    spine.set_edgecolor("#555555")
    spine.set_linewidth(.7)
inset_observations = []
for method in INSET_METHODS:
    rows = sorted((r for r in points if r["dataset"] == SETTINGS[0][0] and r["method"] == method),
                  key=lambda r: float(r["rho_geomean"]))
    color, ls, marker, lw, ms, z = STYLES[method]
    x = np.array([float(r["rho_geomean"]) for r in rows])
    y = np.array([float(r["restricted_mean_queries_H1e5"]) for r in rows])
    assert np.all(np.diff(x) > 0) and np.all(y > 0)
    # Explicit boundary interpolation retains the original straight log-log
    # connecting segments; interpolated boundaries are never drawn as markers.
    visible_x = np.r_[INSET_X[0], x[(x > INSET_X[0]) & (x < INSET_X[1])], INSET_X[1]]
    visible_y = 10 ** np.interp(np.log10(visible_x), np.log10(x), np.log10(y))
    assert np.all((visible_y > INSET_Y[0]) & (visible_y < INSET_Y[1]))
    inset.plot(visible_x, visible_y, color=color, ls=ls, lw=1.05, zorder=z)
    for r, xi, yi in zip(rows, x, y):
        if not (INSET_X[0] <= xi <= INSET_X[1] and INSET_Y[0] <= yi <= INSET_Y[1]):
            continue
        if method == "Sparse-RS":
            low, high = float(r["ci_low"]), float(r["ci_high"])
            inset.errorbar(xi, yi, yerr=[[yi-low], [high-yi]], fmt="none",
                          ecolor=color, elinewidth=.65, capsize=1.4, capthick=.6,
                          alpha=.8, zorder=z-.3)
        inset.plot(xi, yi, ls="none", marker=marker, ms=3.2, mec="white",
                   mfc=color, mew=.5, zorder=z+.1)
        inset_observations.append([method, float(xi), float(yi)])
axes[0].set_ylabel("Mean first-hit queries\n" + r"(restricted at $H=10^5$)", labelpad=4)
handles = []
for method in METHODS:
    color, ls, marker, lw, ms, z = STYLES[method]
    handles.append(Line2D([0], [0], color=color, ls=ls, marker=marker, lw=lw, ms=ms,
                          mec="white", mew=.7, label=DISPLAY.get(method, method)))
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.535, .095), ncol=4,
           fontsize=7.5, handlelength=2.2, columnspacing=1.15, handletextpad=.45, labelspacing=.65)
theory = [
    Line2D([0], [0], color="#999999", ls="--", lw=.95, label=r"Uniform reference: $1/\rho$"),
    Line2D([0], [0], color="#d62728", ls="--", lw=1.15, label="BBHT upper-bound ref.: 4.5/√ρ"),
    Line2D([0], [0], color="#555555", ls="--", lw=1.15, label="Counting-cost reference"),
]
fig.legend(handles=theory, loc="lower center", bbox_to_anchor=(.535, .025), ncol=3,
           fontsize=7.5, handlelength=2.1, columnspacing=1.15, handletextpad=.45)

assert len(plotted) == 77
assert len(intervals) == 22
fig.canvas.draw()

def subtract_interval(segments, low, high):
    remaining = []
    for start, stop in segments:
        if high <= start or low >= stop:
            remaining.append((start, stop))
        else:
            if start < low:
                remaining.append((start, low))
            if high < stop:
                remaining.append((high, stop))
    return remaining

for ax in axes:
    renderer = fig.canvas.get_renderer()
    rectangles = []
    for text in annotation_clearances[ax]:
        artist = text.get_bbox_patch() or text
        rectangle = artist.get_window_extent(renderer).padded(2 * fig.dpi / 72)
        rectangles.append(rectangle.transformed(ax.transAxes.inverted()))
    if ax is axes[0]:
        rectangles.append(inset.get_tightbbox(renderer).padded(1.5 * fig.dpi / 72)
                          .transformed(ax.transAxes.inverted()))
    horizon_y = ax.transAxes.inverted().transform(ax.transData.transform((1, 100000)))[1]
    horizon_parts = [(0, 1)]
    for box in rectangles:
        if box.y0 <= horizon_y <= box.y1:
            horizon_parts = subtract_interval(horizon_parts, box.x0, box.x1)
    ax.add_collection(LineCollection([((a, horizon_y), (b, horizon_y)) for a, b in horizon_parts],
                     colors="#777777", linestyles=(0, (2, 3)), linewidths=.6,
                     alpha=.65, transform=ax.transAxes, zorder=1))
    for which, color, width, alpha in [("major", "#bfc2c5", .45, .65),
                                        ("minor", "#d3d5d7", .28, .55)]:
        segments = []
        ticks_x = ax.get_xticks(minor=(which == "minor"))
        ticks_y = ax.get_yticks(minor=(which == "minor"))
        for value in ticks_x:
            x = ax.transAxes.inverted().transform(ax.transData.transform((value, 1)))[0]
            if not 0 < x < 1:
                continue
            lengths = [(0, 1)]
            for box in rectangles:
                if box.x0 <= x <= box.x1:
                    lengths = subtract_interval(lengths, box.y0, box.y1)
            segments.extend([((x, a), (x, b)) for a, b in lengths])
        for value in ticks_y:
            y = ax.transAxes.inverted().transform(ax.transData.transform((1, value)))[1]
            if not 0 < y < 1:
                continue
            lengths = [(0, 1)]
            for box in rectangles:
                if box.y0 <= y <= box.y1:
                    lengths = subtract_interval(lengths, box.x0, box.x1)
            segments.extend([((a, y), (b, y)) for a, b in lengths])
        ax.add_collection(LineCollection(segments, colors=color, linewidths=width,
                                         alpha=alpha, transform=ax.transAxes, zorder=-1))

fig.savefig(OUT / (STEM + ".pdf"), dpi=600, facecolor="white")
fig.savefig(OUT / (STEM + ".svg"), dpi=600, facecolor="white")
fig.savefig(OUT / (STEM + ".png"), dpi=600, facecolor="white")
plt.close(fig)
with (OUT / "data" / "reference_curves.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(reference_rows[0]))
    writer.writeheader()
    writer.writerows(reference_rows)

print("Figure 1:", len(points), "points.")
