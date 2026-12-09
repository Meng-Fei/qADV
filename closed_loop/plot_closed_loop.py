"""Reproduce the published-style CIFAR-10 closed-loop figure from the adjacent JSON.

Run: python plot_closed_loop.py
Tested with Python 3.11.15, matplotlib 3.11.2 and numpy 2.4.6.
Install the plotting libraries with: python -m pip install matplotlib==3.11.2 numpy==2.4.6
The PDF and PNG are written to reproduced/ next to this file.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter


BUDGETS = [100, 200, 400, 1000]
METHODS = [("BBHT-only", "BBHT", "#d62728", "s"),
           ("Sparse-RS", "Sparse-RS", "#1f77b4", "^"),
           ("Vanilla Grover", "Vanilla Grover", "#2ca02c", "o")]
OUTPUT_NAME = "figure_closed_loop_three_methods"


def estimates(summary, method, metric):
    mean, lower, upper = [], [], []
    for budget in BUDGETS:
        record = summary["groups"][method][str(budget)][metric]
        vals = np.asarray(record["values"], dtype=float)
        assert vals.shape == (5,) and record["n"] == 5
        centre = vals.mean()
        half = 2.7764451051977987 * vals.std(ddof=1) / np.sqrt(5)
        saved = [record[k] for k in ("mean", "ci_low", "ci_high")]
        np.testing.assert_allclose(saved, [centre, centre-half, centre+half],
                                   rtol=0, atol=1e-8)
        mean.append(saved[0])
        lower.append(saved[0] - saved[1])
        upper.append(saved[2] - saved[0])
    return mean, [lower, upper]


def fixed_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FixedFormatter([f"{tick:,}" for tick in ticks]))


def render(summary, out, mark_zero=False):
    assert summary["budgets"] == BUDGETS
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
        "font.size": 8.5, "axes.titlesize": 9.6, "axes.labelsize": 8.4,
        "axes.edgecolor": "#333333", "axes.linewidth": 0.6,
        "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
        "text.color": "#161616", "axes.labelcolor": "#161616",
        "xtick.color": "#252525", "ytick.color": "#252525",
        "legend.fontsize": 7.7, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(180/25.4, 86/25.4), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.981, bottom=0.325, top=0.91,
                        wspace=0.305)

    for ax, metric, title, letter in zip(
        axes, ["n_adv", "held_out_accuracy_pct"],
        ["Adversarial sample yield", "Accuracy after fine-tuning"], ["a", "b"]
    ):
        ax.set_axisbelow(True)
        ax.set_xscale("log")
        ax.set_xlim(87, 1145)
        ax.tick_params(which="major", direction="out", length=3, width=0.6, pad=3)
        ax.tick_params(which="minor", direction="out", length=1.7, width=0.4)
        fixed_ticks(ax.xaxis, BUDGETS)
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[3, 5, 6, 7, 8, 9]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="major", color="#dadada", linewidth=0.45, linestyle=":")
        ax.set_title(title, pad=6)
        ax.annotate(letter, xy=(-0.018, 1), xycoords="axes fraction",
                    xytext=(0, 6), textcoords="offset points", ha="right",
                    va="baseline", fontsize=11, fontweight="bold")
        for key, _, colour, marker in METHODS:
            mean, errors = estimates(summary, key, metric)
            x = np.asarray(BUDGETS, dtype=float)
            mean = np.asarray(mean)
            errors = np.asarray(errors)
            if metric == "n_adv" and key == "Vanilla Grover":
                assert mean[0] == 0 and np.all(errors[:, 0] == 0)
                x, mean, errors = x[1:], mean[1:], errors[:, 1:]
            if metric == "held_out_accuracy_pct":
                # Small visual offset on a log x axis so coincident CIs can be read.
                offset = {"BBHT-only": -0.017, "Sparse-RS": 0, "Vanilla Grover": 0.017}
                x = x * 10**offset[key]
            ax.errorbar(x, mean, yerr=errors, color=colour,
                        marker=marker, markersize=4.4, markeredgewidth=0.65,
                        linewidth=1.35, elinewidth=0.9, capsize=2.9,
                        capthick=0.9, solid_capstyle="round", zorder=4)

    axes[0].set_ylabel("Distinct adversarial training images", labelpad=4)
    axes[0].set_yscale("log")
    axes[0].set_ylim(185, 6000)
    fixed_ticks(axes[0].yaxis, [200, 500, 1000, 2000, 5000])
    axes[0].yaxis.set_minor_locator(LogLocator(base=10, subs=[3, 4, 6, 7, 8, 9]))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    zero_anchor = dict(xy=(100, 0), xycoords=axes[0].get_xaxis_transform(),
                       textcoords="offset points", color="#237023",
                       annotation_clip=False)
    if mark_zero:
        # The cross is a note below the tick labels; zero has no log coordinate.
        axes[0].annotate(r"$\times$", xytext=(0, -21.5), ha="center",
                         va="center", fontsize=11, **zero_anchor)
        axes[0].annotate("Vanilla Grover: 0 examples",
                         xytext=(7, -21.5), ha="left", va="center",
                         fontsize=7.2, **zero_anchor)
    else:
        axes[0].annotate(r"Vanilla Grover: 0 examples at $T=100$",
                         xytext=(0, -17.5), ha="left", va="top",
                         fontsize=7.5, **zero_anchor)
    axes[1].set_ylabel("Held-out random-K1 accuracy (%)", labelpad=4)
    axes[1].set_ylim(69.95, 77.15)
    fixed_ticks(axes[1].yaxis, range(70,78))
    base = summary["fixed_base"]["held_out_accuracy_pct"]
    anchor = summary["shared_anchor_only"]["held_out_accuracy_pct"]["mean"]
    assert summary["Grover_T100_shared_anchor_models"] == 5
    np.testing.assert_array_equal(
        summary["groups"]["Vanilla Grover"]["100"]["held_out_accuracy_pct"]["values"],
        summary["shared_anchor_only"]["held_out_accuracy_pct"]["values"],
    )
    ref1 = axes[1].axhline(base, color="#595959", ls=(0,(5,2.8)), lw=0.9,
                           label=f"Pretrained base ({base:.2f}%)", zorder=2)
    ref2 = axes[1].axhline(anchor, color="#595959", ls=(0,(1,1.8)), lw=0.95,
                           label=f"Anchor-only ({anchor:.2f}%)", zorder=2)
    fig.text(0.542, 0.142, r"Query budget $T$ (oracle queries per source image)",
             ha="center", fontsize=8.5)
    handles = [Line2D([], [], color=colour, marker=marker, label=name,
                      lw=1.35, markersize=4.4, markeredgewidth=0.65)
               for _, name, colour, marker in METHODS]
    fig.legend(handles=[*handles, ref1, ref2], ncol=5, loc="lower center",
               bbox_to_anchor=(0.505, 0.035), borderaxespad=0, borderpad=0.2,
               frameon=False, handlelength=1.85, handletextpad=0.47,
               columnspacing=1.18)
    fig.canvas.draw()
    a,b = [ax.get_position().bounds for ax in axes]
    np.testing.assert_allclose(a[1:], b[1:], atol=1e-10)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{OUTPUT_NAME}_zero_marked" if mark_zero else OUTPUT_NAME
    fig.savefig(out / f"{stem}.pdf", metadata={"Title":"CIFAR-10 closed-loop adversarial training"})
    fig.savefig(out / f"{stem}.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=here / "reproduced")
    parser.add_argument("--data", type=Path, default=here / "figure_closed_loop_data.json",
                        help="Figure JSON written by verify_results.py")
    args = parser.parse_args()
    with args.data.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    render(summary, args.output_dir, mark_zero=True)
