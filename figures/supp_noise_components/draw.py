"""Supplementary figure (noise components): mean restricted first-hit cost of BBHT and GAS-BBHT
under noise, on the matched images of Figure 3.

Input:  ../fig3_nisq_resilience/data/per_image_metrics.csv (written by that prepare.py).
Output: data/appendix_*.csv and appendix_bbht_gas_first_hit_cost.{pdf,svg,png} in this directory.
"""
from pathlib import Path
import csv
import math

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

OUT = Path(__file__).resolve().parent
STEM = 'appendix_bbht_gas_first_hit_cost'
H = 100000
BOOTSTRAPS = 4000
BOOTSTRAP_SEED = 2026101805
METHODS = ['BBHTOnly', 'GASBBHT']
COLORS = {'BBHTOnly': '#b2182b', 'GASBBHT': '#2166ac'}
MARKERS = {'BBHTOnly': 's', 'GASBBHT': 'o'}
DISPLAY = {'BBHTOnly': 'BBHT-only', 'GASBBHT': 'GAS-BBHT'}
SETTINGS = [
    ('CIFAR10-RGB111-WRN28-10-Adv-1pixel', 'CIFAR-10', 13),
    ('Tiny-RGB111-ResNet50-1pixel', 'Tiny-ImageNet', 15),
    ('ImageNet-RGB111-ResNet50-Adv-1pixel', 'ImageNet', 19),
]
NOISE = [
    (0.0, '-', r'$p=0$ (clean)'),
    (0.001, (0, (5, 2.2)), r'$p=10^{-3}$'),
    (0.005, (0, (5, 2, 1.1, 2)), r'$p=5\times10^{-3}$'),
    (0.01, (0, (1.1, 1.7)), r'$p=10^{-2}$'),
]


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare_data():
    source = OUT.parent / 'fig3_nisq_resilience/data/per_image_metrics.csv'
    with source.open() as f:
        source_rows = list(csv.DictReader(f))
    # Both methods use all matched images and noise conditions.
    rows = [r for r in source_rows if r['method'] in METHODS]
    assert len(rows) == 1200
    lookup = {(r['dataset'], int(r['image_index']), r['method'], float(r['p'])): r for r in rows}
    assert len(lookup) == len(rows)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    aggregated, paired = [], []
    for ds, _, n in SETTINGS:
        ids = sorted({int(r['image_index']) for r in rows if r['dataset'] == ds})
        assert len(ids) == 50
        bins = {}
        for i in ids:
            reference = lookup[ds, i, METHODS[0], 0.0]
            rho = float(reference['rho'])
            assert 0 < rho <= 1
            decade = math.floor(math.log10(rho))
            bins.setdefault(decade, []).append(i)
            for method in METHODS:
                for p, _, _ in NOISE:
                    r = lookup[ds, i, method, p]
                    assert int(r['runs']) == 10 and int(r['n']) == n
                    assert float(r['rho']) == rho
                    assert 0 < float(r['mean_cost']) <= H
        for decade, image_ids in sorted(bins.items()):
            size = len(image_ids)
            # Resample paired images once, then reuse for every method/condition.
            boot_indices = rng.integers(0, size, size=(BOOTSTRAPS, size))
            for p, _, _ in NOISE:
                vectors = {}
                for method in METHODS:
                    rr = [lookup[ds, i, method, p] for i in image_ids]
                    values = np.array([float(r['mean_cost']) for r in rr])
                    vectors[method] = values
                    if size >= 5:
                        means = values[boot_indices].mean(axis=1)
                        lo, hi = np.quantile(means, [0.025, 0.975])
                    else:
                        lo = hi = ''
                    aggregated.append(dict(
                        dataset=ds, n=n, method=method, p=p, decade=decade,
                        bin_center=10.0 ** (decade + 0.5), images=size,
                        mean_cost=float(values.mean()), ci_low=lo, ci_high=hi,
                        hits_by_H=sum(int(r['hits_by_H']) for r in rr),
                        runs=size * 10, estimand='mean_restricted_first_hit_queries',
                    ))
                difference = vectors['GASBBHT'] - vectors['BBHTOnly']
                boot_diff = difference[boot_indices].mean(axis=1)
                paired.append(dict(
                    dataset=ds, p=p, decade=decade, images=size,
                    mean_GAS_minus_BBHT=float(difference.mean()),
                    ci_low=float(np.quantile(boot_diff, .025)) if size >= 5 else '',
                    ci_high=float(np.quantile(boot_diff, .975)) if size >= 5 else '',
                ))
    assert len(aggregated) == 112 and len(paired) == 56
    assert sum(r['runs'] for r in aggregated) == 12000
    envelopes = []
    for ds, _, _ in SETTINGS:
        for method in METHODS:
            decades = sorted({r['decade'] for r in aggregated if r['dataset'] == ds})
            for decade in decades:
                rr = [r for r in aggregated if (r['dataset'], r['method'], r['decade']) == (ds, method, decade)]
                assert len(rr) == 4
                envelopes.append(dict(dataset=ds, method=method, decade=decade,
                    bin_center=rr[0]['bin_center'], lower=min(r['mean_cost'] for r in rr),
                    upper=max(r['mean_cost'] for r in rr)))
    assert len(envelopes) == 28
    write_csv(OUT / 'data/appendix_method_costs.csv', aggregated)
    write_csv(OUT / 'data/appendix_cost_envelopes.csv', envelopes)
    write_csv(OUT / 'data/appendix_paired_cost_differences.csv', paired)
    return aggregated, envelopes


def draw(rows, envelopes):
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'mathtext.fontset': 'dejavuserif', 'font.size': 7.5,
        'axes.labelsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'axes.linewidth': .65, 'axes.spines.top': True, 'axes.spines.right': True,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.dpi': 600, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 80 / 25.4))
    fig.subplots_adjust(left=.105, right=.985, bottom=.31, top=.82, wspace=.38)
    grid = sorted(m * 10.0 ** e for e in range(-3, 9) for m in (1, 2, 5))
    points = intervals = 0
    for a, (ax, (ds, title, n)) in enumerate(zip(axes, SETTINGS)):
        rr_all = [r for r in rows if r['dataset'] == ds]
        bounds = [float(r[k]) for r in rr_all for k in ['mean_cost', 'ci_low', 'ci_high'] if r[k] != '']
        assert all(math.isfinite(v) and v > 0 for v in bounds)
        ymin = max(v for v in grid if v <= min(bounds) * .8)
        ymax = min(v for v in grid if v >= max(bounds) * 1.15)
        xmin = 1e-4 if a == 0 else 1e-5
        ax.set(xscale='log', yscale='log', xlim=(xmin, .75), ylim=(ymin, ymax),
               xlabel=r'Marked-state density, $\rho$')
        ax.set_xticks([v for v in [1e-5, 1e-4, 1e-3, 1e-2, 1e-1] if v >= xmin])
        ax.set_yticks([10.0 ** e for e in range(-3, 9) if ymin <= 10.0 ** e <= ymax])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which='major', length=3, width=.65)
        ax.tick_params(which='minor', length=1.6, width=.4)
        ax.set_axisbelow(True)
        ax.grid(which='major', color='#CFD3D5', lw=.4, alpha=.65)
        ax.grid(which='minor', color='#DFE1E3', lw=.25, alpha=.65)
        for method in ['GASBBHT', 'BBHTOnly']:
            ee = sorted([r for r in envelopes if r['dataset'] == ds and r['method'] == method], key=lambda r: r['decade'])
            ax.fill_between([r['bin_center'] for r in ee], [r['lower'] for r in ee],
                            [r['upper'] for r in ee], color=COLORS[method], alpha=.07, linewidth=0, zorder=.5)
        # Draw noiseless references last so their clean first-hit ordering stays visible.
        for p, style, _ in reversed(NOISE):
            for method in ['GASBBHT', 'BBHTOnly']:
                rr = sorted([r for r in rr_all if r['method'] == method and r['p'] == p], key=lambda r: r['decade'])
                xs = [r['bin_center'] for r in rr]
                ys = [r['mean_cost'] for r in rr]
                assert all(xmin < x < .75 for x in xs)
                assert all(ymin < y < ymax for y in ys)
                z = 5 if p == 0 else 3
                ax.plot(xs, ys, color=COLORS[method], ls=style,
                        lw=1.35 if p == 0 else .95, zorder=z)
                for r, x, y in zip(rr, xs, ys):
                    filled = r['images'] >= 5
                    if filled:
                        lo, hi = r['ci_low'], r['ci_high']
                        assert ymin < lo <= y <= hi < ymax
                        ax.errorbar(x, y, yerr=[[y-lo], [hi-y]], fmt='none',
                            ecolor=COLORS[method], elinewidth=.45, capsize=1.0,
                            capthick=.45, alpha=.5, zorder=z-.2)
                        intervals += 1
                    size = (3.7 if p == 0 else 2.9) if method == 'GASBBHT' else (3.1 if p == 0 else 2.4)
                    ax.plot(x, y, ls='none', marker=MARKERS[method], ms=size,
                        mec=COLORS[method], mew=.65, mfc=COLORS[method] if filled else 'white', zorder=z+.2)
                    points += 1
        counts = sorted([r for r in rr_all if r['method'] == 'BBHTOnly' and r['p'] == 0], key=lambda r: r['decade'])
        for r in counts:
            ax.text(r['bin_center'], 1.035, str(r['images']), ha='center', va='bottom',
                    transform=ax.get_xaxis_transform(), fontsize=7.2, color='#535F68')
        ax.text(.5, 1.155, title + r' ($n=%d$)' % n, ha='center', va='bottom', transform=ax.transAxes, fontsize=8)
        ax.annotate('abc'[a], xy=(0, 1), xycoords='axes fraction', xytext=(-17, 23),
                    textcoords='offset points', ha='left', va='bottom', fontsize=8, fontweight='bold')
    axes[0].set_ylabel('Restricted first-hit queries\n(lower is better)', rotation=90, rotation_mode='anchor')
    handles = [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], ms=3.5, lw=1.2, label=DISPLAY[m]) for m in METHODS]
    handles.append(Patch(facecolor='#777777', alpha=.14, edgecolor='none', label='Noise envelope'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .103), ncol=3,
               fontsize=7.5, handlelength=2.4, columnspacing=1.6)
    noise_handles = [Line2D([0], [0], color='#47515A', ls=style, lw=1.1, label=label) for p, style, label in NOISE]
    fig.legend(handles=noise_handles, loc='lower center', bbox_to_anchor=(.54, .018), ncol=4,
               fontsize=7.5, handlelength=2.8, columnspacing=1.6)
    assert points == 112 and intervals == 96
    fig.savefig(OUT / (STEM + '.pdf'), facecolor='white')
    fig.savefig(OUT / (STEM + '.svg'), facecolor='white')
    fig.savefig(OUT / (STEM + '.png'), facecolor='white', dpi=600)
    plt.close(fig)
    return points, intervals


if __name__ == '__main__':
    rows, envelopes = prepare_data()
    print('Noise components:', draw(rows, envelopes), '(points, intervals).')
