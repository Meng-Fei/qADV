"""Figure 1 (density scaling): statistics from the per-run first-hit records.

Inputs: data/first_hit_records.csv, one row per (dataset, method, image, seed); T1 = first-hit
        query count (-1 = no hit); data/cohort.csv, density rho = M/N of each image.
Output: data/source_data.csv (restricted mean first-hit cost per density decade, method),
        data/paired_cost_ratios.csv (ratios of restricted means, with bootstrap intervals).

Costs are restricted to H = 1e5 (no hit by H contributes H), averaged over the 10 seeds of
an image and then over the images of a density decade. Intervals: 4000 image-bootstrap
resamples, percentile 95%, omitted for bins with fewer than 5 images.
"""
from pathlib import Path
import csv

import numpy as np

OUT = Path(__file__).resolve().parent
DATA = OUT / 'data'
H, N_BOOT, SEED = 100000, 4000, 20261004
DATASETS = ['ImageNet-RGB111-ResNet50-1pixel', 'CIFAR10-RGB111-2pixCorr-ResNet20-2pixel']
METHODS = ['BBHT-only', 'GAS-BBHT', 'Sparse-RS', 'Counting + Grover',
           'Uniform (S2)', 'BruSLe', 'OnePixelDE']
RATIOS = [('Sparse-RS', 'BBHT-only'), ('GAS-BBHT', 'BBHT-only'),
          ('Counting + Grover', 'BBHT-only'), ('Uniform (S2)', 'Sparse-RS')]
SHOW_CI = ['BBHT-only', 'Sparse-RS']


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


records = read_csv(DATA / 'first_hit_records.csv')
cohort = read_csv(DATA / 'cohort.csv')
assert len(records) == 6000 and len(cohort) == 100
meta = {(r['dataset'], int(r['image_index'])): r for r in cohort}
by_image = {}
for r in records:
    t = int(r['T1'])
    assert t == -1 or t > 0
    cost = t if 0 < t <= H else H
    by_image.setdefault((r['dataset'], r['method'], int(r['image_index'])), []).append(
        (int(r['seed']), cost, not 0 < t <= H))
assert all(len(v) == len({t[0] for t in v}) == 10 for v in by_image.values())

points, ratios = [], []
for dsi, ds in enumerate(DATASETS):
    ids = sorted(i for d, i in meta if d == ds)
    assert len(ids) == 50
    methods = METHODS if dsi == 0 else METHODS[:5]   # BruSLe, OnePixelDE: ImageNet only
    rho = np.array([float(meta[ds, i]['rho']) for i in ids])
    exponents = np.floor(np.log10(rho)).astype(int)
    means = {m: np.array([sum(t[1] for t in by_image[ds, m, i]) / 10 for i in ids]) for m in methods}
    misses = {m: np.array([sum(t[2] for t in by_image[ds, m, i]) / 10 for i in ids]) for m in methods}
    for exp in sorted(set(exponents)):
        ix = np.flatnonzero(exponents == exp)
        n = len(ix)
        lo_rho = 10.0 ** int(exp)
        weights = np.random.default_rng(SEED + 100 + int(exp) + dsi).multinomial(
            n, np.full(n, 1 / n), size=N_BOOT) / n
        common = dict(dataset=ds, rho_bin_lower=lo_rho, rho_bin_upper_exclusive=10 * lo_rho,
                      rho_geomean=np.exp(np.log(rho[ix]).mean()), n_images=n, n_runs=10 * n,
                      low_n=n < 5)
        for method in methods:
            low, high = np.quantile(weights @ means[method][ix], [.025, .975])
            points.append(dict(common, method=method,
                               restricted_mean_queries_H1e5=means[method][ix].mean(),
                               ci_low=low if n >= 5 else '', ci_high=high if n >= 5 else '',
                               miss_rate_H1e5=misses[method][ix].mean(),
                               misses_at_H=round(misses[method][ix].sum() * 10),
                               ci_displayed=n >= 5 and method in SHOW_CI))
        for num, den in RATIOS:
            low, high = np.quantile((weights @ means[num][ix]) / (weights @ means[den][ix]), [.025, .975])
            ratios.append(dict(common, numerator_method=num, denominator_method=den,
                               ratio_of_restricted_means=means[num][ix].mean() / means[den][ix].mean(),
                               ci_low=low if n >= 5 else '', ci_high=high if n >= 5 else ''))
write_csv(DATA / 'source_data.csv', points)
write_csv(DATA / 'paired_cost_ratios.csv', ratios)
print('Figure 1:', len(points), 'points,', len(ratios), 'ratios.')
