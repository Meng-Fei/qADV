"""Supplementary Note 11: the three component-ablation tables.

Input:  data/chains_imagenet.csv, data/chains_cifar2pix.csv, one row per chain
        (scripts/extract_chain_metrics.py), 50 images x 10 seeds per method.
Output: first_hit_cost.csv   mean first-hit cost restricted to H = 1e5
        sampling_yield.csv   total yield within B = 1e4 queries, post-hit yield in W = 1e4
        zero_hit_runs.csv    runs without a first hit by B = 1e2, 1e3, 1e4
Means are over the 10 seeds of an image, then over the 50 images. Intervals: 4000
image-level bootstrap resamples (all seeds and all methods of a resampled image kept;
multinomial image weights, seed 20261004 + setting index), percentile 95%.
"""
from pathlib import Path
import csv

import numpy as np

OUT = Path(__file__).resolve().parent
H, N_BOOT, SEED = 100_000, 4000, 20261004
SETTINGS = [('imagenet', 'ImageNet (K=1)'), ('cifar2pix', 'CIFAR-10 (K=2)')]
METHODS = [('BBHT-only', 'BBHT'), ('GAS-BBHT', 'GAS-BBHT'),
           ('GAS-BBHT-NoFloor', 'GAS-BBHT without floor-capping'),
           ('vanilla_Grover', 'Vanilla Grover'), ('GAS-Count', 'GAS + Counting'),
           ('Sparse-RS', 'Sparse-RS')]
YIELD_METHODS = METHODS[:3]


def read(name):
    with (OUT / 'data' / name).open() as f:
        return list(csv.DictReader(f))


def per_image(rows, label, value):
    """(50, 10) array of value(row), images in ascending order, seeds in ascending order."""
    by = {}
    for r in rows:
        if r['label'] == label:
            by.setdefault(int(r['image_index']), []).append((int(r['seed']), value(r)))
    images = sorted(by)
    assert len(images) == 50 and all(len(by[i]) == 10 for i in images)
    return np.array([[v for _, v in sorted(by[i])] for i in images], dtype=float)


def estimate(matrix, weights):
    means = matrix.mean(axis=1)
    lo, hi = np.quantile(weights @ means, [.025, .975])
    return means.mean(), lo, hi


def write(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


first_hit, yields, zero_hit = [], [], []
for k, (name, title) in enumerate(SETTINGS):
    rows = read(f'chains_{name}.csv')
    weights = np.random.default_rng(SEED + k).multinomial(50, np.full(50, 1 / 50), size=N_BOOT) / 50
    for label, display in METHODS:
        t1 = per_image(rows, label, lambda r: int(r['T1']))
        cost = np.where((t1 > 0) & (t1 <= H), t1, H)
        mean, lo, hi = estimate(cost, weights)
        first_hit.append(dict(setting=title, method=display, mean=round(mean, 1),
                              ci_low=round(lo, 1), ci_high=round(hi, 1)))
        zero_hit.append(dict(setting=title, method=display,
                             **{f'B={b}': f'{int(((t1 <= 0) | (t1 > b)).sum())}/500'
                                for b in (100, 1000, 10000)}))
    for column, kind in [('n_distinct_T10000', 'total, B=1e4'),
                         ('n_post_distinct_T10000', 'post-hit, W=1e4')]:
        for label, display in YIELD_METHODS:
            mean, lo, hi = estimate(per_image(rows, label, lambda r: int(r[column])), weights)
            yields.append(dict(setting=title, yield_=kind, method=display, mean=round(mean, 1),
                               ci_low=round(lo, 1), ci_high=round(hi, 1)))

write('first_hit_cost.csv', first_hit)
write('sampling_yield.csv', [{('yield' if k == 'yield_' else k): v for k, v in r.items()} for r in yields])
write('zero_hit_runs.csv', zero_hit)
for r in first_hit:
    print(f"{r['setting']:16s} {r['method']:32s} {r['mean']:>9} [{r['ci_low']}, {r['ci_high']}]")
