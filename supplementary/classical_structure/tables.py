"""Supplementary Note 12: classical structure on UCI K = 1, 2, 3 and the hybrid attacker.

Inputs: data/uci_chains.csv         BBHT, Sparse-RS (S0), S1_walk, S2_uniform; 50 images
                                    x 10 seeds per K and method; T1 = first-hit queries
        data/uci_hybrid_chains.csv  hybrid attacker (SparseGAS), Sparse-RS and GAS-BBHT
Output: sparse_rs_vs_uniform.csv    G_b = (1 / geometric-mean rho_b) / mean recorded-hit cost
                                    of Sparse-RS, summarized over the occupied decade bins
        finite_budget_asr.csv       ASR at B = 100 and 1000 with 95% image-bootstrap intervals
                                    (4000 resamples, seed 20261006 + K, all seeds and methods
                                    of a resampled image kept)
        hybrid.csv                  recorded hits and recorded-hit mean cost in the sparsest
                                    UCI K = 3 bin, 1e-6 <= rho < 1e-5
"Recorded-hit" statistics average T1 over the seeds that hit, then over images.
"""
from pathlib import Path
from collections import defaultdict
import csv
import math

import numpy as np

OUT = Path(__file__).resolve().parent
METHODS = ['BBHT-only', 'Sparse-RS', 'S1_walk', 'S2_uniform']
DISPLAY = {'BBHT-only': 'BBHT', 'Sparse-RS': 'S0 (Sparse-RS)', 'S1_walk': 'S1', 'S2_uniform': 'S2'}


def read(name):
    with (OUT / 'data' / name).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def recorded_hit_mean(rows, images):
    """Mean over images (with at least one hit) of the mean T1 over hitting seeds."""
    per = []
    for i in images:
        t = [int(r['T1']) for r in rows if int(r['image_index']) == i and int(r['T1']) > 0]
        if t:
            per.append(np.mean(t))
    return float(np.mean(per)), sum(int(r['T1']) > 0 for r in rows if int(r['image_index']) in images)


chains = read('uci_chains.csv')
structure, asr = [], []
for K in (1, 2, 3):
    ds = f'UCI-Gray1-{K}pixel'
    rows = [r for r in chains if r['dataset'] == ds]
    rho = {int(r['image_index']): float(r['rho']) for r in rows}
    images = sorted(rho)
    assert len(images) == 50

    # G_b for Sparse-RS
    sr = [r for r in rows if r['label'] == 'Sparse-RS']
    bins = defaultdict(list)
    for i in images:
        bins[math.floor(math.log10(rho[i]))].append(i)
    G = {}
    for d, ids in bins.items():
        mean_cost, _ = recorded_hit_mean(sr, ids)
        G[d] = math.exp(-np.mean([math.log(rho[i]) for i in ids])) / mean_cost
    g = [G[d] for d in sorted(G)]
    structure.append(dict(K=K, occupied_bins=len(g), median_over_bins=round(float(np.median(g)), 1),
                          mean_over_bins=round(float(np.mean(g)), 1),
                          sparsest_bin=f'[1e{min(G)}, 1e{min(G) + 1})', sparsest_bin_G=round(G[min(G)], 1)))

    # finite-budget ASR, all runs in the denominator
    boot = np.random.default_rng(20261006 + K).integers(0, 50, size=(4000, 50))
    times = {}
    for m in METHODS:
        by = defaultdict(list)
        for r in rows:
            if r['label'] == m:
                by[int(r['image_index'])].append((int(r['seed']), int(r['T1'])))
        times[m] = np.array([[t for _, t in sorted(by[i])] for i in images])
        assert times[m].shape == (50, 10)
    for B in (100, 1000):
        row = dict(K=K, B=B)
        for m in METHODS:
            p = ((times[m] > 0) & (times[m] <= B)).mean(axis=1)
            lo, hi = np.quantile(p[boot].mean(axis=1), [.025, .975])
            row[DISPLAY[m]] = f'{100 * p.mean():.1f} [{100 * lo:.1f}, {100 * hi:.1f}]'
        asr.append(row)

hybrid = []
hy = [r for r in read('uci_hybrid_chains.csv')
      if r['dataset'] == 'UCI-Gray1-3pixel' and 1e-6 <= float(r['rho']) < 1e-5]
ids = sorted({int(r['image_index']) for r in hy})
for label, name in [('SparseGAS', 'hybrid'), ('Sparse-RS', 'Sparse-RS'), ('GAS-BBHT', 'GAS-BBHT')]:
    rr = [r for r in hy if r['label'] == label]
    cost, hits = recorded_hit_mean(rr, ids)
    hybrid.append(dict(method=name, images=len(ids), recorded_hits=f'{hits}/{len(rr)}',
                       recorded_hit_mean_cost=round(cost, 1)))

write('sparse_rs_vs_uniform.csv', structure)
asr.sort(key=lambda r: (r['B'], r['K']))   # ordered by B, then K
write('finite_budget_asr.csv', asr)
write('hybrid.csv', hybrid)
for table in (structure, asr, hybrid):
    for r in table:
        print(r)
