"""Figure 2 (headline advantage): statistics from the per-run first-hit records.

Input:  data/run_records.csv, one row per (setting, image, method, seed), T1 = first-hit
        query count (-1 = no hit).
Output: data/image_cost_ratios.csv, data/discovery_curves.csv, data/setting_summary.csv,
        data/budget_endpoints.csv.
"""
from pathlib import Path
from collections import defaultdict
import csv
import json
import math
import numpy as np

OUT = Path(__file__).resolve().parent
H = 100000
BOOT = 4000
SETTINGS = [
    ('UCI-Gray1-1pixel', 'UCI', 1, 7, 'UCI, K=1'),
    ('CIFAR10-RGB111-ResNet20-1pixel', 'CIFAR-10', 1, 13, 'CIFAR-10, K=1'),
    ('ImageNet-RGB111-ResNet50-1pixel', 'ImageNet', 1, 19, 'ImageNet, K=1'),
    ('UCI-Gray1-2pixel', 'UCI', 2, 14, 'UCI, K=2'),
    ('UCI-Gray1-3pixel', 'UCI', 3, 21, 'UCI, K=3'),
    ('CIFAR10-RGB111-2pixCorr-ResNet20-2pixel', 'CIFAR-10', 2, 23, 'CIFAR-10, K=2 (corr.)'),
]
META = {x[0]: dict(dataset=x[1], K=x[2], n=x[3], label=x[4]) for x in SETTINGS}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / 'data' / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)



rows = read(OUT / 'data/run_records.csv')
assert len(rows) == 6000
assert len({(r['setting'], r['image_index'], r['method'], r['seed']) for r in rows}) == 6000
groups = defaultdict(list)
for r in rows:
    groups[r['setting'], r['method'], int(r['image_index'])].append(r)
assert len(groups) == 600 and all(len(v) == 10 for v in groups.values())

budgets = sorted(set(np.geomspace(1, H, 160).round().astype(int).tolist() +
                     [10, 30, 100, 300, 1000, 3000, 10000, H]))
curves, points, summaries, endpoints, checks = [], [], [], [], []
for si, (ds, dataset, K, n, label) in enumerate(SETTINGS):
    ids = sorted({int(r['image_index']) for r in rows if r['setting'] == ds})
    assert len(ids) == 50
    arrays = {}
    rng = np.random.RandomState(20261014 + si)
    weights = rng.multinomial(50, np.full(50, 1 / 50), size=BOOT) / 50
    for method in ['BBHT-only', 'Sparse-RS']:
        rr = [sorted(groups[ds, method, i], key=lambda r: int(r['seed'])) for i in ids]
        times = np.array([[int(r['T1']) if int(r['T1']) > 0 else np.inf for r in rs] for rs in rr])
        costs = np.minimum(times, H).mean(axis=1)
        discovery = (times[:, :, None] <= np.array(budgets)[None, None, :]).mean(axis=1)
        assert np.all(np.diff(discovery, axis=1) >= 0)
        boot = weights @ discovery
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        arrays[method] = dict(times=times, costs=costs, discovery=discovery, bootstrap=boot)
        for bi, B in enumerate(budgets):
            curves.append(dict(setting=ds, dataset=dataset, K=K, method=method, budget=B,
                               success_probability=float(discovery[:, bi].mean()),
                               ci_low=float(lo[bi]), ci_high=float(hi[bi]), n_images=50, n_runs=500))
        checks.append(dict(setting=ds, method=method, n_images=50, n_runs=500,
                           misses_at_H=int(np.sum(times > H)), mean_restricted_cost=float(costs.mean())))
    q, c = arrays['BBHT-only'], arrays['Sparse-RS']
    ratios = c['costs'] / q['costs']
    for j, i in enumerate(ids):
        r = groups[ds, 'BBHT-only', i][0]
        points.append(dict(setting=ds, dataset=dataset, K=K, n=n, image_index=i,
                           rho=float(r['rho']), M_marked=int(r['M_marked']),
                           BBHT_mean_cost=float(q['costs'][j]), Sparse_RS_mean_cost=float(c['costs'][j]),
                           Sparse_RS_over_BBHT=float(ratios[j]), n_seeds_per_method=10,
                           Sparse_RS_misses_at_H=int(np.sum(c['times'][j] > H))))
    summaries.append(dict(setting=ds, dataset=dataset, K=K, n=n, n_images=50,
                          median_image_cost_ratio=float(np.median(ratios)),
                          images_ratio_above_one=int(np.sum(ratios > 1)),
                          images_ratio_equal_one=int(np.sum(ratios == 1)),
                          ratio_of_cohort_mean_costs=float(c['costs'].mean() / q['costs'].mean()),
                          BBHT_mean_cost=float(q['costs'].mean()), Sparse_RS_mean_cost=float(c['costs'].mean())))
    for B in [10, 30, 100, 300, 1000, 3000, 10000, H]:
        bi = budgets.index(B)
        diff = q['bootstrap'][:, bi] - c['bootstrap'][:, bi]
        lo, hi = np.quantile(diff, [.025, .975])
        endpoints.append(dict(setting=ds, dataset=dataset, K=K, budget=B,
                              BBHT_probability=float(q['discovery'][:, bi].mean()),
                              Sparse_RS_probability=float(c['discovery'][:, bi].mean()),
                              difference_pp=float((q['discovery'][:, bi].mean() - c['discovery'][:, bi].mean()) * 100),
                              difference_ci_low_pp=float(lo * 100), difference_ci_high_pp=float(hi * 100)))

write('image_cost_ratios.csv', points)
write('discovery_curves.csv', curves)
write('setting_summary.csv', summaries)
write('budget_endpoints.csv', endpoints)
unique_images = len({(r['dataset'], r['image_index']) for r in rows})
print(json.dumps(dict(image_setting_combinations=300, unique_dataset_image_ids=unique_images,
                     summaries=summaries, B100=[r for r in endpoints if r['budget'] == 100]), indent=2))
