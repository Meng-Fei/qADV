#!/usr/bin/env python3
"""Per-chain metrics from the chain CSVs written by run_attack_benchmark.jl.

One output row per chain:
  T1, T2              cum_oracle_total at the first hit and at the first hit on a
                      different z (-1 if none); a hit is a row with is_solution = true
  n_distinct_T<B>     distinct z with is_solution = true and cum_oracle_total <= B
                      (total yield within B queries from the start of the chain)
  n_post_distinct_T<B> distinct z hit in [T1, T1 + B], excluding the first hit
                      (post-hit yield; -1 if the chain has no hit)
for B in 10^2, 10^3, 10^4, plus the density rho, marked count M and the number of
exact-zero energies of the image, read from its landscape file.

Usage:
  python scripts/extract_chain_metrics.py --results results/ImageNet-RGB111-ResNet50-1pixel \
      --landscapes landscapes/ImageNet-RGB111-ResNet50-1pixel --out chains.csv
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

CHUNK = 200_000
BUDGETS = (100, 1_000, 10_000)
# chain_history_<label>[_p<rate>]_seed<seed>.csv
CHAIN_RE = re.compile(r"^chain_history_(?P<label>.+?)(?:_p(?P<p>[0-9.eE+-]+))?_seed(?P<seed>\d+)\.csv$")
CELL_RE = re.compile(r"img(\d+)$")


def _truthy(s):
    if s.dtype == bool:
        return s
    if s.dtype == object:
        return s.astype(str).str.strip().str.lower().isin(("true", "1", "t"))
    return s.astype(bool)


def scan_chain(path):
    m = CHAIN_RE.match(Path(path).name)
    T1 = T2 = -1
    z1 = None
    distinct = {b: set() for b in BUDGETS}
    post = {b: set() for b in BUDGETS}
    for chunk in pd.read_csv(path, usecols=["z", "is_solution", "cum_oracle_total"],
                             chunksize=CHUNK):
        z = chunk["z"].to_numpy()
        sol = _truthy(chunk["is_solution"]).to_numpy()
        tot = chunk["cum_oracle_total"].to_numpy()
        for b in BUDGETS:
            sb = sol & (tot <= b)
            if sb.any():
                distinct[b].update(int(v) for v in z[sb])
        for i in np.nonzero(sol)[0]:
            if T1 < 0:
                T1, z1 = int(tot[i]), int(z[i])
            elif T2 < 0 and int(z[i]) != z1:
                T2 = int(tot[i])
        # After the hit detection above: the chunk holding the first hit counts too.
        if T1 >= 0:
            for b in BUDGETS:
                pb = sol & (tot >= T1) & (tot <= T1 + b)
                if pb.any():
                    post[b].update(int(v) for v in z[pb])
    row = dict(label=m["label"], p=float(m["p"]) if m["p"] else 0.0, seed=int(m["seed"]),
               T1=T1, T2=T2)
    for b in BUDGETS:
        row[f"n_distinct_T{b}"] = len(distinct[b])
        row[f"n_post_distinct_T{b}"] = max(0, len(post[b]) - 1) if T1 >= 0 else -1
    return row


def landscape_meta(directory):
    out = {}
    for h5 in sorted(Path(directory).glob("img*.h5")):
        with h5py.File(h5, "r") as f:
            a = dict(f["metadata"].attrs)
            ez = f["Ez"][:]
        out[int(a["image_index"])] = (float(a["rho"]), int(a["n_solutions"]),
                                      int(np.count_nonzero(ez == 0.0)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, help="output directory of run_attack_benchmark.jl")
    ap.add_argument("--landscapes", required=True, help="landscape directory of the same setting")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    meta = landscape_meta(args.landscapes)
    tasks = []
    for cell in sorted((Path(args.results) / "cells").iterdir()):
        for f in sorted((cell / "raw").glob("chain_history_*_seed*.csv")):
            if CHAIN_RE.match(f.name):
                tasks.append((cell.name, str(f)))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(scan_chain, [f for _, f in tasks], chunksize=8))
    for (cell, _), row in zip(tasks, rows):
        image = int(CELL_RE.search(cell).group(1))
        dataset = cell[:CELL_RE.search(cell).start()].rstrip("_")
        rho, M, zeros = meta.get(image, (float("nan"), -1, -1))
        row.update(dataset=dataset, image_index=image, rho=rho, M_marked=M, n_zero_energy=zeros)
    cols = ["dataset", "image_index", "rho", "M_marked", "n_zero_energy", "label", "p", "seed",
            "T1", "T2"] + [f"n_distinct_T{b}" for b in BUDGETS] + [f"n_post_distinct_T{b}" for b in BUDGETS]
    df = pd.DataFrame(rows)[cols].sort_values(["dataset", "image_index", "label", "p", "seed"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} chains -> {args.out}")


if __name__ == "__main__":
    main()
