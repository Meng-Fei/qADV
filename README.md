# qADV: oracle-query simulations of quantum black-box adversarial attacks

Code for *"On the Quantum Advantage in Black-Box Adversarial Attacks"*.

A sparse (L0) black-box attack on an image classifier is cast as search over
an encoded perturbation space `z ∈ {0,1}^n`. For each image, every
perturbation is enumerated once and its classifier margin `E(z)` is stored
(the *energy landscape*; `E(z) < 0` means the attack succeeds). The attackers
are then simulated on this landscape, and every query to `E` is counted.

| Method | Implementation |
|---|---|
| Sparse-RS (classical) | `src/qADV/src/samplers/sparse_rs_sampler.jl`, chain in `scripts/chain_runners.jl` |
| S1 (local walk), S2 (uniform sampling) | the Sparse-RS chain with every proposal accepted (`SparseRS_Walk`) or with uniform proposals (`Uniform`) |
| BruSLe, one-pixel DE (classical, ImageNet) | `scripts/run_classical_baselines.py` |
| Vanilla Grover with quantum counting | `src/qADV/src/samplers/vanilla_grover_sampler.jl` |
| GAS-BBHT | `src/qADV/src/samplers/gas_bbht_sampler.jl` |
| BBHT (main method of the paper) | the GAS-BBHT sampler with the threshold fixed at 0 (`BBHTOnly` in `scripts/chain_runners.jl`) |

## Layout

```
src/qADV/                Julia package
  src/quantum_core/      closed-form and state-vector Grover, GAS with the
                         BBHT schedule, quantum counting, Pauli noise,
                         C backend (c_grover/)
  src/samplers/          Sparse-RS, Vanilla Grover, GAS-BBHT
scripts/
  chain_runners.jl       one chain per (landscape, method, seed) → CSV
  run_attack_benchmark.jl  driver: directory of landscapes → chain CSVs
  extract_chain_metrics.py chain CSVs → one row per chain (T1, T2, yields)
  run_classical_baselines.py  BruSLe and one-pixel DE on the ImageNet landscapes
  run_hybrid_sparse_bbht.jl   hybrid attacker: Sparse-RS outer loop, local BBHT
landscape_gen/
  ez_landscape.py        enumerate E(z) for one classifier and image → HDF5
  cnn_loaders.py         CIFAR-10 / Tiny ImageNet / ImageNet classifiers
  mlp_grayscale.py       UCI digits / USPS MLP classifiers
  train_grayscale_mlp.py training of the two MLPs
  encoding.py            bit layout of z (Morton position, Gray-coded colour)
plotting/
  aggregate_first_hit.py, aggregate_post_hit.py   chain CSVs → per-image tables
  plot_AF_scatter_singlepix.py                    sequential-attack comparison
  plot_2pixel_amortization.py                     long-budget two-pixel figure
figures/                 Figures 1–3 and the noise-component figure:
  <figure>/data/         per-run first-hit records used in the paper
  <figure>/prepare.py    records → plotted tables (data/*.csv)
  <figure>/draw.py       tables → figure
closed_loop/             closed-loop adversarial training on CIFAR-10
                         (see closed_loop/README.md)
supplementary/
  component_ablation/    Supplementary Note 11: data/ (per-chain rows) + tables.py
  classical_structure/   Supplementary Note 12: data/ (per-chain rows) + tables.py
```

## Setup

Julia ≥ 1.9 and a C compiler with OpenMP (the C backend is only needed for
the noisy, state-vector simulations):

```bash
make -C src/qADV/src/quantum_core/c_grover
julia --project=. -e 'using Pkg; Pkg.develop(path="src/qADV"); Pkg.instantiate()'
```

Python ≥ 3.10:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Energy landscapes

```bash
python landscape_gen/ez_landscape.py --dataset cifar10_rgb111 --model ResNet20 --n-images 50
```

Datasets: `uci_gray1` (K = 1, 2, 3 via `--pixel-count`), `usps_gray1`,
`cifar10_rgb111`, `cifar10_2pix_corr_rgb111`, `tinyimagenet_rgb111`,
`imagenet_rgb111`. Classifiers (`--model`): `ResNet20` and `WRN28-10-Adv`
(adversarially trained, Wang et al. 2023) for CIFAR-10; `ResNet50`
(transfer-trained) for Tiny ImageNet; `ResNet50`, `ResNet50-Adv`
(adversarially trained, Salman et al. 2020) and `ViT-B16` for ImageNet; the
MLPs for UCI and USPS. Pretrained models are downloaded on first use; the
UCI/USPS MLP checkpoints are read from `models/` and the Tiny ImageNet
ResNet-50 checkpoint from `models/resnet50_tin200_best.pt` (or
`QADV_MODELS_DIR`).

Each landscape is written to `landscapes/<setting>/img<idx>.h5` with the
dataset `Ez` (length 2^n) and the encoding metadata.

## 2. Attack chains

```bash
julia -t 8 --project=. scripts/run_attack_benchmark.jl \
    --landscape-dir landscapes/CIFAR10-RGB111-ResNet20-1pixel \
    --output-dir    results/CIFAR10-RGB111-ResNet20-1pixel \
    --t-max 10000 --n-seeds 10 \
    --methods BBHTOnly,SparseRS,GASBBHT,VanillaGrover
```

Methods: `BBHTOnly`, `GASBBHT`, `VanillaGrover`, `SparseRS`; the component-
ablation variants `GASBBHT_NoFloor`, `GASCount`; the classical controls
`SparseRS_Walk` (S1), `Uniform` (S2).

Options: `--noise-p-eq 0,1e-3,5e-3,1e-2` (symmetric depolarizing noise on the
search register; the classical methods run only at p = 0), `--n-distinct-hits 2` (stop a
chain at its second distinct hit), `--p-init` (Sparse-RS, default 0.3).

Each chain is written to
`results/<setting>/cells/<dataset>_img<idx>/raw/chain_history_<method>[_p<rate>]_seed<n>.csv`:

```
seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total
```

Marked states: noiseless GAS-BBHT and BBHT rounds mark states with
`E(z) < τ`. Noisy rounds (`--noise-p-eq` > 0) run on the state-vector
backend, which marks `E(z) ≤ τ`; with `τ = 0` this also marks states whose
margin is exactly zero. Vanilla Grover marks `E(z) ≤ 0` in both cases. A hit
is recorded in the chain CSV when `E(z) ≤ 0`.

Query accounting: every call to the phase oracle and every evaluation of
`E(z)` costs one query. `cum_oracle_counting` is the quantum-counting cost of
Vanilla Grover (paid once per chain); `cum_oracle_grover` counts Grover
iterations; `cum_oracle_classical` counts evaluations of `E(z)` (one per
measured candidate, one per Sparse-RS proposal).

## 3. Figures

The scripts read the chain CSVs under `QADV_RESULTS_ROOT` (default
`results/`) and the density `rho` of each image from the metadata of its
landscape file under `QADV_LANDSCAPES` (default `landscapes/`); outputs go to
`QADV_PLOT_OUT` (default `plots_output/`).

```bash
python plotting/aggregate_first_hit.py
python plotting/aggregate_post_hit.py
python plotting/plot_AF_scatter_singlepix.py
QADV_RESULTS_ROOT=<results of the T = 1e5 two-pixel runs> python plotting/plot_2pixel_amortization.py
```

### Figures of the paper

| Figure | Commands |
|---|---|
| 1, density scaling | `cd figures/fig1_density_scaling && python prepare.py && python draw.py` |
| 2, headline advantage | `cd figures/fig2_headline_advantage && python prepare.py && python draw.py` |
| 3, NISQ resilience | `cd figures/fig3_nisq_resilience && python prepare.py && python draw.py` |
| 4, closed loop | `cd closed_loop && python verify_results.py --output-dir reproduced/tables && python plot_closed_loop.py --data reproduced/tables/figure_closed_loop_data.json --output-dir reproduced` |
| Supplementary, noise components | after Figure 3: `cd figures/supp_noise_components && python draw.py` |
| Supplementary, sequential attacks | `plotting/plot_AF_scatter_singlepix.py` (above) |
| Supplementary, two-pixel amortization | `plotting/plot_2pixel_amortization.py` (above) |

In `figures/`, `prepare.py` rewrites the tables in `data/` from the per-run
records there; rerunning it leaves them unchanged. A record's `T1` is the
oracle-query count at the first hit (`-1`: no hit). Costs are restricted to
`H = 10^5`: a run without a hit by `H` contributes `H`. The noisy runs of
Figure 3 correspond to

```bash
julia -t 8 --project=. scripts/run_attack_benchmark.jl \
    --landscape-dir landscapes/<setting> --output-dir results/<setting> \
    --t-max 100000 --n-seeds 10 --methods BBHTOnly,VanillaGrover,GASBBHT \
    --noise-p-eq 0,1e-3,5e-3,1e-2
```

with Sparse-RS at `p = 0`, on `CIFAR10-RGB111-WRN28-10-Adv-1pixel`,
`Tiny-RGB111-ResNet50-1pixel` and `ImageNet-RGB111-ResNet50-Adv-1pixel`.
The runs without a hit by `H` (Supplementary Table on censoring) are `runs -
hits_by_H` in `figures/fig3_nisq_resilience/data/setting_summary.csv`.

### Supplementary tables

| Supplementary Note | Commands |
|---|---|
| 3, closed loop (four tables) | `closed_loop/verify_results.py --output-dir ...` writes them (see `closed_loop/README.md`) |
| 11, component ablation (three tables) | `cd supplementary/component_ablation && python tables.py` |
| 12, classical structure, finite-budget ASR, hybrid attacker | `cd supplementary/classical_structure && python tables.py` |
| 14, runs without a hit by `H` | `figures/fig3_nisq_resilience/data/setting_summary.csv` |

### From chain CSVs to the per-run records

The per-run records in `figures/*/data` and `supplementary/*/data` hold the
first hits of chains run with the scripts above; `T1` and the yields are the
columns written by

```bash
python scripts/extract_chain_metrics.py --results results/<setting> \
    --landscapes landscapes/<setting> --out chains.csv
```

(`T1` of BruSLe and one-pixel DE is in the `summary.csv` written by
`run_classical_baselines.py`). The settings and methods are

| Records | Setting | Methods |
|---|---|---|
| Figure 1, Supplementary Note 11 | `ImageNet-RGB111-ResNet50-1pixel`, `CIFAR10-RGB111-2pixCorr-ResNet20-2pixel` | BBHTOnly, GASBBHT, GASBBHT_NoFloor, GASCount, VanillaGrover, SparseRS, Uniform; BruSLe and one-pixel DE on ImageNet |
| Figure 2 | the two above, `UCI-Gray1-{1,2,3}pixel`, `CIFAR10-RGB111-ResNet20-1pixel` | BBHTOnly, SparseRS |
| Figure 3, noise components | `CIFAR10-RGB111-WRN28-10-Adv-1pixel`, `Tiny-RGB111-ResNet50-1pixel`, `ImageNet-RGB111-ResNet50-Adv-1pixel` | BBHTOnly, GASBBHT, VanillaGrover at four noise levels; SparseRS |
| Supplementary Note 12 | `UCI-Gray1-{1,2,3}pixel` | BBHTOnly, SparseRS, SparseRS_Walk, Uniform; GASBBHT and the hybrid attacker |

All use 10 seeds per image. Run length `--t-max`: 10^5, except 10^6 for
BruSLe, one-pixel DE, the Sparse-RS rows of Note 11 and the hybrid-attacker
comparison of Note 12. Costs restricted to `H = 10^5` do not depend on it;
the recorded-hit statistics of the hybrid comparison use the full 10^6.

## License

MIT, see `LICENSE`.
