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
| Vanilla Grover with quantum counting | `src/qADV/src/samplers/vanilla_grover_sampler.jl` |
| GAS-BBHT | `src/qADV/src/samplers/gas_bbht_sampler.jl` |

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
landscape_gen/
  ez_landscape.py        enumerate E(z) for one classifier and image → HDF5
  cnn_loaders.py         CIFAR-10 / Tiny ImageNet / ImageNet classifiers
  mlp_grayscale.py       UCI digits / USPS MLP classifiers
  train_grayscale_mlp.py training of the two MLPs
plotting/
  aggregate_first_hit.py, aggregate_post_hit.py   chain CSVs → per-image tables
  plot_AF_scatter_singlepix.py                    sequential-attack comparison
  plot_2pixel_amortization.py                     long-budget two-pixel figure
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
    --methods SparseRS,GASBBHT,VanillaGrover
```

Options: `--noise-p-eq 0,1e-3,5e-3,1e-2` (symmetric depolarizing noise on the
search register; Sparse-RS runs only at p = 0), `--n-distinct-hits 2` (stop a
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

## License

MIT, see `LICENSE`.
