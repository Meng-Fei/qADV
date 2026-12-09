# Closed-loop adversarial training on CIFAR-10

This directory reproduces the two-panel figure and the closed-loop statistics for BBHT, Sparse-RS and vanilla Grover at 100, 200, 400 and 1,000 queries per source image. The five repeats use training seeds 2026–2030. At 100 queries vanilla Grover yields no training examples. Its five models at this budget also supply the clean-only reference line. The other reference line uses the single pretrained classifier.

## Rebuild the figure and tables

From this directory, in a Python 3.11 environment, run

```sh
python -m pip install numpy==2.4.6 matplotlib==3.11.2
python verify_results.py --output-dir reproduced/tables
python plot_closed_loop.py --data reproduced/tables/figure_closed_loop_data.json --output-dir reproduced
```

The figure is `reproduced/figure_closed_loop_three_methods_zero_marked.pdf`. The plotting script also writes a PNG. The first command after installation calculates each repeat from its observed training samples and recorded per-image evaluation. It reads the included JSON only at the end to check the result. To draw the figure directly from the supplied JSON, run `python plot_closed_loop.py`.

The output directory for the tables contains the 60 individual results, the 72 method–budget–metric summaries, the paired accuracy differences and the pretrained base results. Method intervals use the five repeat values. Intervals on differences use the five matched differences. Both are pointwise two-sided 95% Student t intervals with four degrees of freedom. The 9,900 held-out images and their 400 random RGB111 substitutions per image are fixed across models.

| Included inputs | Contents |
| --- | --- |
| `inputs/training_pools.csv.gz` | The ordered training examples observed across 50 CIFAR-10 sources. Within each method and repeat, select `first_query <= T` to recover the training set at budget T. |
| `inputs/pool_sources.csv` | Digests of the ordered normalized training images and labels of each of the 60 sets, including the clean anchors. |
| `evidence/outcomes.npz` | Evaluation splits, clean labels and predictions, and first-failure indices for the 400 fixed trials. An index of −2 marks an incorrect clean prediction, −1 means all trials passed, and 0–399 gives the first failed trial. The base has no in-sample readout (−3). |
| `evidence/models.csv` | Checkpoint hashes, training repeat and training seed for the base and the 60 fine-tuned models. The five clean-only models are counted once. |

## Re-evaluate or train a model

Run these commands from this directory of the repository checkout. The replay uses the RGB111 decoder and the CIFAR-10 normalization constants in `landscape_gen/encoding.py`, the same code that generated the oracle landscapes. It adds the fixed pools, repeat pairing, ordered-input checks, and the fixed evaluation protocol.

The training environment used Python 3.11.15, NumPy 2.4.6, PyTorch 2.11.0, torchvision 0.26.0 and native Apple MPS. CPU replay is available. Backend arithmetic and serialization can affect newly trained weights and predictions.

Place the following three public inputs in an external directory. The example uses `$HOME/closed-loop-assets`.

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0
ASSETS="$HOME/closed-loop-assets"
mkdir -p "$ASSETS"
python -c 'import sys; from torchvision.datasets import CIFAR10; CIFAR10(sys.argv[1], train=True, download=True)' "$ASSETS"
curl -fL https://raw.githubusercontent.com/chenyaofo/pytorch-cifar-models/master/pytorch_cifar_models/resnet.py -o "$ASSETS/resnet.py"
curl -fL https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt -o "$ASSETS/base.pt"
```

Torchvision checks the extracted CIFAR-10 batches. The published Python tarball has MD5 `c58f30108f718f92721af3b95e74349a`. The replay checks the ResNet source against SHA-256 `885b8fd2ccfb8ee27c02d3a382e2951622fdcbc2af2bbca375aaf71d40f5f246` and requires base checkpoint SHA-256 `4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8` for training. If upstream changes the source file, the original Git blob is `c8aa4417638130a5c3d7d2ef6963ad8326f92528`; running `git cat-file blob c8aa4417638130a5c3d7d2ef6963ad8326f92528` in a full upstream checkout emits the pinned source. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [ResNet-20 source and pretrained weights](https://github.com/chenyaofo/pytorch-cifar-models)

Train a fresh checkpoint for one cell and evaluate it as follows. Use a new output path for each run. The default evaluation covers the 5,000 clean images, the 50 source images and all 9,900 held-out images.

```sh
python replay.py train --method BBHT --budget 100 --repeat 1 \
  --cifar-root "$ASSETS" --resnet-source "$ASSETS/resnet.py" --checkpoint "$ASSETS/base.pt" \
  --device cpu --output reproduced/models/bbht/T100/repeat1.pt
python replay.py evaluate \
  --cifar-root "$ASSETS" --resnet-source "$ASSETS/resnet.py" \
  --checkpoint reproduced/models/bbht/T100/repeat1.pt --device cpu \
  --output reproduced/evaluations/bbht/T100/repeat1.json
```

`--method` accepts `BBHT`, `Sparse-RS` and `"Vanilla Grover"`, `--budget` accepts 100, 200, 400 and 1000, and `--repeat` accepts 1–5. Use `--device mps` on a Mac with native MPS to select the original backend. Training checks the complete normalized input and label hashes before the first optimization step. Each repeat has 25,000 sorted clean anchors, five epochs and batch size 256. Both models with data and clean-only models use the same training procedure.

<details>
<summary>Run all 60 training cells, evaluate them and plot the new measurements</summary>

Run the following shell block from this directory after setting `ASSETS` as above. Use a fresh `RUN` directory for each independent experiment. A second invocation with the same directory skips completed files. Each held-out evaluation covers 9,900 images and up to 400 perturbations per image.

```sh
(
  set -eu
  RUN=reproduced/full
  DEVICE=cpu
  run_replay() {
    python replay.py "$@" --cifar-root "$ASSETS" --resnet-source "$ASSETS/resnet.py" --device "$DEVICE"
  }
  if [ ! -f "$RUN/evaluations/base.json" ]; then
    run_replay evaluate --checkpoint "$ASSETS/base.pt" --metrics clean held_out --output "$RUN/evaluations/base.json"
  fi
  for method in BBHT Sparse-RS "Vanilla Grover"; do
    case "$method" in
      BBHT) slug=bbht ;;
      Sparse-RS) slug=sparse_rs ;;
      "Vanilla Grover") slug=vanilla_grover ;;
    esac
    for budget in 100 200 400 1000; do
      for repeat in 1 2 3 4 5; do
        cell="$slug/T$budget/repeat$repeat"
        model="$RUN/models/$cell.pt"
        result="$RUN/evaluations/$cell.json"
        if [ ! -f "$model" ]; then
          run_replay train --method "$method" --budget "$budget" --repeat "$repeat" --checkpoint "$ASSETS/base.pt" --output "$model"
        fi
        if [ ! -f "$result" ]; then
          run_replay evaluate --checkpoint "$model" --output "$result"
        fi
      done
    done
  done
  python verify_results.py --evaluations "$RUN/evaluations" --output-dir "$RUN/tables"
  python plot_closed_loop.py --data "$RUN/tables/figure_closed_loop_data.json" --output-dir "$RUN/figure"
)
```

The statistics script reads each full evaluation, verifies the split IDs, checkpoint assignment and repeat, and recalculates accuracy from the individual outcomes. The resulting figure carries the provenance of the new evaluations. A shortened held-out diagnostic cannot be used as a full evaluation.

</details>
