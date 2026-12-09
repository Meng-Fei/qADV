"""Rebuild the closed-loop figure data and paper statistics from fixed pools and per-image outcomes."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from pools import load_pool


HERE = Path(__file__).resolve().parent
BUDGETS = (100, 200, 400, 1000)
METHODS = ("BBHT", "Sparse-RS", "Vanilla Grover")
BASE = "Pretrained base"
METRICS = ("n_adv", "source_coverage", "updates", "held_out_accuracy_pct",
           "clean_accuracy_pct", "in_sample_accuracy_pct")
T975_DF4 = 2.7764451051977934
ARCHIVED_SUMMARY_SHA256 = "fb90c617a4dfc485ac48e6ddda56a23621a84d7f6584230284b5e020629af038"
DESCRIPTION = (
    "CIFAR-10 closed-loop figure. n_adv counts distinct training examples summed across 50 sources. "
    "Accuracy is a percentage on 9,900 held-out images with 400 fixed RGB111 single-pixel substitutions "
    "each. The order of values is paired repeat 1 through 5. Intervals are pointwise 95% Student t "
    "intervals with 4 degrees of freedom. The BBHT-only key is labeled BBHT."
)
EVIDENCE_SHA256 = {
    "outcomes.npz": "992fb1d7f0b9f4fb85859eb882ed2b5624c6be9fde4c7695d260810e04eb003e",
    "models.csv": "a30a652266bdde6ef3cc220aca9dd96bb88bc68a85c8e00f97c94ef5759d1542",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evaluation_accuracies(directory, info, data, archived_hashes, seen_hashes, input_hashes):
    method = info["method"]
    if method == BASE:
        filename = Path("base.json")
        cell = None
    else:
        slug = {"BBHT": "bbht", "Sparse-RS": "sparse_rs", "Vanilla Grover": "vanilla_grover"}[method]
        cell = {"method": method, "budget": int(info["budget"]), "repeat": int(info["repeat"])}
        filename = Path(slug, f"T{cell['budget']}", f"repeat{cell['repeat']}.json")
    raw = (directory / filename).read_bytes()
    result = json.loads(raw)
    checkpoint = result["checkpoint_sha256"]
    require(isinstance(checkpoint, str) and len(checkpoint) == 64
            and all(c in "0123456789abcdef" for c in checkpoint), f"{filename}: invalid checkpoint hash")
    require(checkpoint not in seen_hashes, f"{filename}: reused checkpoint")
    if method == BASE or checkpoint in archived_hashes:
        require(checkpoint == info["checkpoint_sha256"], f"{filename}: wrong archived checkpoint")
    else:
        require(result.get("training_cell") == cell, f"{filename}: wrong or missing training cell")
    seen_hashes.add(checkpoint)
    input_hashes[filename.as_posix()] = hashlib.sha256(raw).hexdigest()

    percentages = {}
    for split in ("held_out", "clean", "in_sample"):
        if method == BASE and split == "in_sample" and split not in result:
            continue
        r = result[split]
        ids = data[split + "_ids"]
        require(r["n"] == len(ids) and "subset_image_ids" not in r, f"{filename}: incomplete {split}")
        np.testing.assert_array_equal(r["image_ids"], ids, err_msg=f"{filename}: {split} image IDs")
        clean = split == "clean"
        values = np.asarray(r["predictions" if clean else "first_trials"])
        lo, hi = (0, 9) if clean else (-2, 399)
        require(values.shape == ids.shape and values.dtype.kind in "iu"
                and np.all((values >= lo) & (values <= hi)), f"{filename}: invalid {split} outcomes")
        correct = values == (data["clean_labels"] if clean else -1)
        require(int(correct.sum()) == r["correct"], f"{filename}: incorrect {split} count")
        percentages[split + "_accuracy_pct"] = 100 * float(np.mean(correct))
    return percentages


def load_records(evaluations=None):
    folder = HERE / "evidence"
    for name, sha in EVIDENCE_SHA256.items():
        payload = (folder / name).read_bytes()
        if name == "models.csv":
            # Git may check out this text manifest with CRLF on Windows.
            payload = payload.replace(b"\r\n", b"\n")
        require(hashlib.sha256(payload).hexdigest() == sha, f"Evidence changed: {name}")
    with (folder / "models.csv").open(newline="", encoding="utf-8") as stream:
        models = list(csv.DictReader(stream))
    with np.load(folder / "outcomes.npz", allow_pickle=False) as packed:
        data = {name: packed[name] for name in packed.files
                if evaluations is None or name.endswith("_ids") or name == "clean_labels"}
    require([int(r["row"]) for r in models] == list(range(61)), "Missing or reordered model records")
    require(len({r["checkpoint_sha256"] for r in models}) == 61, "Duplicate checkpoint")
    for split, count in (("in_sample", 50), ("held_out", 9900), ("clean", 5000)):
        ids = data[split + "_ids"]
        require(ids.shape == (count,) and ids.max() < 10000 and np.all(ids[1:] > ids[:-1]),
                f"Invalid CIFAR-10 IDs: {split}")
    require(not np.intersect1d(data["held_out_ids"], data["in_sample_ids"]).size, "Source/held-out overlap")
    if evaluations is None:
        for split, size in (("held_out", 9900), ("in_sample", 50)):
            trials = data[split + "_trials"]
            require(trials.shape == (61, size), f"Wrong outcome matrix shape: {split}")
            if split == "in_sample":
                require(np.all(trials[0] == -3), "Base in-sample result should be missing")
                trials = trials[1:]
            require(np.all((trials >= -2) & (trials < 400)), f"Invalid first-trial index: {split}")
        require(data["clean_predictions"].shape == (61, 5000) and data["clean_labels"].shape == (5000,)
                and data["clean_predictions"].max() < 10 and data["clean_labels"].max() < 10,
                "Invalid clean prediction/label arrays")

    records = {}
    archived_hashes = {m["checkpoint_sha256"] for m in models}
    seen_hashes = set()
    input_hashes = {}
    for index, info in enumerate(models):
        if evaluations is not None:
            accuracy = evaluation_accuracies(evaluations, info, data, archived_hashes, seen_hashes, input_hashes)
        else:
            accuracy = {
                "held_out_accuracy_pct": 100 * float(np.mean(data["held_out_trials"][index] == -1)),
                "clean_accuracy_pct": 100 * float(np.mean(data["clean_predictions"][index] == data["clean_labels"])),
            }
            if index:
                accuracy["in_sample_accuracy_pct"] = 100 * float(np.mean(data["in_sample_trials"][index] == -1))
        if index == 0:
            require(info["method"] == BASE, "Missing pretrained base")
            base = {k: accuracy[k] for k in ("held_out_accuracy_pct", "clean_accuracy_pct")}
            continue
        method, budget, repeat = info["method"], int(info["budget"]), int(info["repeat"])
        sources, codes = load_pool(method, budget, repeat)
        n_adv = len(codes)
        require(len(sources) == n_adv and int(info["training_seed"]) == 2025 + repeat,
                "Pool size or pairing mismatch")
        require((n_adv == 0) == (method == "Vanilla Grover" and budget == 100),
                "Unexpected clean-only assignment")
        records[method, budget, repeat] = {
            "n_adv": n_adv, "source_coverage": len(set(sources)),
            "updates": 5 * math.ceil((25000 + n_adv) / 256),
            **accuracy,
        }
    require(set(records) == {(m, b, r) for m in METHODS for b in BUDGETS for r in range(1, 6)},
            "Incomplete method, budget or paired repeats")
    return records, base, input_hashes


def stats(values):
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = T975_DF4 * sd / math.sqrt(5)
    return {"n": 5, "mean": mean, "sd": sd, "ci_low": mean-half, "ci_high": mean+half, "values": x.tolist()}


def generate(records, base):
    estimates = {}
    group_rows = []
    for method in METHODS:
        key = "BBHT-only" if method == "BBHT" else method
        estimates[key] = {}
        for budget in BUDGETS:
            plot_metrics = {}
            for metric in METRICS:
                result = stats([records[method, budget, r][metric] for r in range(1, 6)])
                group_rows.append({"method": method, "budget": budget, "metric": metric,
                                   **{k: v for k, v in result.items() if k != "values"}})
                if metric in ("n_adv", "held_out_accuracy_pct"):
                    plot_metrics[metric] = {k: v for k, v in result.items() if k != "sd"}
            estimates[key][str(budget)] = plot_metrics

    paired_rows = []
    for first, second in (("BBHT", "Sparse-RS"), ("Vanilla Grover", "BBHT"), ("Vanilla Grover", "Sparse-RS")):
        for budget in BUDGETS:
            for metric in METRICS[3:]:
                result = stats([records[first, budget, r][metric] - records[second, budget, r][metric]
                                for r in range(1, 6)])
                paired_rows.append({"comparison": f"{first} minus {second}", "budget": budget,
                                    "metric": metric, "unit": "percentage points",
                                    **{k: v for k, v in result.items() if k != "values"}})
    figure = {
        "description": DESCRIPTION, "source_summary_sha256": ARCHIVED_SUMMARY_SHA256,
        "budgets": list(BUDGETS), "groups": estimates, "fixed_base": {"held_out_accuracy_pct": base["held_out_accuracy_pct"]},
        "shared_anchor_only": {"held_out_accuracy_pct": estimates["Vanilla Grover"]["100"]["held_out_accuracy_pct"]},
        "Grover_T100_shared_anchor_models": 5,
    }
    return figure, group_rows, paired_rows


def compare_figure(actual, archived, key="figure"):
    if isinstance(actual, dict):
        require(isinstance(archived, dict) and archived.keys() == actual.keys(), f"Reference fields: {key}")
        for child in actual:
            compare_figure(actual[child], archived[child], key + "/" + child)
    elif isinstance(actual, str):
        require(actual == archived, f"Reference metadata: {key}")
    else:
        np.testing.assert_allclose(actual, archived, rtol=0, atol=1e-10, err_msg=key)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, help="Read 61 complete replay.py evaluation JSONs instead of recorded predictions")
    parser.add_argument("--reference", type=Path, help="Compare with this figure JSON (the packaged figure data are compared by default)")
    parser.add_argument("--output-dir", type=Path, help="Write rebuilt figure data and CSVs to this directory")
    args = parser.parse_args()
    records, base, input_hashes = load_records(args.evaluations)
    figure, groups, pairs = generate(records, base)
    if args.evaluations:
        del figure["source_summary_sha256"]
        figure["evaluation_manifest_sha256"] = hashlib.sha256(
            json.dumps(input_hashes, sort_keys=True).encode()).hexdigest()
    packaged = HERE / "figure_closed_loop_data.json"
    comparison = args.reference or packaged
    checked_figure = args.reference is not None or (args.evaluations is None and packaged.exists())
    if checked_figure:
        expected = json.loads(comparison.read_bytes())
        if args.evaluations:
            skip = {"source_summary_sha256", "evaluation_manifest_sha256"}
            compare_figure({k: v for k, v in figure.items() if k not in skip},
                           {k: v for k, v in expected.items() if k not in skip})
        else:
            compare_figure(figure, expected)
    if args.output_dir:
        out = args.output_dir.resolve()
        require(out != HERE and out / "figure_closed_loop_data.json" != comparison.resolve(),
                "Choose an output directory separate from the packaged files")
        out.mkdir(parents=True, exist_ok=True)
        (out / "figure_closed_loop_data.json").write_text(json.dumps(figure, indent=2) + "\n", encoding="utf-8")
        rows = [{"method": m, "budget": b, "repeat": r, "training_seed": 2025 + r, **v}
                for (m, b, r), v in records.items()]
        write_csv(out / "per_repeat.csv", rows)
        write_csv(out / "method_statistics.csv", groups)
        write_csv(out / "paired_accuracy_differences.csv", pairs)
        write_csv(out / "fixed_base.csv", [{"method": BASE, **base}])
    print("Rebuilt 60 method-budget-repeat records, 24 plotted means and intervals, and both baselines.")
    if checked_figure:
        print("All numerical fields agree with the requested figure reference." if args.evaluations else
              "All numerical fields agree with the packaged figure data.")
    print("Recomputed 72 method statistics and 36 paired accuracy differences from fixed inputs and outcomes.")
    if args.evaluations:
        print("Read complete per-image outcomes from 61 replay evaluation files.")


if __name__ == "__main__":
    main()
