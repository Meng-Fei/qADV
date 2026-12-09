"""Fine-tune or evaluate CIFAR-10 ResNet-20 using the frozen closed-loop inputs."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10

HERE = Path(__file__).resolve().parent
BASE_SHA = "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8"
RESNET_SHA = "885b8fd2ccfb8ee27c02d3a382e2951622fdcbc2af2bbca375aaf71d40f5f246"
CANDIDATE_SHA = {
    "in_sample": "b7e31a4d88d45b5171e3ad450599232722847df3d4622e7c42dacf8694767f44",
    "held_out": "26e59e473ac9bfea243f1156188bb3b45ab4ce32078c3f3b465e324ae2929d13",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model(source, checkpoint, device):
    if sha(source) != RESNET_SHA:
        raise ValueError("Unexpected ResNet-20 source hash; see README.md")
    name = "frozen_cifar_resnet"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    model = module.cifar10_resnet20(pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)
    return model.to(device), state.get("config", {})


def repository_helpers(root):
    sys.path.insert(0, str(root / "landscape_gen"))
    from encoding import decode_state, CIFAR10_MEAN, CIFAR10_STD
    return decode_state, CIFAR10_MEAN, CIFAR10_STD


def tensors(images, mean, std):
    x = images.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    return torch.from_numpy((x - mean[None, :, None, None]) / std[None, :, None, None])


def training_dataset(args, seed, decode, mean, std):
    from pools import load_pool

    train_data = CIFAR10(str(args.cifar_root), train=True, download=False)
    test_data = CIFAR10(str(args.cifar_root), train=False, download=False)
    anchors = sorted(np.random.default_rng(seed).choice(50000, 25000, replace=False).tolist())
    source_ids, states = load_pool(args.method, args.budget, args.repeat)
    ids = np.asarray(source_ids, dtype=np.int64)
    images = test_data.data[ids].copy()
    rows, cols, colors = decode(np.asarray(states, np.uint32), 5, 5, [1, 1, 1])
    images[np.arange(len(images)), rows, cols] = np.stack(colors, axis=1).astype(np.uint8) * 255
    data = tensors(np.concatenate((images, train_data.data[anchors])), mean, std)
    labels = np.concatenate((np.asarray(test_data.targets)[ids], np.asarray(train_data.targets)[anchors]))
    # Hash tensors in logical NCHW order, as in the original input audit.
    with (HERE / "inputs/pool_sources.csv").open(newline="") as stream:
        expected = next(row for row in csv.DictReader(stream)
                        if (row["method"], int(row["budget"]), int(row["repeat"])) ==
                        (args.method, args.budget, args.repeat))
    digest = hashlib.sha256()
    for chunk in data.split(256):
        digest.update(chunk.numpy().tobytes())
    if (digest.hexdigest() != expected["input_images_sha256"] or
            hashlib.sha256(labels.tobytes()).hexdigest() != expected["input_labels_sha256"]):
        raise ValueError("Ordered training tensors differ from the frozen reference")
    return TensorDataset(data, torch.from_numpy(labels)), len(ids), len(set(source_ids))


def train(args, decode, mean, std):
    if sha(args.checkpoint) != BASE_SHA:
        raise ValueError("Training requires the original pretrained base checkpoint")
    seed = 2025 + args.repeat
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.device == "mps":
        torch.mps.manual_seed(seed)
    dataset, n_adv, coverage = training_dataset(args, seed, decode, mean, std)
    loader = DataLoader(dataset, batch_size=256,
                        shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    model, _ = load_model(args.resnet_source, args.checkpoint, args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    updates = 0
    for epoch in range(5):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x.to(args.device)), y.to(args.device))
            loss.backward()
            optimizer.step()
            updates += 1
            total_loss += loss.item() * len(y)
        scheduler.step()
        print(f"Epoch {epoch + 1}/5: {updates} updates, mean loss {total_loss / len(dataset):.6f}", flush=True)
    assert updates == 5 * math.ceil((25000 + n_adv) / 256)
    return {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": {"method": args.method, "budget": args.budget, "repeat": args.repeat,
                       "n_adv": n_adv, "coverage": coverage, "updates": updates,
                       "seed": seed, "device": args.device, "base_sha256": BASE_SHA}}


def candidates(group, n):
    # The original RNG draws complete rows, columns and RGB arrays for all images,
    # even after some images stop contributing to the accuracy numerator.
    rng = np.random.default_rng(2026)
    values = np.empty((400, n, 5), dtype=np.uint8)
    for entry in values:
        entry[:, 0] = rng.integers(0, 32, size=n)
        entry[:, 1] = rng.integers(0, 32, size=n)
        entry[:, 2:] = rng.integers(0, 2, size=(n, 3))
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    if hashlib.sha256(buffer.getbuffer()).hexdigest() != CANDIDATE_SHA[group]:
        raise ValueError(f"Reconstructed {group} candidates differ from the frozen evaluation")
    return values


@torch.inference_mode()
def evaluate(args, mean, std):
    checkpoint_sha = sha(args.checkpoint)
    reference = None
    if args.compare_recorded:
        with (HERE / "evidence/models.csv").open(newline="") as stream:
            reference = next((row for row in csv.DictReader(stream)
                              if row["checkpoint_sha256"] == checkpoint_sha), None)
        if reference is None:
            raise ValueError("--compare-recorded requires exact bytes of an indexed archived checkpoint")
    ds = CIFAR10(str(args.cifar_root), train=False, download=False)
    labels = np.asarray(ds.targets)
    model, config = load_model(args.resnet_source, args.checkpoint, args.device)
    model.eval()
    cpu_model = model
    if args.device != "cpu":
        cpu_model, _ = load_model(args.resnet_source, args.checkpoint, "cpu")
        cpu_model.eval()

    def predict(batch):
        scores = model(batch.to(args.device)).cpu().numpy()
        if args.device != "cpu":
            top = np.partition(scores, -2, axis=1)
            near = (top[:, -1] - top[:, -2]) <= 0.001
            if near.any():
                scores[near] = cpu_model(batch[near]).numpy()
        return scores.argmax(1)

    results = {"checkpoint_sha256": checkpoint_sha, "device": args.device}
    if all(k in config for k in ("method", "budget", "repeat", "base_sha256", "updates")):
        results["training_cell"] = {k: config[k] for k in ("method", "budget", "repeat")}
    if reference is not None:
        results["archive_reference"] = {key: reference[key] for key in ("method", "budget", "repeat", "row")}
    with np.load(HERE / "evidence/outcomes.npz", allow_pickle=False) as evidence:
        for group in args.metrics:
            ids = evidence[group + "_ids"].astype(int)
            full_size = len(ids)
            if group == "held_out" and args.held_out_limit is not None:
                ids = ids[:args.held_out_limit]
            x = tensors(ds.data[ids], mean, std)
            clean = np.concatenate([predict(x[i:i+512]) for i in range(0, len(x), 512)])
            y = labels[ids]
            if group == "clean":
                results[group] = {"n": len(ids), "image_ids": ids.tolist(), "correct": int((clean == y).sum()),
                                  "predictions": clean.tolist()}
                continue
            values = candidates(group, full_size)[:, :len(ids)]
            first = np.where(clean == y, -1, -2)
            for trial, changes in enumerate(values):
                active = np.flatnonzero(first == -1)
                for i in range(0, len(active), 512):
                    idx = active[i:i+512]
                    batch = x[idx].clone()
                    change = changes[idx]
                    rows, cols = change[:, 0].astype(int), change[:, 1].astype(int)
                    colors = torch.from_numpy((change[:, 2:].astype(np.float32) - mean) / std)
                    for ch in range(3):
                        batch[torch.arange(len(idx)), ch, rows, cols] = colors[:, ch]
                    first[idx[predict(batch) != y[idx]]] = trial
                if (trial + 1) % 100 == 0:
                    print(f"{group} trial {trial+1}/400", flush=True)
            results[group] = {"n": len(ids), "image_ids": ids.tolist(), "correct": int((first == -1).sum()),
                              "first_trials": first.tolist()}
        if reference is not None:
            for group in args.metrics:
                result = results[group]
                prediction_key = "predictions" if group == "clean" else "first_trials"
                array_key = "clean_predictions" if group == "clean" else group + "_trials"
                archived = evidence[array_key][int(reference["row"])]
                result["full_split_n"] = len(archived)
                if np.all(archived == -3):
                    result["comparison"] = "unavailable in archive"
                    continue
                result["n_compared"] = result["n"]
                result["n_different"] = int(np.count_nonzero(
                    result[prediction_key] != archived[:result["n"]]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--cifar-root", type=Path, required=True, help="Parent of cifar-10-batches-py")
    parser.add_argument("--resnet-source", type=Path, required=True, help="Hash-pinned upstream resnet.py")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Pretrained base for train, model to score for evaluate")
    parser.add_argument("--output", type=Path, required=True, help="New model .pt or evaluation .json")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--method", choices=["BBHT", "Sparse-RS", "Vanilla Grover"])
    parser.add_argument("--budget", type=int, choices=[100, 200, 400, 1000])
    parser.add_argument("--repeat", type=int, choices=range(1, 6))
    parser.add_argument("--metrics", nargs="+", choices=["clean", "in_sample", "held_out"],
                        default=["clean", "in_sample", "held_out"])
    parser.add_argument("--held-out-limit", type=int, help="Diagnostic only: first N locked held-out IDs")
    parser.add_argument("--compare-recorded", action="store_true",
                        help="Check individual predictions/trial indices against the archived checkpoint row")
    parser.add_argument("--repo-root", type=Path, default=HERE.parent,
                        help="qADV checkout (default: the parent of this directory)")
    args = parser.parse_args()
    if args.stage == "train" and None in (args.method, args.budget, args.repeat):
        parser.error("train requires --method, --budget and --repeat")
    if args.stage == "train" and args.compare_recorded:
        parser.error("--compare-recorded applies only to evaluate")
    if args.held_out_limit is not None and (args.stage != "evaluate" or
            "held_out" not in args.metrics or not 1 <= args.held_out_limit <= 9900):
        parser.error("--held-out-limit requires a held_out evaluation and N between 1 and 9900")
    if args.device == "mps" and (not torch.backends.mps.is_available() or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"):
        parser.error("Native MPS is unavailable or MPS fallback is enabled")
    if args.output.exists():
        parser.error("Output exists. Choose a new path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    decode, mean, std = repository_helpers(args.repo_root)
    result = train(args, decode, mean, std) if args.stage == "train" else evaluate(args, mean, std)
    # Publish only a complete file; link also prevents two runs overwriting each other.
    with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".partial") as temp:
        if args.stage == "train":
            torch.save(result, temp)
            print("Training:", result["config"])
        else:
            temp.write(json.dumps(result, allow_nan=False).encode())
            print("Evaluation:", {k: [result[k]["correct"], result[k]["n"]] for k in args.metrics})
            if args.compare_recorded:
                print("Archived per-image mismatches:",
                      {k: result[k].get("n_different", "unavailable") for k in args.metrics})
        temp.flush()
        os.link(temp.name, args.output)
    print(args.output)
    if args.compare_recorded and any(result[k].get("n_different", 0) for k in args.metrics):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
