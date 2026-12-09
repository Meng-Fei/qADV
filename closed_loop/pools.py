"""Read the fixed observed CIFAR-10 training pools used in the closed-loop study."""

import csv
import gzip
import hashlib
import io
from functools import lru_cache
from pathlib import Path


METHODS = ("BBHT", "Sparse-RS", "Vanilla Grover")
BUDGETS = (100, 200, 400, 1000)
REPEATS = (1, 2, 3, 4, 5)
SOURCE_IDS = (
    2, 3, 7, 8, 20, 22, 24, 25, 26, 28, 30, 31, 32, 35, 36, 46, 47, 49, 53, 57,
    58, 59, 62, 63, 64, 68, 70, 71, 72, 73, 74, 79, 81, 84, 85, 86, 95, 96, 97,
    101, 106, 111, 115, 120, 121, 124, 129, 130, 137, 139,
)
INPUTS = Path(__file__).resolve().parent / "inputs"
POOL_CSV_SHA256 = "221d64056520d311298e76cb83c45429dc80d85fcdd3a9949346d86afb6d6a25"


@lru_cache(maxsize=1)
def _records():
    path = INPUTS / "training_pools.csv.gz"
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != POOL_CSV_SHA256:
        raise ValueError("The frozen CIFAR-10 training pool checksum does not match.")
    records = {(m, r): [] for m in METHODS for r in REPEATS}
    with io.StringIO(raw.decode("ascii"), newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["method"], int(row["repeat"]))
            records[key].append((int(row["first_query"]), int(row["source_id"]), int(row["z"])))
    return records


def load_pool(method, budget, repeat):
    """Return parallel lists of CIFAR-10 test indices and saved RGB111 codes in training order."""
    if method not in METHODS or budget not in BUDGETS or repeat not in REPEATS:
        raise ValueError(f"Unknown closed-loop group: {method!r}, budget={budget}, repeat={repeat}")
    indices, codes = [], []
    for first_query, source_id, z in _records()[method, repeat]:
        if first_query <= budget:
            indices.append(source_id)
            codes.append(z)
    return indices, codes
