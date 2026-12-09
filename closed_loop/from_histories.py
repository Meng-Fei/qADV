"""Rebuild the fixed CIFAR-10 training pool from the published, recorded histories."""

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from pools import BUDGETS, METHODS, POOL_CSV_SHA256, REPEATS, SOURCE_IDS


def read_chain(archive, record):
    """Return first discoveries in the archived order for this single source and repeat."""
    member = record["path"]
    raw = archive.read(member)
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"History checksum mismatch: {member}")

    found = {}
    previous_query = 0
    if record["method"] == "Sparse-RS":
        # The proposal CSV starts at query 2. The index restores the charged initial draw.
        previous_query = 1
        if float(record["initial_energy"]) <= 0:
            found[int(record["initial_z"])] = 1

    limit = max(BUDGETS)
    rows = csv.DictReader(io.StringIO(raw.decode("ascii"), newline=""))
    counting_cost = None
    for step, row in enumerate(rows, 1):
        if step == 1 and record["method"] == "Vanilla Grover":
            counting_cost = int(row["cum_oracle_counting"])
        query = int(row["cum_oracle_total"])
        components = (row["cum_oracle_counting"], row["cum_oracle_grover"], row["cum_oracle_classical"])
        if query <= previous_query or query != sum(map(int, components)):
            raise ValueError(f"Invalid cumulative cost: {member} step {step}")
        if row["seed"] != record["seed"] or int(row["step"]) != step:
            raise ValueError(f"History index mismatch: {member} step {step}")
        previous_query = query
        if query > limit:
            break
        success = float(row["E_z"]) <= 0
        if row["is_solution"] != ("true" if success else "false"):
            raise ValueError(f"Invalid archived success flag: {member} step {step}")
        if success:
            # In this fixed K=1 cohort, distinct successful codes within a source
            # give distinct training images. The final hash checks the archived image order.
            found.setdefault(int(row["z"]), query)
    if previous_query < limit:
        raise ValueError(f"Incomplete history through T={limit}: {member}")
    return found, counting_cost


def rebuild(archive_path):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("method", "repeat", "source_id", "z", "first_query"))
    grover_costs = []
    cells = list(itertools.product(METHODS, REPEATS, SOURCE_IDS))
    with ZipFile(archive_path) as archive:
        records = {}
        with archive.open("index.csv") as data, io.TextIOWrapper(data, encoding="ascii", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["method"], int(row["repeat"]), int(row["source_id"]))
                if key in records:
                    raise ValueError(f"Duplicate history in index: {key}")
                records[key] = row
        if set(cells) != records.keys():
            raise ValueError("The index must contain the 750 published histories.")
        for method, repeat, source in cells:
            found, counting_cost = read_chain(archive, records[method, repeat, source])
            if counting_cost is not None:
                grover_costs.append(counting_cost)
            writer.writerows((method, repeat, source, z, q) for z, q in found.items())
    result = output.getvalue().encode("ascii")
    if hashlib.sha256(result).hexdigest() != POOL_CSV_SHA256:
        raise ValueError("Rebuilt training pools differ from the published ordered inputs.")
    return result, min(grover_costs), max(grover_costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ZIP archive of the recorded search histories")
    parser.add_argument("--output", required=True, type=Path, help="Destination training_pools.csv.gz")
    args = parser.parse_args()
    if args.output.resolve() == args.archive.resolve():
        parser.error("The output path must differ from the history archive.")
    result, min_cost, max_cost = rebuild(args.archive)
    payload = gzip.compress(result, compresslevel=9, mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        try:
            temp.write(payload)
            temp.close()
            os.replace(temp.name, args.output)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    count = result.count(b"\n") - 1
    print(f"Verified {count:,} training records from 750 histories.")
    print(f"Vanilla Grover initial counting ranged from {min_cost} to {max_cost} queries per source.")
    print(f"Uncompressed CSV SHA-256: {POOL_CSV_SHA256}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
