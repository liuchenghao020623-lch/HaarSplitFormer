"""Compare an evaluation CSV with archived scores for the same images and seed."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean


def compare(path, dataset, seed):
    if dataset in ("real", "synthetic"):
        dataset = "LOL-v2-" + dataset
    with Path(__file__).with_name("scores.csv").open(encoding="utf8") as f:
        reference = {
            row["image"]: row
            for row in csv.DictReader(f)
            if row["dataset"] == dataset and int(row["seed"]) == seed
        }
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if (
        not reference
        or len(reference) != len(rows)
        or set(reference) != {row["image"] for row in rows}
    ):
        raise ValueError("Unexpected image list, dataset or seed")
    columns = set(rows[0]) - {"image", "branch"}
    paired = dataset.startswith("LOL-v2-")
    required = {"PSNR", "SSIM"} if paired else {"NIQE", "BRISQUE"}
    expected = {
        k
        for k, v in reference[rows[0]["image"]].items()
        if v and k not in ("image", "branch", "dataset", "seed")
    }
    if columns != required and columns != expected:
        raise ValueError("Unexpected metric columns")
    changes = sum(row["branch"] != reference[row["image"]]["branch"] for row in rows)
    print(f"{dataset}, seed {seed}, {len(rows)} images, {changes} routing differences")
    matched = changes == 0
    for key in sorted(columns):
        actual = [float(row[key]) for row in rows]
        saved = [float(reference[row["image"]][key]) for row in rows]
        if not all(math.isfinite(x) for x in actual + saved):
            raise ValueError(key)
        delta = max(abs(a - b) for a, b in zip(actual, saved))
        print(
            f"{key}: mean={mean(actual):.7f} archived={mean(saved):.7f} max_abs_diff={delta:.6g}"
        )
        matched &= f"{mean(actual):.3f}" == f"{mean(saved):.3f}"
    return matched


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--set", dest="dataset", required=True)
    parser.add_argument("--seed", type=int, choices=(100, 200, 300), default=100)
    args = parser.parse_args()
    if not compare(args.csv, args.dataset, args.seed):
        raise SystemExit("Routing or dataset means differ at the reported precision.")
