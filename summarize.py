"""Recompute the reported method's means from per-image scores."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize():
    root = Path(__file__).resolve().parent
    protocol = json.loads((root / "protocol.json").read_text())
    with (root / "scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    metrics = ["PSNR", "SSIM", "LPIPS", "DISTS", "NIQE", "BRISQUE"]
    groups = defaultdict(dict)
    for r in rows:
        ds = r["dataset"]
        key = (r["image"], int(r["seed"]))
        if key in groups[ds]:
            raise ValueError(f"Duplicate {ds} {key}")
        groups[ds][key] = r
    paired = ["LOL-v2-real", "LOL-v2-synthetic"]
    unpaired = list(protocol["unpaired"])
    if set(groups) != set(paired + unpaired):
        raise ValueError("Unexpected dataset list")
    results = {}
    for ds in paired + unpaired:
        paired_set = ds in paired
        names = (
            protocol[ds[7:]]["split"]["test"]
            if paired_set
            else protocol["unpaired"][ds]
        )
        seeds = (100, 200, 300) if paired_set else (100,)
        if set(groups[ds]) != {(n, s) for n in names for s in seeds}:
            raise ValueError(ds)
        keys = metrics if paired_set else metrics[-2:]
        results[ds] = {k: mean(float(v[k]) for v in groups[ds].values()) for k in keys}
    for title, sets in [("LOL-v2", paired), ("Unpaired macro", unpaired)]:
        results[title] = {
            k: mean(results[d][k] for d in sets) for k in results[sets[0]]
        }
    for ds, v in results.items():
        print(ds, " ".join(f"{k}={s:.3f}" for k, s in v.items()))
    return results


if __name__ == "__main__":
    summarize()
