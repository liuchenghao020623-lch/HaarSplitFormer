"""Evaluate individual predictions before rounding or averaging."""

import csv
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from data import PROTOCOL, digest, pair
from infer import from_args, options


def paired(x, y):
    mse = float(np.mean((x - y) ** 2))
    psnr = float(-10 * np.log10(mse)) if mse else float("inf")
    ssim = float(
        structural_similarity(
            y,
            x,
            data_range=1,
            channel_axis=2,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )
    return {"PSNR": psnr, "SSIM": ssim}


def main():
    p = options()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--set",
        dest="dataset",
        choices=["real", "synthetic", "DICM", "LIME", "MEF", "NPE", "VV"],
        required=True,
    )
    p.add_argument(
        "--niqe-dir",
        type=Path,
        help="HVI-CIDNet loss directory. Enables additional metrics.",
    )
    p.add_argument("--csv", type=Path, required=True)
    a = p.parse_args()
    ds = a.dataset
    is_pair = ds in ("real", "synthetic")
    if not is_pair and not a.niqe_dir:
        p.error("Unpaired evaluation requires --niqe-dir")
    net = from_args(a)
    if a.niqe_dir:
        from metrics import QualitySuite

        suite = QualitySuite(a.device, a.niqe_dir, is_pair)
    if is_pair:
        names = PROTOCOL[ds]["split"]["test"]
    else:
        names = sorted(PROTOCOL["unpaired"][ds])
    records = []
    for name in names:
        if is_pair:
            image, target = pair(a.data, ds, name, "test")
        else:
            image = np.asarray(Image.open(a.data / ds / name).convert("RGB"))
            if digest(image.tobytes()) != PROTOCOL["unpaired"][ds][name]:
                raise ValueError(name)
        pred, branch = net(image)
        target = target.astype(np.float32) / 255 if is_pair else None
        scores = paired(pred, target) if is_pair else {}
        if a.niqe_dir:
            scores.update(suite(pred, target))
        records.append(dict(image=name, branch=branch, **scores))
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    with a.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(ds, len(records), {k: mean(r[k] for r in records) for k in scores})


if __name__ == "__main__":
    main()
