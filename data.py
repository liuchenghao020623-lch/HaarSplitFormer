"""Dataset manifest and replayable schedules for the LOL-v2 experiments."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "protocol.json").read_text(encoding="utf8"))
DOMAINS = ("real", "synthetic")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rgb(path, expected=None):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (
        image is None
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError(f"Expected an 8-bit three-channel image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if expected and digest(image.tobytes()) != expected:
        raise ValueError(f"RGB mismatch: {path}")
    return image


def pair(root, domain, name, part):
    record = PROTOCOL[domain]
    if name not in record["split"][part]:
        raise ValueError(name)
    path = Path(root) / ("lol-v2-" + domain) / ("Test" if part == "test" else "Train")
    target = name.replace("low", "normal", 1) if domain == "real" else name
    x, y, _, _ = record["samples"][name]
    return rgb(path / "Low" / name, x), rgb(path / "Normal" / target, y)


def schedule(domain, seed):
    data = PROTOCOL[domain]
    names = data["split"]["train"]
    rng = np.random.default_rng(seed)
    order = np.concatenate(
        [rng.permutation(len(names)) for _ in range(4000 // len(names) + 1)]
    )[:4000]
    plan = []
    for i in order:
        n = names[i]
        h, w = data["samples"][n][2:]
        plan.append(
            [
                n,
                int(rng.integers(h - 127)),
                int(rng.integers(w - 127)),
                int(rng.integers(8)),
            ]
        )
    if (
        digest(json.dumps(plan, separators=(",", ":")).encode())
        != data["schedules"][str(seed)]
    ):
        raise ValueError("Crop schedule mismatch. Check the NumPy version.")
    return plan


def crops(root, domain, seed, steps):
    by_name = {}
    plan = schedule(domain, seed)[: steps * 2]
    for i, (name, a, b, flip) in enumerate(plan):
        by_name.setdefault(name, []).append((i, a, b, flip))
    out = np.empty((len(plan), 2, 3, 128, 128), np.uint8)
    for name, coords in by_name.items():
        for side, image in enumerate(pair(root, domain, name, "train")):
            for i, a, b, flip in coords:
                crop = image[a : a + 128, b : b + 128]
                if flip & 1:
                    crop = crop[:, ::-1]
                if flip & 2:
                    crop = crop[::-1]
                if flip & 4:
                    crop = crop.transpose(1, 0, 2)
                out[i, side] = crop.transpose(2, 0, 1)
    return out
