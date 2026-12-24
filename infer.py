"""Enhance an RGB image with one model selected from its pixel statistics."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import router
from data import DOMAINS, rgb
from train import build


class Enhancer:
    def __init__(
        self,
        base,
        weights,
        device,
        seed=100,
        variant="detail",
        domain="auto",
        steps=2000,
    ):
        self.domain = domain
        self.device = device
        self.nets = {}
        if domain == "auto":
            self.rf = router.load(weights / "router.xml")
        for d in DOMAINS if domain == "auto" else (domain,):
            net = build(base, d, variant)
            if variant != "base":
                state = net.state_dict()
                required = {
                    k
                    for k in state
                    if variant == "full"
                    or k.startswith(("detail_mapping.", "detail_decoder."))
                }
                path = weights / f"{variant}_{d}_{seed}_{steps}.npz"
                with np.load(path, allow_pickle=False) as archive:
                    if set(archive.files) != required:
                        raise ValueError(f"Invalid keys in {path}")
                    state.update({k: torch.from_numpy(archive[k]) for k in required})
                net.load_state_dict(state, strict=True)
            self.nets[d] = net.to(device).eval()

    @torch.inference_mode()
    def __call__(self, image):
        d = self.domain
        if d == "auto":
            d = DOMAINS[int(router.apply(self.rf, image) >= 0.5)]
        x = torch.from_numpy(
            (image.astype(np.float32) / 255).transpose(2, 0, 1).copy()
        )[None].to(self.device)
        h, w = image.shape[:2]
        y = self.nets[d](F.pad(x, (0, -w % 8, 0, -h % 8)))[0, :, :h, :w]
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite model output")
        return y.clamp(0, 1).permute(1, 2, 0).cpu().numpy(), d


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("base"))
    p.add_argument("--weights", type=Path, default=Path("runs"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=100, choices=[100, 200, 300])
    p.add_argument(
        "--variant", default="detail", choices=["base", "detail", "phase", "full"]
    )
    p.add_argument("--domain", default="auto", choices=["auto", *DOMAINS])
    p.add_argument("--steps", type=int, default=2000)
    return p


def from_args(a):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    return Enhancer(a.base, a.weights, a.device, a.seed, a.variant, a.domain, a.steps)


if __name__ == "__main__":
    p = options()
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.image.resolve() == a.output.resolve() or a.output.suffix.lower() != ".png":
        p.error("Use a distinct PNG output path")
    result, domain = from_args(a)(rgb(a.image))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(a.output), np.rint(result[:, :, ::-1] * 255).astype(np.uint8)
    ):
        raise OSError(a.output)
    print(a.output, domain)
