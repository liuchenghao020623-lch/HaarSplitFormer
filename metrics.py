"""Additional full-reference and blind image quality measures."""

import importlib.util

import numpy as np
import piq
import torch

from data import PROTOCOL, digest


class QualitySuite:
    def __init__(self, device, directory, paired):
        self.device = device
        for name, expected in PROTOCOL["niqe"].items():
            raw = (directory / name).read_bytes()
            if name.endswith(".py"):
                raw = raw.replace(b"\r\n", b"\n")
            if digest(raw) != expected:
                raise ValueError(f"Unexpected NIQE dependency: {name}")
        spec = importlib.util.spec_from_file_location(
            "niqe_utils", directory / "niqe_utils.py"
        )
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        with np.load(directory / "niqe_pris_params.npz", allow_pickle=False) as data:
            self.params = [
                data[k] for k in ("mu_pris_param", "cov_pris_param", "gaussian_window")
            ]
        if paired:
            import lpips
            from torchmetrics.functional.image.dists import DISTSNetwork

            self.lpips = lpips.LPIPS(net="alex").eval().to(device)
            self.dists = DISTSNetwork().eval().to(device)

    @torch.inference_mode()
    def __call__(self, image, target):
        def tensor(a):
            return torch.from_numpy(a.transpose(2, 0, 1).copy())[None].to(self.device)

        q = np.rint(image * 255).astype(np.uint8)
        if min(q.shape[:2]) < 192:
            raise ValueError("NIQE requires at least two blocks per axis")
        y = self.module.to_y_channel(q[..., ::-1].astype(np.float32)).squeeze().round()
        result = {
            "NIQE": float(self.module.niqe(y, *self.params)),
            "BRISQUE": float(
                piq.brisque(tensor(q.astype(np.float32) / 255), data_range=1.0).item()
            ),
        }
        if target is not None:
            x, ref = tensor(image), tensor(target)
            result["LPIPS"] = float(self.lpips(x * 2 - 1, ref * 2 - 1).item())
            result["DISTS"] = float(self.dists(x, ref).mean().item())
        if not all(np.isfinite(v) for v in result.values()):
            raise ValueError("Nonfinite quality score")
        return result
