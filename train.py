"""Train one decoder or fit the domain selector."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import router
from data import DOMAINS, PROTOCOL, crops, digest, pair
from model import HaarSplitFormer
from retinexformer import RetinexFormer


def build(base_dir, domain, variant="detail"):
    path = Path(base_dir) / f"LOL_v2_{domain}.pth"
    if digest(path.read_bytes()) != PROTOCOL[domain]["base_sha256"]:
        raise ValueError(f"Unexpected Retinexformer weights: {path}")
    base = RetinexFormer(n_feat=40, stage=1, num_blocks=[1, 2, 2])
    base.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["params"], strict=True
    )
    if variant == "base":
        return base
    net = HaarSplitFormer(base, "phase_dual" if variant == "phase" else "band_dual")
    if variant != "full":
        net.base.requires_grad_(False)
    return net


def fit(data, out):
    cv2.setRNGSeed(100)

    def matrix(part):
        xs = []
        ys = []
        for label, domain in enumerate(DOMAINS):
            for name in PROTOCOL[domain]["split"][part]:
                x, _ = pair(data, domain, name, part)
                xs.append(router.features(x))
                ys.append(label)
        return np.stack(xs), np.asarray(ys, dtype=np.int32)

    x, y = matrix("train")
    rf = cv2.ml.RTrees_create()
    rf.setMaxDepth(12)
    rf.setMinSampleCount(4)
    rf.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 256, 0.0))
    if not rf.train(x, cv2.ml.ROW_SAMPLE, y):
        raise RuntimeError("Training failed")
    rf.save(str(out / "router.xml"))
    dev, labels = matrix("dev")
    v = rf.getVotes(dev, 0)
    pred = v[1:, v[0] == 1].ravel() / v[1:].sum(1) >= 0.5
    print(
        "Validation, correct per domain:",
        [int(((labels == i) & (pred == labels)).sum()) for i in range(2)],
    )


def train(args):
    torch.manual_seed(args.seed)
    net = build(args.base, args.domain, args.variant).to(args.device).train()
    params = [p for p in net.parameters() if p.requires_grad]
    print("Trainable parameters:", sum(p.numel() for p in params))
    opt = torch.optim.Adam(params, lr=1e-5, foreach=True)
    samples = torch.from_numpy(crops(args.data, args.domain, args.seed, args.steps))
    for step in range(1, args.steps + 1):
        batch = samples[2 * step - 2 : 2 * step].to(args.device)
        x, y = [batch[:, i].contiguous().float().div_(255) for i in range(2)]
        opt.zero_grad(set_to_none=True)
        loss = F.l1_loss(net(x), y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 100 == 0:
            print(step, loss.item(), norm.item(), flush=True)
    save_model(net, args.out, args.domain, args.seed, args.variant, args.steps)


def save_model(net, out, domain, seed, variant, steps):
    # The frozen backbone is supplied separately by the upstream authors.
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in net.state_dict().items()
        if variant == "full" or k.startswith(("detail_decoder.", "detail_mapping."))
    }
    dest = out / f"{variant}_{domain}_{seed}_{steps}.npz"
    np.savez_compressed(dest, **{k: v.numpy() for k, v in state.items()})
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=(*DOMAINS, "router"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("base"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument(
        "--variant", choices=["detail", "phase", "full"], default="detail"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, choices=[100, 200, 300], default=100)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    if not 1 <= args.steps <= 2000:
        parser.error("steps must be between 1 and 2000")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.domain == "router":
        fit(args.data, args.out)
    else:
        train(args)
