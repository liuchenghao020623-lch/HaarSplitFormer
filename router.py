"""CPU image-level classifier. Receives RGB pixels only, no metadata or targets."""

import cv2
import numpy as np


def features(x):
    assert x.dtype == np.uint8 and x.ndim == 3 and x.shape[2] == 3
    h, w = x.shape[:2]
    if min(h, w) < 96:
        x = cv2.resize(x, None, fx=96 / min(h, w), fy=96 / min(h, w))
        h, w = x.shape[:2]
    patches = []
    for u, v in ((0.5, 0.5), (0.2, 0.2), (0.2, 0.8), (0.8, 0.2), (0.8, 0.8)):
        a, b = round((h - 96) * u), round((w - 96) * v)
        patches.append(x[a : a + 96, b : b + 96])
    a = np.stack(patches).astype("float32")
    r, g, b = a.transpose(3, 0, 1, 2)
    out = []
    for ch in [r, g, b, (r + 2 * g + b) / 4, r - g, b - g]:
        dx = ch[:, :, 1:] - ch[:, :, :-1]
        dy = ch[:, 1:, :] - ch[:, :-1, :]
        xy = dx[:, 1:] - dx[:, :-1]
        for arr in [ch, dx, dy, xy, dx[:, :, 1:] - dx[:, :, :-1]]:
            z = np.abs(arr)
            out.extend(
                [
                    float(z.mean()),
                    float(z.std()),
                    float((z < 0.5).mean()),
                    float((z < 2).mean()),
                    float((z < 5).mean()),
                ]
            )
        out.extend(
            [float(ch.mean()), float(ch.std()), float(ch.mean(axis=(1, 2)).std())]
        )
    return np.array(out, dtype=np.float32)


def load(path):
    return cv2.ml.RTrees_load(str(path))


def apply(net, rgb):
    votes = net.getVotes(features(rgb)[None], 0)
    return float(votes[1, votes[0] == 1][0] / votes[1].sum())
