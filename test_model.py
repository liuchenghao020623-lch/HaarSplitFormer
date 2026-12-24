"""Offline invariants. No datasets, external weights or network required."""

import unittest

import numpy as np
import torch

from data import DOMAINS, PROTOCOL, schedule
from model import HaarSplitFormer
from retinexformer import RetinexFormer
from router import features


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(100)
        base = RetinexFormer(n_feat=40, stage=1, num_blocks=[1, 2, 2])
        cls.net = HaarSplitFormer(base.requires_grad_(False)).eval()

    def test_initialization(self):
        x = torch.rand(1, 3, 32, 40)
        with torch.no_grad():
            torch.testing.assert_close(
                self.net(x), self.net.base(x), atol=1e-6, rtol=1e-5
            )
        self.assertEqual(
            sum(p.numel() for p in self.net.parameters() if p.requires_grad), 265405
        )

    def test_projection(self):
        net = self.net
        a, b = [torch.randn(2, 3, 16, 24, requires_grad=True) for _ in range(2)]
        y = net.synthesize(
            torch.cat((net.analyze(a)[:, :, :1], net.analyze(b)[:, :, 1:]), 2)
        )

        def project(z):
            return (
                torch.nn.functional.avg_pool2d(z, 2)
                .repeat_interleave(2, 2)
                .repeat_interleave(2, 3)
            )

        torch.testing.assert_close(y, project(a) + b - project(b))
        g = torch.randn_like(y)
        y.backward(g)
        torch.testing.assert_close(a.grad, project(g))
        torch.testing.assert_close(b.grad, g - project(g))

    def test_split(self):
        for d in DOMAINS:
            s = PROTOCOL[d]["split"]
            train, dev, test = [
                {h for n in s[k] for h in PROTOCOL[d]["samples"][n][:2]}
                for k in ("train", "dev", "test")
            ]
            self.assertFalse(train & dev or train & test or dev & test)
            for seed in (100, 200, 300):
                self.assertEqual(len(schedule(d, seed)), 4000)

    def test_router_features(self):
        x = features(np.zeros((97, 109, 3), np.uint8))
        self.assertEqual(x.shape, (168,))
        self.assertTrue(np.isfinite(x).all())


if __name__ == "__main__":
    unittest.main()
