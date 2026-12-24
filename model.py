"""Haar and spatial-phase allocation for matched dual decoders."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


class HaarSplitFormer(nn.Module):
    def __init__(self, base, mode="band_dual"):
        super().__init__()
        if mode not in ("band_dual", "phase_dual"):
            raise ValueError(mode)
        self.base = base
        self.mode = mode
        den = base.body[0].denoiser
        self.detail_decoder = copy.deepcopy(den.decoder_layers).requires_grad_(True)
        self.detail_mapping = copy.deepcopy(den.mapping).requires_grad_(True)
        self.register_buffer(
            "haar",
            torch.tensor(
                [[1, 1, 1, 1], [-1, -1, 1, 1], [-1, 1, -1, 1], [1, -1, -1, 1]],
                dtype=torch.float32,
            )
            / 2,
        )

    def analyze(self, x):
        b, c, h, w = x.shape
        z = F.pixel_unshuffle(x, 2).reshape(b, c, 4, h // 2, w // 2)
        if self.mode == "band_dual":
            z = torch.einsum("ij,bcjhw->bcihw", self.haar, z)
        return z

    def synthesize(self, z):
        b, c, _, h, w = z.shape
        if self.mode == "band_dual":
            z = torch.einsum("ji,bcjhw->bcihw", self.haar, z)
        return F.pixel_shuffle(z.reshape(b, 4 * c, h, w), 2)

    def decode(self, x, skips, illums, layers, mapping, light):
        for i, (up, fuse, block) in enumerate(layers):
            x = block(fuse(torch.cat((up(x), skips[-1 - i]), dim=1)), illums[-1 - i])
        return mapping(x) + light

    def forward(self, img):
        stage = self.base.body[0]
        den = stage.denoiser
        illum, illum_map = stage.estimator(img)
        light = img * illum_map + img
        x = den.embedding(light)
        skips = []
        illums = []
        for block, down, illum_down in den.encoder_layers:
            x = block(x, illum)
            skips.append(x)
            illums.append(illum)
            x = down(x)
            illum = illum_down(illum)
        x = den.bottleneck(x, illum)
        coarse = self.decode(x, skips, illums, den.decoder_layers, den.mapping, light)
        detail = self.decode(
            x, skips, illums, self.detail_decoder, self.detail_mapping, light
        )
        a = self.analyze(coarse)
        b = self.analyze(detail)
        return self.synthesize(torch.cat((a[:, :, :1], b[:, :, 1:]), dim=2))
