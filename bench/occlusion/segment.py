"""单手七类像素分割。模型同时预测背景、手掌和五根手指，无需提供交叠位置。"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from whole import SIZE


def block(channels, width, stride=1):
    return nn.Sequential(nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(width), nn.ReLU())


def skeleton(xy):
    # 每根手指一个通道。只使用平面位置，不使用前后标签和深度。
    grid = SIZE // 4
    axis = (torch.arange(grid) + .5) * (2 / grid) - 1
    pixels = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)
    points = xy[:, 1:].reshape(-1, 5, 4, 1, 1, 2)
    distance = (points - pixels).square().sum(-1).amin(2)
    return torch.exp(-distance / (2 * (2 / grid) ** 2))


class FingerMask(nn.Module):
    def __init__(self, use_points):
        super().__init__()
        self.use_points = use_points
        self.first = block(3, 12, 2)
        self.second = block(12, 24, 2)
        width = 29 if use_points else 24
        self.encoder = nn.Sequential(block(width, 40, 2), block(40, 40))
        self.center = nn.Sequential(block(40, 64, 2), block(64, 64))
        self.up1 = block(64 + 40, 40)
        self.up2 = block(40 + width, 24)
        self.up3 = nn.Sequential(block(24 + 12, 16), nn.Conv2d(16, 7, 1))

    def forward(self, images, xy):
        rgb = images.float()
        rgb = (rgb - rgb.mean((1, 2), keepdim=True)) / rgb.std((1, 2), keepdim=True).clamp_min(8)
        a = self.first(rgb.permute(0, 3, 1, 2))
        b = self.second(a)
        if self.use_points:
            b = torch.cat((b, skeleton(xy)), 1).contiguous(memory_format=torch.channels_last)
        c = self.encoder(b)
        x = self.center(c)
        for skip, layer in ((c, self.up1), (b, self.up2), (a, self.up3)):
            x = layer(torch.cat([F.interpolate(x, scale_factor=2), skip], 1))
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def batches(samples, indices, augment):
    for batch in indices.split(64):
        rgb, xy, mask = (a[batch] for a in samples)
        if augment:
            flip = torch.rand(len(batch)) < .5
            rgb[flip] = rgb[flip].flip(2)
            mask[flip] = mask[flip].flip(2)
            xy[flip, :, 0] *= -1
            xy += torch.randn_like(xy) / SIZE
        yield rgb, xy, mask.long()


def finger_iou(hist):
    matrix = hist.reshape(7, 7)
    hit = matrix.diag()
    return (hit / (matrix.sum(0) + matrix.sum(1) - hit))[2:]


def train(root, use_points, seed, epochs):
    data = np.load(root / 'samples.npz')
    samples = [torch.from_numpy(data[k]) for k in ('images', 'xy', 'mask')]
    samples[1] = samples[1].float()
    validation = torch.from_numpy(data['validation'])
    train_ids, val_ids = torch.where(~validation)[0], torch.where(validation)[0]
    counts = torch.bincount(samples[2][train_ids].flatten()).float()
    weights = counts.rsqrt()
    torch.manual_seed(seed)
    model = FingerMask(use_points).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    name = 'guided' if use_points else 'rgb'
    best = -1
    for epoch in range(epochs):
        start = time.monotonic()
        model.train()
        for rgb, xy, mask in batches(samples, train_ids[torch.randperm(len(train_ids))], True):
            loss = F.cross_entropy(model(rgb, xy), mask, weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        # 用留出的训练照片选权重，分数只统计五指，背景和手掌不能拉高分数。
        model.eval()
        hist = torch.zeros(49)
        with torch.no_grad():
            for rgb, xy, mask in batches(samples, val_ids, False):
                pred = model(rgb, xy).argmax(1)
                hist += torch.bincount((mask * 7 + pred).flatten(), minlength=49)
        score = finger_iou(hist).mean().item()
        print(name, seed, epoch + 1, round(score, 4), round(time.monotonic() - start, 1), flush=True)
        if score > best:
            best = score
            torch.save(dict(use_points=use_points, weights=model.state_dict()), root / f"{name}-{seed}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--guided", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(args.root, args.guided, args.seed, args.epochs)
