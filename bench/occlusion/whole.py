"""整手 RGB + 21 个平面关键点，预测拇指末节相对于目标指节的前后关系。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from corpus import whole_training
from train import fit_model

SIZE = 80


def read(path):
    return json.loads(path.read_text())


def frame(points):
    # 腕到中指根定义竖直方向。只用二维骨架框出整手，图像和骨架用同一个变换。
    up = points[9] - points[0]
    up /= np.linalg.norm(up)
    axes = np.array([[-up[1], -up[0]], [up[0], -up[1]]])
    xy = points @ axes
    center = (xy.min(0) + xy.max(0)) / 2
    side = np.ptp(xy, axis=0).max() * 1.25
    return axes, center, side


def affine(transform):
    axes, center, side = transform
    return np.column_stack([axes * (side / SIZE), axes @ (center - side / 2)]).ravel()


def crop(path, points):
    transform = frame(points)
    axes, center, side = transform
    with Image.open(path) as image:
        rgb = image.convert("RGB").transform((SIZE, SIZE), Image.Transform.AFFINE, affine(transform),
                                              Image.Resampling.BILINEAR, fillcolor=(128, 128, 128))
    return np.asarray(rgb), (points @ axes - center) * (2 / side), transform


def dataset(samples):
    images, coords = [], []
    for path, r in samples:
        image, xy, _ = crop(path, np.asarray(r["points"]))
        # 每张图可以有多对交叠，用目标骨段两端标明本次查询对象。
        images.append(image)
        coords.append(xy[[*range(21), r["b"], r["b"] + 1]])
    return torch.from_numpy(np.stack(images)), torch.tensor(np.stack(coords), dtype=torch.float32)


def segment_distances(xy, pixels):
    # 最后一对坐标为待比较指节，与拇指末节一起计算像素到有限线段的距离平方。
    a = xy[:, [3, 21], None, None]
    d = xy[:, [4, 22], None, None] - a
    v = pixels - a
    t = ((v * d).sum(-1) / d.square().sum(-1).clamp_min(1e-8)).clamp(0, 1)
    return (v - t[..., None] * d).square().sum(-1)


def detected_points(root):
    folder = root / "whole-detections"
    entries = read(folder / "truth.json")
    frames = read(folder / "detections.json")["frames"]
    cached = {}
    for entry, frame in zip(entries, frames, strict=True):
        if frame["hands"]:
            points = np.asarray(frame["hands"][0]["image"])[:, :2] - entry["pad"]
            cached[Path(entry["path"]).resolve()] = points
    return cached


def training(root, detected):
    cached = detected_points(root) if detected else {}
    samples, labels, validation = [], [], []
    for path, row, held in whole_training(root):
        # 以同一张标注照片的实际检测替换二维投影，维持相同指节和三维标签。
        if detected and path.resolve() in cached:
            row = dict(row, points=cached[path.resolve()])
        samples.append((path, row))
        labels.append(row["dz"] > 0)
        validation.append(held)
    print("detected images", len(cached), "pairs", len(labels), "validation", sum(validation))
    return (*dataset(samples), torch.tensor(labels, dtype=torch.float32)), torch.tensor(validation)


class WholeHand(nn.Module):
    def __init__(self):
        super().__init__()
        # 下采样后再标明两根骨段，保留全手的颜色和明暗关系。
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 5, stride=2, padding=2, bias=False),
                                  nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2))
        layers = []
        channels = 18
        for width, stride in [(32, 1), (48, 2), (64, 1), (96, 2), (128, 2)]:
            layers.extend([nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU()])
            channels = width
        self.image = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.pose = nn.Sequential(nn.Linear(46, 96), nn.ReLU(), nn.Linear(96, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(192, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
        axis = (torch.arange(SIZE // 4) + 0.5) * (8 / SIZE) - 1
        self.register_buffer("grid", torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1))

    def forward(self, images, xy):
        rgb = images.float()
        rgb = (rgb - rgb.mean((1, 2), keepdim=True)) / rgb.std((1, 2), keepdim=True).clamp_min(8)
        if self.training:
            # 水平镜像和关键点定位扰动，不改变两指的深度顺序。
            flip = torch.rand(len(xy)) < 0.5
            rgb[flip] = rgb[flip].flip(2)
            xy = xy + torch.randn_like(xy) / SIZE
            xy[flip, :, 0] *= -1
        features = self.stem(rgb.permute(0, 3, 1, 2))
        distance = segment_distances(xy, self.grid)
        maps = torch.exp(-distance / (2 * (8 / SIZE) ** 2))
        image = self.image(torch.cat([features, maps], 1).contiguous(memory_format=torch.channels_last))
        return self.head(torch.cat([image, self.pose(xy.flatten(1))], 1)).flatten()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--detected", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 17])
    args = parser.parse_args()
    torch.set_num_threads(4)
    data, split = training(args.root, args.detected)
    source = "detected" if args.detected else "projected"
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = WholeHand().to(memory_format=torch.channels_last)
        fit_model(model, data, split, 12, args.root / f"whole-{source}-{seed}.pt")


if __name__ == "__main__":
    main()
