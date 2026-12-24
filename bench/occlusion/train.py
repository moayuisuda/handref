"""离线判断交叠点的前后顺序。可加入 InterHand 单手照片，验证只使用 FreiHAND 训练集保留样本。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from corpus import training_paths

SIZE = 40
# 用两指半径之和作长度单位，局部窗口约含四个指宽。
EXTENT = 4.0
AXIS = (torch.arange(SIZE) + 0.5 - SIZE / 2) * (EXTENT / SIZE)
GRID = torch.stack(torch.meshgrid(AXIS, AXIS, indexing="xy"), -1).reshape(1, 1, -1, 2)


def crop(path, row):
    # 对齐拇指方向，让另一指大致朝下。测试时方向、尺度和中心全部来自检测。
    center = np.array([row["x"], row["y"]])
    segments = (np.array(row["segments"]) - center) / row["width"]
    u = segments[1] - segments[0]
    u /= np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    if (segments[3] - segments[2]) @ v < 0:
        v *= -1
    axes = np.stack([u, v], axis=1)
    transform = axes * (EXTENT * row["width"] / SIZE)
    offset = center - transform.sum(axis=1) * SIZE / 2
    coeffs = np.column_stack([transform, offset]).ravel()
    with Image.open(path) as image:
        gray = image.convert("L").transform((SIZE, SIZE), Image.Transform.AFFINE, coeffs,
                                            Image.Resampling.BILINEAR, fillcolor=128)
    return np.asarray(gray), segments @ axes


def features(paths, rows):
    photos, lines = zip(*(crop(paths[r["index"]], r) for r in rows))
    images = torch.tensor(np.stack(photos), dtype=torch.float32)[:, None]
    images = (images - images.mean((2, 3), keepdim=True)) / images.std((2, 3), keepdim=True).clamp_min(8)
    segments = torch.tensor(np.stack(lines), dtype=torch.float32).reshape(-1, 2, 2, 2)
    return images, segments


def tensors(paths, rows):
    labels = torch.tensor([r["dz"] > 0 for r in rows], dtype=torch.float32)
    return *features(paths, rows), labels


def inputs(images, lines, use_photo, augment):
    if augment:
        # 标注线段比摄像头的关键点准，扰动交叠区内的定位。
        lines = lines + 0.12 * torch.randn_like(lines)
        images = images + 0.06 * torch.randn_like(images)
    a, b = lines.split(1, dim=2)
    d = b - a
    delta = GRID - a
    t = ((delta * d).sum(-1) / d.square().sum(-1).clamp_min(1e-8)).clamp(0, 1)
    dist2 = (delta - t[..., None] * d).square().sum(-1)
    maps = torch.exp(-dist2 / (2 * 0.25 ** 2)).view(-1, 2, SIZE, SIZE)
    if not use_photo:
        images = torch.zeros_like(images)
    return torch.cat([images, maps], 1).contiguous(memory_format=torch.channels_last)


def network():
    layers = []
    channels = 3
    for width, stride in [(16, 2), (32, 2), (48, 1), (64, 2), (96, 1), (128, 2)]:
        layers.extend([nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU()])
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 1))


@torch.no_grad()
def predict(model, dataset, photo):
    model.eval()
    images, lines = dataset[:2]
    x = inputs(images, lines, photo, False)
    return torch.cat([model(batch).flatten() for batch in x.split(128)])


def mismatch_control(images, labels, classify):
    # 固定骨架，随机排列后循环移位。短序列不能移位一整圈，否则样本会配回自己。
    perm = torch.randperm(len(labels), generator=torch.Generator().manual_seed(42))
    counts = []
    for shift in range(1, min(len(labels), 25)):
        order = torch.empty_like(perm)
        order[perm] = perm.roll(shift)
        scores = classify(images[order])
        counts.append(int(((scores > 0) == labels).sum()))
    return np.mean(counts)


def train(dataset, split, photo, epochs, path, seed):
    torch.manual_seed(seed)
    model = network().to(memory_format=torch.channels_last)

    def forward(images, lines):
        return model(inputs(images, lines, photo, model.training)).flatten()

    return fit_model(model, dataset, split, epochs, path, forward)


def fit_model(model, dataset, split, epochs, path, forward=None):
    if forward is None:
        forward = model
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    idx = torch.where(~split)[0]
    val = tuple(t[split] for t in dataset)
    best = float("inf")
    for epoch in range(epochs):
        start = time.monotonic()
        model.train()
        for batch in idx[torch.randperm(len(idx))].split(128):
            images, lines, targets = (t[batch] for t in dataset)
            loss = F.binary_cross_entropy_with_logits(forward(images, lines), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([forward(*batch) for batch in zip(val[0].split(128), val[1].split(128))])
        val_loss = F.binary_cross_entropy_with_logits(logits, val[2]).item()
        acc = ((logits > 0) == val[2]).float().mean().item()
        print(path.stem, epoch + 1, f"val={val_loss:.4f} acc={acc:.3f} {time.monotonic()-start:.1f}s")
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def mixed_data(root, dataset, split):
    # 以完整采集场次留出，不让同一只手的其他相机视角泄漏到训练集。
    rows = json.loads((root / "interhand.json").read_text())
    selected = [r for r in rows if not r["holdout"]]
    extra = tensors({r["index"]: root / "interhand" / r["index"] for r in selected}, selected)
    print("InterHand train", len(selected), "held out", len(rows) - len(selected))
    return tuple(torch.cat(pair) for pair in zip(dataset, extra)), F.pad(split, (0, len(selected)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interhand", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = json.loads((args.root / "patches.json").read_text())
    paths = training_paths(args.root, data["count"])
    rows = [r for r in data["train"] if r["index"] in paths]
    split = torch.tensor([r["index"] >= 0.85 * data["count"] for r in rows])
    print("photos", len(set(r["index"] for r in rows)), "train", int((~split).sum()), "validation", int(split.sum()))
    dataset = tensors(paths, rows)
    prefix = "mixed-" if args.interhand else ""
    if args.interhand:
        dataset, split = mixed_data(args.root, dataset, split)
    models = {}
    variants = ("photo",) if args.interhand else ("photo", "lines")
    for name in variants:
        path = args.root / f"{prefix}{name}-{args.seed}.pt"
        models[name] = train(dataset, split, name == "photo", args.epochs, path, args.seed)
    test = data["test"]
    samples = tensors({int(p.stem): p for p in (args.eval_dir / "rgb").glob("*.jpg")}, test)
    for name, model in models.items():
        for row, score in zip(test, predict(model, samples, name == "photo").tolist()):
            row[name] = score
    images, lines, labels = samples
    control = mismatch_control(images, labels, lambda x: predict(models["photo"], (x, lines), True))
    print("mean correct with mismatched images", control)
    (args.root / f"{prefix}results-{args.seed}.json").write_text(json.dumps(test))


if __name__ == "__main__":
    main()
