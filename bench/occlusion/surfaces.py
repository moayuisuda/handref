"""从 FreiHAND 训练表面生成逐指弱标注。官方逐指掩码只用于独立评测。"""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from corpus import whole_training
from whole import SIZE, affine, crop, detected_points, read


def vertices(archive, name, count, output):
    # 流式解析大数组，不在内存中保存数千万个 Python 浮点对象。
    target = np.lib.format.open_memmap(output, mode="w+", shape=(count, 778, 3), dtype=np.float32)
    with archive.open(name) as f:
        decoder = json.JSONDecoder()
        tail = ""
        i = 0
        while chunk := f.read(4 << 20):
            data = tail + chunk.decode("ascii")
            if not i:
                data = data.lstrip().removeprefix("[")
            k = 0
            while k < len(data):
                if data[k] in ", \r\n":
                    k += 1
                    continue
                try:
                    row, k = decoder.raw_decode(data, k)
                except json.JSONDecodeError:
                    break  # 最后一条记录跨越块边界
                target[i] = row
                i += 1
            tail = data[k:]
    if tail.strip() != "]" or i != count:
        raise ValueError(f"{name}: expected {count} shapes, got {i}")
    return target


def template(verts, joints):
    # 拓扑固定。用不同姿态下到各骨段的距离中位数确定顶点归属，避免握拳时串指。
    end = np.arange(1, 21)
    start = np.where(end % 4 == 1, 0, end - 1)
    # 拇指只有两节指骨。腕到指根及拇指的第一掌骨 (CMC 到 MCP) 都属于掌部。
    parts = np.where((start == 0) | (end == 2), 1, 2 + (end - 1) // 4)
    bone_dist, spacing = [], []
    for v, j in zip(verts, joints, strict=True):
        dv = v[:, None] - j[start]
        axis = j[end] - j[start]
        t = np.clip((dv * axis).sum(-1) / (axis * axis).sum(-1), 0, 1)
        bone_dist.append(np.linalg.norm(dv - t[..., None] * axis, axis=-1))
        distances = np.linalg.norm(v[:, None] - v, axis=-1)
        spacing.append(np.partition(distances, 4, axis=1)[:, 1:5].mean(1))
    labels = parts[np.median(bone_dist, 0).argmin(1)]
    # 将每个表面采样点铺成覆盖局部网格半对角线的小圆盘。
    return labels, np.median(spacing, 0) / np.sqrt(2)


def project(points, camera):
    return points @ camera[:2].T / points[:, 2:]


def raster(v, camera, transform, labels, radius):
    # 在裁剪后的像素坐标内做深度测试，只有距镜头最近的表面可见。
    axes, center, side = transform
    xy = ((project(v, camera) @ axes - center) / side + .5) * SIZE - .5
    r = radius * camera[0, 0] / v[:, 2] * SIZE / side
    n = int(np.ceil(r.max()))
    offset = np.arange(-n, n + 1)
    grid = np.stack(np.meshgrid(offset, offset), -1).reshape(-1, 2)
    px = np.rint(xy).astype(int)[:, None, :] + grid
    inside = (np.square(px - xy[:, None]).sum(-1) <= np.square(r[:, None]))
    idx, col = np.where(inside & ((px >= 0) & (px < SIZE)).all(-1))
    x, y = px[idx, col].T
    # 排序后的顶点编号作为深度序号，避免相同像素重复写入时依赖索引访问顺序。
    order = v[:, 2].argsort()
    buffer = np.full((SIZE, SIZE), len(v), dtype=np.int32)
    np.minimum.at(buffer, (y, x), order.argsort()[idx])
    return np.append(labels[order], 0)[buffer].astype(np.uint8)


def official(archive, i, transform):
    with Image.open(io.BytesIO(archive.read(f"evaluation/segmap/{i:08d}.png"))) as mask:
        raw = np.asarray(mask.transform((SIZE, SIZE), Image.Transform.AFFINE, affine(transform)))
    # 30~70 为拇指至小指，10/20 为手掌。其余非指部区域不参与逐指 IoU。
    return np.where((raw >= 30) & (raw <= 70), raw // 10 - 1, np.isin(raw, [10, 20])).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, help="从 FreiHAND 训练包生成顶点缓存")
    args = parser.parse_args()
    root, out = args.root, args.output
    joints = np.array(read(root / "training_xyz.json"), dtype=np.float32)
    cameras = np.array(read(root / "training_K.json"))
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "training_verts.npy"
    if args.archive:
        with ZipFile(args.archive) as archive:
            vertices(archive, "training_verts.json", len(joints), cache)
    verts = np.load(cache, mmap_mode="r")
    images = {r["index"]: (path, held) for path, r, held in whole_training(root) if isinstance(r["index"], int)}
    train = [i for i, (_, held) in images.items() if not held]
    ids = np.random.default_rng(42).choice(train, 128, replace=False)
    labels, radius = template(verts[ids], joints[ids])
    np.savez(out / "surface.npz", labels=labels, radius=radius)
    print("vertex counts", np.bincount(labels), flush=True)
    detected = detected_points(root)
    data = []
    for i, (path, held) in images.items():
        camera = cameras[i]
        points = detected.get(path.resolve(), project(joints[i], camera))
        rgb, coords, transform = crop(path, points)
        mask = raster(verts[i], camera, transform, labels, radius)
        data.append((rgb, coords, mask, held))
    np.savez(out / "samples.npz", **dict(zip(("images", "xy", "mask", "validation"), map(np.stack, zip(*data)))))
    print("prepared", len(data), flush=True)


if __name__ == "__main__":
    main()
