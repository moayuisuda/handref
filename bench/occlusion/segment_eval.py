"""用两段指骨附近的可见像素判断遮挡。分别检验定位、分割和前后顺序。"""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from corpus import whole_training
from segment import FingerMask, finger_iou
from surfaces import official
from train import mismatch_control
from whole import SIZE, dataset, frame, segment_distances
from whole_eval import groups


def typical_radius(root):
    # width 是两根指骨半径之和。裁剪坐标范围为 [-1, 1]，因此归一化平均半径为 width / side。
    radii = [r["width"] / frame(np.asarray(r["points"]))[2]
             for _, r, held in whole_training(root) if not held and isinstance(r["index"], int)]
    return float(np.median(radii))


def overlap(xy, radius):
    # 两根骨段的软覆盖相乘，越靠近二者的像素权重越高。固定查询对时，即使检测点偏开也保留样本。
    axis = (torch.arange(SIZE) + .5) * (2 / SIZE) - 1
    pixels = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)
    distance = segment_distances(xy, pixels).sum(1)
    return (-distance.flatten(1) / (2 * radius**2)).softmax(1)


def vote_for_thumb(evidence, other):
    return evidence[:, 2] - evidence[torch.arange(len(other)), other]


def compare(name, rows, evidence, other):
    front = torch.tensor([r["dz"] > 0 for r in rows])
    vote = vote_for_thumb(evidence, other)
    correct = torch.where(front, vote > 0, vote < 0)
    # 交叠处也可能是掌心或第三根手指，单独统计能直接观察到目标之一的比例。
    winner = evidence.argmax(1)
    visible = ((winner == 2) | (winner == other)) & (vote != 0)
    for part, ids in [("all", torch.ones_like(front)), ("ring", other == 5)]:
        if part == "ring" and not name.startswith("paired"):
            continue
        def count(mask):
            return f"{int((mask & ids & correct).sum())}/{int((mask & ids).sum())}"
        print(name, part, count(ids), "front", count(front), "back", count(~front),
              "visible", count(visible), "ties", int(((vote == 0) & ids).sum()))
    if "baseline" in rows[0]:
        baseline = (torch.tensor([r["baseline"] for r in rows]) > 0) == front
        print("vs fit", int((~baseline & correct).sum()), "fixed", int((baseline & ~correct).sum()), "lost")
    return correct


def load(path):
    state = torch.load(path, weights_only=True)
    model = FingerMask(state["use_points"])
    model.load_state_dict(state["weights"])
    print(path.stem, "parameters", sum(p.numel() for p in model.parameters()))
    return model.eval()


@torch.inference_mode()
def evaluate(root, evaluation, archive, models):
    radius = typical_radius(root)
    print("radius (px)", radius * SIZE / 2)
    for name, paths, rows in groups(root, evaluation):
        rgb, xy = dataset([(paths[r["index"]], r) for r in rows])
        weights = overlap(xy, radius)
        other = torch.tensor([r["finger"] + 2 for r in rows])

        def pool(prob):
            return (prob.flatten(2) * weights[:, None]).sum(-1)

        if name.startswith("frei"):
            masks = [official(archive, r["index"], frame(np.asarray(r["points"]))) for r in rows]
            truth = torch.tensor(np.stack(masks), dtype=torch.long)
            ref = pool(F.one_hot(truth, 7).permute(0, 3, 1, 2).float())
            ref_correct = compare(name + "/official", rows, ref, other)
        for key, model in models.items():
            prob = torch.cat([model(x, y[:, :21]).softmax(1) for x, y in zip(rgb.split(64), xy.split(64))])
            if name == "frei":
                hist = torch.bincount((truth * 7 + prob.argmax(1)).flatten(), minlength=49).reshape(7, 7)
                iou = finger_iou(hist)
                print(key, "finger IoU", iou.tolist(), "mean", float(iou.mean()))
            correct = compare(name + "/" + key, rows, pool(prob), other)
            if name.startswith("frei"):
                print("errors with correct official vote", int((ref_correct & ~correct).sum()),
                      "both wrong", int((~ref_correct & ~correct).sum()))
            if name == "hagrid":
                labels = torch.tensor([r["dz"] > 0 for r in rows])
                def classify(images):
                    return vote_for_thumb(pool(model(images, xy[:, :21]).softmax(1)), other)
                print("mismatched mean", round(float(mismatch_control(rgb, labels, classify)), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("archive", type=Path, help="FreiHAND 评测包，含 evaluation/segmap")
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ZipFile(args.archive) as archive:
        evaluate(args.root, args.evaluation, archive, {p.stem: load(p) for p in args.models})
