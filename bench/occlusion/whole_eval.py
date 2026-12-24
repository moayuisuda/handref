"""同图、同指节对照。三维投影定位只作为诊断，不进入实际检测输入。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import features, mismatch_control, network, predict
from whole import WholeHand, dataset, read


def with_projection(rows, cameras, poses):
    projected = []
    for r in rows:
        i = r["index"]
        xy = np.asarray(poses[i]) @ np.asarray(cameras[i])[:2].T
        xy /= np.asarray(poses[i])[:, 2:]
        projected.append(query(r, xy))
    return projected


def query(row, xy):
    # 固定被询问的指节，不用另一种定位结果重新挑交点。不能据此测端到端召回率。
    return {k: row[k] for k in ("index", "finger", "b", "dz")} | {"points": xy.tolist()}


def groups(root, evaluation):
    free = read(root / "patches.json")["test"]
    paths = {int(p.stem): p for p in (evaluation / "rgb").glob("*.jpg")}
    yield "frei", paths, free
    yield "frei-oracle", paths, with_projection(free, read(evaluation / "evaluation_K.json"),
                                               read(evaluation / "evaluation_xyz.json"))
    held = [r for r in read(root / "interhand.json") if r["holdout"]]
    paths = {r["index"]: root / "interhand" / r["index"] for r in held}
    yield "interhand-oracle", paths, held
    truth = read(root / "truth.json")
    frames = read(root / "detections.json")["frames"]
    detected = {r["path"]: np.asarray(f["hands"][0]["image"])[:, :2]
                for r, f in zip(truth, frames, strict=True) if f["hands"]}
    paired = [r for r in held if "interhand/" + r["index"] in detected]
    yield "paired-oracle", paths, paired
    yield "paired-detected", paths, [query(r, detected["interhand/" + r["index"]]) for r in paired]
    for name, folder in (("interhand", root), ("hagrid", root / "hagrid")):
        paths = [folder / r["path"] for r in read(folder / "truth.json")]
        yield name, paths, read(folder / "external.json")


def stats(name, rows, predictions):
    front = torch.tensor([r["dz"] > 0 for r in rows])
    correct = (predictions > 0) == front
    print(name, f"{int(correct.sum())}/{len(rows)}",
          f"front {int(correct[front].sum())}/{int(front.sum())}",
          f"back {int(correct[~front].sum())}/{int((~front).sum())}")


@torch.no_grad()
def compare(path, groups_data, old):
    model = WholeHand()
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    print(path.stem, "parameters", sum(p.numel() for p in model.parameters()))
    for name, (rows, images, coords, local) in groups_data.items():
        print(name)
        # 正反两个方向分别计数，样本极不均衡时总准确率会产生误导。
        if "baseline" in rows[0]:
            stats("fit", rows, torch.tensor([r["baseline"] for r in rows]))
        if local is not None:
            stats("local", rows, predict(old, local, True))
        scores = model(images, coords)
        stats("whole", rows, scores)
        if name.startswith("paired-"):
            ring = [i for i, r in enumerate(rows) if r["finger"] == 3]
            stats("ring", [rows[i] for i in ring], scores[ring])
        # 通过固定骨架、打乱 RGB 检验视觉输入是否提供了额外证据。
        labels = torch.tensor([r["dz"] > 0 for r in rows])
        control = mismatch_control(images, labels, lambda x: model(x, coords))
        print("mismatched mean", round(float(control), 2))
        output = [dict(r, photo=score) for r, score in zip(rows, scores.tolist(), strict=True)]
        (path.parent / f"{name}-{path.stem}.json").write_text(json.dumps(output))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    samples = {}
    for name, paths, rows in groups(args.root, args.evaluation):
        local = features(paths, rows) if "segments" in rows[0] else None
        samples[name] = rows, *dataset([(paths[r["index"]], r) for r in rows]), local
    for path in args.models:
        seed = path.stem.split("-")[-1]
        old = network()
        old.load_state_dict(torch.load(args.root / f"mixed-photo-{seed}.pt", weights_only=True))
        compare(path, samples, old)


if __name__ == "__main__":
    main()
