"""整手与局部实验共用相同照片和训练、验证划分。"""
import json
from pathlib import Path


def training_paths(root, count):
    paths = {}
    for path in sorted((root / "training/rgb").glob("*.jpg")):
        paths.setdefault(int(path.stem) % count, path)
    return paths


def whole_training(root):
    data = json.loads((root / "patches.json").read_text())
    paths = training_paths(root, data["count"])
    for r in data["train"]:
        i = r["index"]
        if i in paths:
            yield paths[i], r, i >= 0.85 * data["count"]
    for r in json.loads((root / "interhand.json").read_text()):
        if not r["holdout"]:
            yield root / "interhand" / r["index"], r, False


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1]).resolve()
    output = root / "whole-detections"
    output.mkdir(exist_ok=True)
    # 每图只检测一次。FreiHAND 同浏览器评测在四边补半幅灰色画布。
    files = {str(path): 112 if isinstance(r["index"], int) else 0 for path, r, _ in whole_training(root)}
    manifest = [dict(path=path, pad=pad) for path, pad in files.items()]
    (output / "truth.json").write_text(json.dumps(manifest))
    print(len(files), "training and validation images")
