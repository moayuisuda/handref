"""独立照片评测。区分从真值定位的分类结果和包含检测、拟合的结果。"""
import json
import sys
from pathlib import Path

import torch

from train import features, network, predict


root = Path(sys.argv[1])
torch.set_num_threads(1)
rows = json.loads((root / "external.json").read_text())
# 缺失标注的交叠帧也出分，避免用真值影响历史。分离帧仅用于重置。
paths = [root / r["path"] for r in json.loads((root / "truth.json").read_text())]
samples = features(paths, [r for r in rows if "segments" in r])
datasets = {"external": (rows, samples)}
if (root / "interhand.json").exists():
    held = [r for r in json.loads((root / "interhand.json").read_text()) if r["holdout"]]
    paths = {r["index"]: root / "interhand" / r["index"] for r in held}
    datasets["projected"] = held, features(paths, held)

for source in sys.argv[2:]:
    path = Path(source)
    model = network()
    model.load_state_dict(torch.load(path, weights_only=True))
    for name, (rows, samples) in datasets.items():
        regions = (r for r in rows if "segments" in r)
        for row, score in zip(regions, predict(model, samples, True).tolist(), strict=True):
            row["photo"] = score
        (root / f"{name}-{path.stem}.json").write_text(json.dumps(rows))
