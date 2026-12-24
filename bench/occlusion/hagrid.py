"""用官方剪刀手类别的检测框裁手，只记录手部图和独立的目测标签。"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

source, root = map(Path, sys.argv[1:])
orders = json.loads(Path(__file__).with_name("peace-order.json").read_text())
labels = {}
for split in ("train", "val", "test"):
    labels.update(json.loads((source / "annotations" / split / "peace.json").read_text()))

users = set()
truth = []
(root / "hands").mkdir(parents=True, exist_ok=True)
for name, order in orders.items():
    row = labels[name]
    if row["user_id"] in users:
        raise ValueError("测试集包含重复人物")
    users.add(row["user_id"])
    with Image.open(source / "peace" / f"{name}.jpg") as image:
        im = ImageOps.exif_transpose(image).convert("RGB")
    x, y, w, h = row["bboxes"][row["labels"].index("peace")]
    x, y = (x + w / 2) * im.width, (y + h / 2) * im.height
    half = 0.7 * max(w * im.width, h * im.height)
    hand = im.crop((round(x-half), round(y-half), round(x+half), round(y+half)))
    hand.thumbnail((640, 640))
    path = f"hands/{name}.png"
    hand.save(root / path)
    truth.append(dict(path=path, finger=3, order=order))
(root / "truth.json").write_text(json.dumps(truth))
