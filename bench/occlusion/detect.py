"""对已整理的公开照片离线运行 HandRef 同款 .task 模型。"""
import json
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np

root = Path(sys.argv[1])
files = json.loads((root / "truth.json").read_text())
vision = mp.tasks.vision
options = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=sys.argv[2]), num_hands=1)
frames = []
with vision.HandLandmarker.create_from_options(options) as detector:
    for index, sample in enumerate(files):
        image = mp.Image.create_from_file(str(root / sample["path"]))
        pad = sample.get("pad", 0)
        if pad:
            rgb = np.pad(image.numpy_view(), ((pad, pad), (pad, pad), (0, 0)), constant_values=128)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        h, w = image.height, image.width
        result = detector.detect(image)
        hands = []
        for points, classes in zip(result.hand_landmarks, result.handedness):
            category = classes[0]
            hands.append(dict(side=category.category_name.lower(), score=category.score,
                              image=[[p.x * w, p.y * h, p.z * w] for p in points]))
        if index % 500 == 0:
            print(index, "/", len(files), flush=True)
        frames.append(dict(time=index, hands=hands, width=w, height=h))
print("detected", sum(bool(f["hands"]) for f in frames), "/", len(files))
(root / "detections.json").write_text(json.dumps(dict(frames=frames)))
