"""离线对照。只用当时及之前的观测选前后顺序，不向网站提供预测。"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

NORMAL = NormalDist()
CLEAR = NORMAL.inv_cdf(0.975)


def depth_score(measurement, pair):
    # 两个可行姿势下，假设相对深度误差服从相同高斯分布，比较观测的对数似然。
    raw = measurement["raw"]
    return ((raw - pair["back"]) ** 2 - (raw - pair["front"]) ** 2) / (2 * measurement["sigma"] ** 2)


def replay(rows):
    previous = {}
    for r in rows:
        # 单张照片互相独立。视频在换手、换镜头或断帧时由数据准备阶段重建 track。
        past = None
        if r.get("track"):
            key = r["track"], r["finger"]
            past = previous.get(key)
            previous[key] = r
            # 同一根长指可以在多个位置与拇指交叉，换指节后不能继承另一个交点的顺序。
            if past and past["b"] != r["b"]:
                past = None
        if "segments" not in r:
            continue

        r["start"] = "initial" if past is None else "approach"
        if r["margin"] is None:
            # 两次拟合没有得到相反顺序，无法做候选间的选择，单独统计。
            r["fusion"] = r["history"] = r["gated"] = r["baseline"]
            continue

        r["fusion"] = depth_score(r, r)
        if "photo" in r:
            r["fusion"] += r["photo"]
        r["history"] = r["fusion"]
        if past is not None:
            if "history" in past and past["margin"] is not None:
                r["history"] += past["history"]
                r["start"] = past["start"]
            elif "segments" not in past:
                # 只带入交叠之前最后一帧的深度，分离前更早的判断失效。
                r["history"] += depth_score(past, r)

        # 独立对照：相对深度 95% 区间跨零时，比较前后两侧的概率质量并加入局部图像。
        if "photo" not in r:
            continue
        z = r["raw"] / r["sigma"]
        r["gated"] = r["baseline"] if abs(z) >= CLEAR else r["photo"] + math.log(NORMAL.cdf(z) / NORMAL.cdf(-z))


def report(rows):
    tested = [r for r in rows if r["dz"] is not None]
    if not tested:
        counts = defaultdict(list)
        for r in rows:
            if "history" in r:
                counts[r["b"]].append(r)
        for b, samples in sorted(counts.items()):
            print("segment", b, "N", len(samples), "front (raw / fit / history)",
                  *(sum(r[k] > 0 for r in samples) for k in ("raw", "baseline", "history")))
        return
    print("N", len(tested), "front", sum(r["dz"] > 0 for r in tested),
          "infeasible", sum(r["margin"] is None for r in tested))
    print("method correct front back fixed broken")
    for name in ("baseline", "photo", "fusion", "gated", "history"):
        correct = [r for r in tested if r[name] * r["dz"] > 0]
        front = sum(r["dz"] > 0 for r in correct)
        fixed = sum(r["baseline"] * r["dz"] <= 0 for r in correct)
        broken = sum(r["baseline"] * r["dz"] > 0 and r[name] * r["dz"] <= 0 for r in tested)
        print(name, len(correct), front, len(correct) - front, fixed, broken)
    if any(r.get("track") for r in tested):
        for start in ("initial", "approach"):
            group = [r for r in tested if r["start"] == start]
            print(start, "tracks", len({r["track"] for r in group}), "pairs", len(group),
                  "history correct", sum(r["history"] * r["dz"] > 0 for r in group))


def projected(rows):
    # 仅检验连续图像本身。定位来自标注，不把该结果当作真实检测下的准确率。
    tracks = defaultdict(list)
    for r in rows:
        path = Path(r["index"])
        tracks[path.parent, r["b"]].append((int(path.stem.removeprefix("image")), r))
    for track in tracks.values():
        last = None
        for frame, r in sorted(track):
            if last is None or frame != last + 18:
                total = 0
            total += r["photo"]
            r["sum"] = total
            last = frame
    print("projected", len(rows), "single / history",
          *(sum(r[k] * r["dz"] > 0 for r in rows) for k in ("photo", "sum")))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        samples = json.loads(Path(path).read_text())
        if isinstance(samples[0]["index"], str):
            projected(samples)
        else:
            replay(samples)
            report(samples)
