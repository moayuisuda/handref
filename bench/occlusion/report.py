"""同一组照片比较基线、线段、线段加照片、纠错及融合。"""
import json
import math
import sys


def report(rows, group):
    if not rows:
        return
    if "baseline" not in rows[0]:
        print(group, "photo", sum(r["photo"] * r["dz"] > 0 for r in rows), "/", len(rows))
        return
    base = [r["baseline"] > 0 for r in rows]
    actual = [r["dz"] > 0 for r in rows]
    print(group, len(rows), "front", sum(actual))
    print("method       correct  fixed broken")
    # 只测试预先确定的阈值。sigmoid 分数没有经过概率校准。
    threshold = math.log(0.95 / 0.05)
    for name in ("baseline", "lines", "photo", "selective", "candidates", "combined"):
        if name == "lines" and "lines" not in rows[0]:
            continue

        def vote(r, original):
            if name == "selective":
                return r["photo"] > 0 if abs(r["photo"]) >= threshold else original
            if name in ("candidates", "combined"):
                if r["margin"] is None:
                    return original
                # 与轮廓实验同样的独立观测假设，拟合代价近似 -2 log P。
                return r["margin"] + (2 * r["photo"] if name == "combined" else 0) > 0
            return r[name] > 0

        correct = [vote(r, b) == a for r, b, a in zip(rows, base, actual)]
        fixed = sum(c and b != a for c, b, a in zip(correct, base, actual))
        broken = sum(not c and b == a for c, b, a in zip(correct, base, actual))
        print(f"{name:12} {sum(correct):7} {fixed:6} {broken:6}")


for path in sys.argv[1:]:
    with open(path) as stream:
        test = json.load(stream)
    print(path)
    report(test, "all")
    if not all(r["finger"] == 3 for r in test):
        report([r for r in test if r["finger"] == 3], "ring")
    report([r for r in test if r["finger"] == 3 and r["dz"] > 0], "ring, thumb in front")
    report([r for r in test if r["finger"] == 3 and r["dz"] < 0], "ring, thumb behind")
