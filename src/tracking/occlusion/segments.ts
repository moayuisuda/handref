import { Line3, Vector3 } from 'three';
import type { Girth } from '../../hand/girth';
import { LANDMARK_JOINTS } from '../../hand/skeleton';
import type { HandObservation } from '../geometry';

export function radius(widths: Girth[], lm: number) {
  const g = widths[LANDMARK_JOINTS[lm]];
  return (g.start + g.end) / 2;
}

// 两线段相交时取交点，否则最近点必在某一段端点。t、s 是在各自骨段上的比例。
function closest(a: Line3, b: Line3) {
  const u = a.delta(new Vector3()), v = b.delta(new Vector3());
  const cross = (x: Vector3, y: Vector3) => x.x * y.y - x.y * y.x;
  const d = cross(u, v);
  if (d !== 0) {
    const w = b.start.clone().sub(a.start);
    const t = cross(w, v) / d, s = cross(w, u) / d;
    if (t >= 0 && t <= 1 && s >= 0 && s <= 1) return { t, s, gap: 0 };
  }
  const pairs = [0, 1].flatMap(i => [
    { t: i, s: b.closestPointToPointParameter(a.at(i, new Vector3()), true) },
    { t: a.closestPointToPointParameter(b.at(i, new Vector3()), true), s: i },
  ]);
  return pairs.map(({ t, s }) => ({
    t, s, gap: a.at(t, new Vector3()).distanceTo(b.at(s, new Vector3())),
  })).sort((x, y) => x.gap - y.gap)[0];
}

// 同一手指弯曲后，指根与中节可能同时挡在拇指前面。先保留全部指段。
export function segmentPairs(o: HandObservation, widths: Girth[]) {
  const points = o.points.map(p => new Vector3(p.x * o.depth, p.y * o.depth, 0));
  const line = (i: number) => new Line3(points[i], points[i + 1]);
  const compare = (a: { ratio: number; t: number }, b: { ratio: number; t: number }) => a.ratio - b.ratio || b.t - a.t;
  return [5, 9, 13, 17].flatMap((root, i) => {
    return [root, root + 1, root + 2].map(b => {
      const { gap, t, s } = closest(line(3), line(b));
      const width = radius(widths, 3) + radius(widths, b);
      const center = at(points, 3, t).lerp(at(points, b, s), 0.5);
      return { b, t, s, width, ratio: gap / width, center, finger: i + 1 };
    });
  }).sort(compare);
}
export type Pair = ReturnType<typeof segmentPairs>[number];

export function at(p: Vector3[], i: number, t: number) {
  return p[i].clone().lerp(p[i + 1], t);
}
