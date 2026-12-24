import { Vector3 } from 'three';

const d1 = new Vector3();
const d2 = new Vector3();
const r = new Vector3();
const c1 = new Vector3();
const c2 = new Vector3();

const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1);

/** 线段 p1q1 与 p2q2 之间的最短距离（求两线段上的最近点；线段退化为点时同样适用） */
export function segmentDistance(p1: Vector3, q1: Vector3, p2: Vector3, q2: Vector3): number {
  d1.subVectors(q1, p1);
  d2.subVectors(q2, p2);
  r.subVectors(p1, p2);
  const a = d1.lengthSq();
  const e = d2.lengthSq();
  const f = d2.dot(r);
  let s: number;
  let t: number;
  if (a < 1e-12 && e < 1e-12) return r.length();
  if (a < 1e-12) {
    s = 0;
    t = clamp01(f / e);
  } else {
    const c = d1.dot(r);
    if (e < 1e-12) {
      t = 0;
      s = clamp01(-c / a);
    } else {
      // 两条无限直线上的最近点参数：先截到第一条线段，再求第二条上的对应点并截断，必要时回代
      const b = d1.dot(d2);
      const denom = a * e - b * b;
      s = denom > 1e-12 ? clamp01((b * f - c * e) / denom) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp01(-c / a);
      } else if (t > 1) {
        t = 1;
        s = clamp01((b - c) / a);
      }
    }
  }
  c1.copy(p1).addScaledVector(d1, s);
  c2.copy(p2).addScaledVector(d2, t);
  return c1.distanceTo(c2);
}
