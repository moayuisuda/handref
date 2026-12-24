import { Line3, Triangle, Vector3 } from 'three';

const origin = new Vector3();
const axis = new Vector3();
const segment = new Line3();
const face = new Triangle();
const candidate = new Vector3();
const simplex = Array.from({ length: 4 }, () => new Vector3());

/** 在两个凸包的差集上，取沿 axis 投影最小的点。 */
function support(a: readonly Vector3[], b: readonly Vector3[], out: Vector3): void {
  let lo = a[0], hi = b[0];
  let min = lo.dot(axis), max = hi.dot(axis);
  for (const p of a) {
    const d = p.dot(axis);
    if (d < min) { min = d; lo = p; }
  }
  for (const p of b) {
    const d = p.dot(axis);
    if (d > max) { max = d; hi = p; }
  }
  out.subVectors(lo, hi);
}

/**
 * GJK 距离：差集到原点的距离就是两凸包的间距。单形上的最近点给出上界，
 * 沿它投影得到分离距离下界。只返回已证实的间隙，相交时为 0。单位为米。
 */
export function convexGap(a: readonly Vector3[], b: readonly Vector3[]): number {
  axis.copy(simplex[0].subVectors(a[0], b[0]));
  let gap = 0;
  for (let step = 1; step <= 24; step++) {
    const distance = axis.length();
    if (distance < 1e-8) return 0;
    const next = simplex[Math.min(step, 3)];
    support(a, b, next);
    gap = Math.max(gap, next.dot(axis) / distance);
    if (distance - gap < 0.0001) break;
    const [p, q, r] = simplex;
    if (step === 1) segment.set(p, q).closestPointToPoint(origin, true, axis);
    else if (step === 2) face.set(p, q, r).closestPointToPoint(origin, axis);
    else {
      // 新点朝向原点，只需比较含新点的三个面，丢弃离最近面相对的顶点。
      let best = Infinity, discard = 0;
      for (let i = 0; i < 3; i++) {
        face.set(simplex[(i + 1) % 3], simplex[(i + 2) % 3], next).closestPointToPoint(origin, candidate);
        const d = candidate.lengthSq();
        if (d < best) { best = d; discard = i; axis.copy(candidate); }
      }
      simplex[discard].copy(next);
    }
  }
  return gap;
}
