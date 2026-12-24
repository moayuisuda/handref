import type { Vector2, Vector3 } from 'three';

/** 距离场基本形与组合（参见 Inigo Quilez 的距离函数整理） */

/**
 * 圆锥台：两端为半径 r1、r2 的球、侧面与两球相切。点 p 与端点 a、b 都用分量传入，避免逐点分配对象。
 */
export function roundCone(px: number, py: number, pz: number, a: Vector3, b: Vector3, r1: number, r2: number): number {
  const bax = b.x - a.x, bay = b.y - a.y, baz = b.z - a.z;
  const l2 = bax * bax + bay * bay + baz * baz;
  const rr = r1 - r2;
  const a2 = l2 - rr * rr;
  const il2 = 1 / l2;
  const pax = px - a.x, pay = py - a.y, paz = pz - a.z;
  const y = pax * bax + pay * bay + paz * baz;
  const z = y - l2;
  const qx = pax * l2 - bax * y, qy = pay * l2 - bay * y, qz = paz * l2 - baz * y;
  const x2 = qx * qx + qy * qy + qz * qz;
  const y2 = y * y * l2;
  const z2 = z * z * l2;
  const k = Math.sign(rr) * rr * rr * x2;
  if (Math.sign(z) * a2 * z2 > k) return Math.sqrt(x2 + z2) * il2 - r2;
  if (Math.sign(y) * a2 * y2 < k) return Math.sqrt(x2 + y2) * il2 - r1;
  return (Math.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1;
}

/** 平滑并集：k 为过渡圆角的尺度 */
export function smoothUnion(a: number, b: number, k: number): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

/** 平滑交集（b 取反即平滑差集） */
export function smoothIntersect(a: number, b: number, k: number): number {
  return -smoothUnion(-a, -b, k);
}

/** 圆角长方体：中心在原点、各轴半尺寸 hx、hy、hz，棱边圆角半径 r（不超过最小的半尺寸） */
export function roundBox(x: number, y: number, z: number, hx: number, hy: number, hz: number, r: number): number {
  const qx = Math.abs(x) - hx + r, qy = Math.abs(y) - hy + r, qz = Math.abs(z) - hz + r;
  const outside = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
  return outside + Math.min(Math.max(qx, qy, qz), 0) - r;
}

/** 平面三角形（顶点 a、b、c）的二维有符号距离，内部为负 */
export function triangle2D(px: number, py: number, a: Vector2, b: Vector2, c: Vector2): number {
  const edge = (p0: Vector2, p1: Vector2) => {
    const ex = p1.x - p0.x, ey = p1.y - p0.y;
    const vx = px - p0.x, vy = py - p0.y;
    const t = Math.min(Math.max((vx * ex + vy * ey) / (ex * ex + ey * ey), 0), 1);
    const qx = vx - ex * t, qy = vy - ey * t;
    return { distSq: qx * qx + qy * qy, cross: vx * ey - vy * ex };
  };
  const s = Math.sign((b.x - a.x) * (a.y - c.y) - (b.y - a.y) * (a.x - c.x));
  const edges = [edge(a, b), edge(b, c), edge(c, a)];
  const distSq = Math.min(...edges.map((e) => e.distSq));
  const inside = Math.min(...edges.map((e) => s * e.cross));
  return -Math.sqrt(distSq) * Math.sign(inside);
}
