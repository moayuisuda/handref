import type { Quaternion } from 'three';

/**
 * 两个朝向相差的角度（弧度），由四元数之差的长度得到。
 * Quaternion.angleTo 用反余弦，在 0 附近把舍入误差放大成平方根：单精度的两个相同朝向会算出 3e-4 弧度
 */
export function angleBetween(a: Quaternion, b: Quaternion): number {
  // q 与 −q 是同一个朝向
  const sign = a.dot(b) < 0 ? -1 : 1;
  const chord = Math.hypot(a.x - sign * b.x, a.y - sign * b.y, a.z - sign * b.z, a.w - sign * b.w);
  return 4 * Math.asin(Math.min(chord / 2, 1));
}
