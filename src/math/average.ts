import type { Quaternion } from 'three';

/**
 * 多个旋转取平均：四元数先对齐到同一半球（q 与 −q 表示同一旋转）再求和归一化，
 * 对彼此接近的旋转是很好的平均近似。
 */
export function averageQuaternions(quaternions: readonly Quaternion[], out: Quaternion): Quaternion {
  const ref = quaternions[0];
  out.set(0, 0, 0, 0);
  for (const q of quaternions) {
    const sign = q.dot(ref) < 0 ? -1 : 1;
    out.set(out.x + sign * q.x, out.y + sign * q.y, out.z + sign * q.z, out.w + sign * q.w);
  }
  return out.normalize();
}
