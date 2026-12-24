import { Vector3 } from 'three';

/** 点绕着上一个关节转，离那个关节的距离不变，总在一个球面上。走过这一段长度的这一比例才转到球面的另一侧，不会突然甩过去 */
const EASE = 0.25;
/** 点比上一个关节远离镜头超过这一段长度的这一比例，才算一开始就在背面 */
const BEHIND = 0.4;

/**
 * 直接拖圆点时，点该去的位置：指针的视线（从 eye 经过 pointer）与球面有一前一后两个交点，腿部保持按下时所在的一侧，避免横拖脚踝时突然抬腿。
 * 手臂向上拖时优先往身前抬，明显在背面时才留在背面。视线落在球外时，为球面上离它最近的点。
 * at、pivot：开始拖动时点与上一个关节的位置（人体空间，米）
 */
export function follow(at: Vector3, pivot: Vector3, eye: Vector3, pointer: Vector3, preferFront = false): Vector3 {
  const from = at.clone().sub(pivot);
  const length = from.length();
  const sight = pointer.clone().sub(eye).normalize();
  const depth = from.dot(at.clone().sub(eye).normalize());
  const behind = depth > (preferFront ? BEHIND * length : 0);
  // 视线上离 pivot 最近的点
  const to = pointer.clone().sub(pivot);
  to.addScaledVector(sight, -to.dot(sight));
  const gap = to.length();
  if (gap < length) to.addScaledVector(sight, (behind ? 1 : -1) * Math.sqrt(length ** 2 - gap ** 2));
  const eased = depth > 0 && !behind ? Math.min(pointer.distanceTo(at) / (length * EASE), 1) : 1;
  return from.lerp(to.setLength(length), eased).setLength(length).add(pivot);
}
