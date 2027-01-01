import { Ray, Vector3 } from 'three';
import { bodyParts } from '../torso/bodyShape';
import { meets, union, type PartSet } from '../torso/partSet';
import type { TorsoFrames } from '../torso/skeleton';

/**
 * 在缝合后的绑定姿态，找出分开包覆的肢体。对共用根部的两段，从一条骨轴走到另一条，
 * 必须先从布内穿出、再从布外穿入。共用一个下摆时，两轴间没有这样的夹层。
 * 只在穿衣时测量，弯曲后两层布即使贴合也不改变包覆关系。
 */
export function wrappedLimbs({ figure, p }: TorsoFrames, positions: Float32Array, index: Uint32Array): PartSet {
  const { presses, joints } = bodyParts(figure);
  let wrapped = 0;
  for (const { one, other, joined } of presses) {
    if (!joined) continue;
    const left = joints.find((j) => meets(j.distal, one))!;
    const right = joints.find((j) => meets(j.distal, other))!;
    const from = p[left.bend], to = p[right.bend];
    const ray = new Ray(from, new Vector3().subVectors(to, from).normalize());
    const a = new Vector3(), b = new Vector3(), c = new Vector3(), hit = new Vector3();
    const length = from.distanceTo(to);
    let exit = length, enter = 0;
    for (let i = 0; i < index.length; i += 3) {
      a.fromArray(positions, 3 * index[i]);
      b.fromArray(positions, 3 * index[i + 1]);
      c.fromArray(positions, 3 * index[i + 2]);
      if (!ray.intersectTriangle(a, b, c, false, hit)) continue;
      const d = hit.distanceTo(from);
      if (d >= length) continue;
      if (b.sub(a).cross(c.sub(a)).dot(ray.direction) > 0) exit = Math.min(exit, d);
      else enter = Math.max(enter, d);
    }
    if (exit < enter) wrapped = union(wrapped, union(one, other));
  }
  return wrapped;
}
