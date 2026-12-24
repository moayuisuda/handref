import type { Quaternion, Vector3 } from 'three';
import type { RestRig } from './HandAsset';
import type { HandPose } from './pose';
import { JOINT_COUNT, PARENT } from './skeleton';

/** 正向运动学：局部旋转 → 骨架根空间中每个关节的朝向与位置（骨长取自静止骨架） */
export function forwardKinematics(rig: RestRig, pose: HandPose, worldQ: Quaternion[], worldP: Vector3[]): void {
  for (let i = 0; i < JOINT_COUNT; i++) {
    const p = PARENT[i];
    if (p < 0) {
      worldQ[i].copy(pose[i]);
      worldP[i].copy(rig.localOffsets[i]);
    } else {
      worldQ[i].multiplyQuaternions(worldQ[p], pose[i]);
      worldP[i].copy(rig.localOffsets[i]).applyQuaternion(worldQ[p]).add(worldP[p]);
    }
  }
}
