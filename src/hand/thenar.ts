import { Bone, Quaternion, Vector3 } from 'three';
import type { RestRig } from './HandAsset';
import { FINGER_CHAINS, JOINT_COUNT, WRIST, jointIndex } from './skeleton';

const mcp = jointIndex(FINGER_CHAINS.thumb[1]);

/**
 * 大鱼际跨过腕掌关节。若皮肤绕该关节刚性旋转，对掌时靠腕的一端会反向翘出掌缘。
 * 用腕到拇指掌指关节的连线驱动软组织，远端随指根移动，近端按原蒙皮权重过渡到腕部。
 * 辅助骨只供真人网格使用，不进入关节链或追踪关键点。
 */
export class Thenar extends Bone {
  static readonly index = JOINT_COUNT;
  private readonly wristDelta = new Quaternion();
  private readonly rest = new Vector3();
  private readonly posed = new Vector3();

  bindInverses(rig: RestRig) {
    return [...rig.boneInverses, rig.boneInverses[mcp]];
  }

  follow(rig: RestRig, wrist: Quaternion, points: Vector3[]): void {
    // 先随整只手转动，再取连线的最短摆动，避免把拇指自身的扭转传给掌缘。
    this.wristDelta.copy(rig.quaternions[WRIST]).invert().premultiply(wrist);
    this.rest.subVectors(rig.positions[mcp], rig.positions[WRIST]).applyQuaternion(this.wristDelta).normalize();
    this.posed.subVectors(points[mcp], points[WRIST]).normalize();
    this.position.copy(points[mcp]);
    this.quaternion.setFromUnitVectors(this.rest, this.posed).multiply(this.wristDelta).multiply(rig.quaternions[mcp]);
  }
}
