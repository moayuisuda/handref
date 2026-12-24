import { Bone, Group, Matrix4, Quaternion, Skeleton, SkinnedMesh, Vector3, type Material } from 'three';
import type { HandAsset, RestRig } from './HandAsset';
import { Thenar } from './thenar';
import { forwardKinematics } from './kinematics';
import { copyPose, createPose, type HandPose } from './pose';
import { CENTER_JOINTS, CENTER_RATIO, JOINT_COUNT, LANDMARK_JOINTS, PALM_LANDMARKS, WRIST, type HandSide } from './skeleton';

/** 手部在世界中的解剖坐标系，供视角预设、光照等使用 */
export interface HandFrame {
  /** 手腕 → 中指根，即手指方向 */
  fingers: Vector3;
  /** 手背朝向 */
  dorsal: Vector3;
  /** 指向拇指一侧 */
  radial: Vector3;
}

/**
 * 一只手的实例。场景层级：
 *   root（左手时 scale.x = -1 镜像）
 *     └ placement（以右手语义描述的位置与朝向）
 *         └ armature（平移使手部中心落在 placement 原点）
 *             └ 25 根关节骨 + 大鱼际辅助骨 + 蒙皮网格
 * 所有姿态计算都在右手空间完成，左手只是整体镜像，因此一套骨架数据即可驱动双手。
 */
export class HandModel {
  readonly root = new Group();
  readonly placement = new Group();
  readonly mesh: SkinnedMesh;
  /** 当前已应用的姿态 */
  readonly pose: HandPose;

  private readonly armature = new Group();
  private readonly bones: Bone[];
  private readonly thenar = new Thenar();
  private rig: RestRig;
  private readonly worldQ = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
  private readonly worldP = Array.from({ length: JOINT_COUNT }, () => new Vector3());

  constructor(asset: HandAsset, material: Material, readonly side: HandSide) {
    this.rig = asset.rig;
    this.pose = createPose(asset.rig);
    this.bones = Array.from({ length: JOINT_COUNT }, () => new Bone());
    this.mesh = new SkinnedMesh(asset.geometry, material);
    // 骨骼会让顶点超出静止包围球，手只有两只，直接关闭视锥剔除
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;

    this.armature.add(this.mesh, ...this.bones, this.thenar);
    this.placement.add(this.armature);
    this.root.add(this.placement);
    this.root.scale.x = side === 'left' ? -1 : 1;
    this.root.name = `hand-${side}`;

    // 绑定矩阵为单位阵：绑定逆矩阵本就定义在骨架根空间
    this.mesh.bind(new Skeleton([...this.bones, this.thenar], this.thenar.bindInverses(this.rig)), new Matrix4());
    this.applyPose(this.pose);
  }

  set material(material: Material) {
    this.mesh.material = material;
  }

  /** 换手模（体型、结构）：替换网格与静止骨架，保持当前姿态 */
  set body(asset: HandAsset) {
    this.rig = asset.rig;
    this.mesh.geometry = asset.geometry;
    this.mesh.updateMorphTargets();
    this.mesh.skeleton.boneInverses = this.thenar.bindInverses(this.rig);
    this.applyPose(this.pose);
  }

  /** 真人网格的唯一形变目标是骨感，其他类型没有该目标。 */
  set boniness(value: number) {
    if (this.mesh.geometry.morphAttributes.position) this.mesh.morphTargetInfluences![0] = value;
  }

  set visible(v: boolean) {
    this.root.visible = v;
  }

  get visible(): boolean {
    return this.root.visible;
  }

  /** 正向运动学：局部旋转 → 骨架根空间位姿，并把手部中心移到原点 */
  applyPose(pose: HandPose): void {
    if (pose !== this.pose) copyPose(this.pose, pose);
    forwardKinematics(this.rig, this.pose, this.worldQ, this.worldP);
    for (let i = 0; i < JOINT_COUNT; i++) {
      this.bones[i].position.copy(this.worldP[i]);
      this.bones[i].quaternion.copy(this.worldQ[i]);
    }
    this.thenar.follow(this.rig, this.worldQ[WRIST], this.worldP);
    const [a, b] = CENTER_JOINTS;
    this.armature.position.lerpVectors(this.worldP[a], this.worldP[b], CENTER_RATIO).negate();
  }

  jointWorldPosition(joint: number, target: Vector3): Vector3 {
    return this.bones[joint].getWorldPosition(target);
  }

  /** 由手腕与食指、中指掌指关节的世界坐标求解剖坐标系；镜像（左手）会翻转叉积方向，这里统一校正 */
  frame(): HandFrame {
    this.root.updateWorldMatrix(true, true);
    const at = (lm: number) => this.jointWorldPosition(LANDMARK_JOINTS[lm], new Vector3());
    const wrist = at(PALM_LANDMARKS.wrist);
    const middle = at(PALM_LANDMARKS.middle);
    const fingers = middle.clone().sub(wrist).normalize();
    const radial = at(PALM_LANDMARKS.index).sub(at(PALM_LANDMARKS.middle));
    radial.addScaledVector(fingers, -radial.dot(fingers)).normalize();
    // 右手：手掌法线 = radial × fingers 指向掌心，手背取反；左手镜像后方向相反
    const dorsal = new Vector3().crossVectors(fingers, radial);
    if (this.side === 'left') dorsal.negate();
    return { fingers, dorsal, radial };
  }
}
