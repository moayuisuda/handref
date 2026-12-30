import { Quaternion, Vector3 } from 'three';
import type { HandSide } from '../hand/skeleton';
import type { Figure } from './figures';
import { settle, type Support } from './stool';

/**
 * 人体骨架：关节命名、父子层级与正向运动学。各种人台共用这一副骨架，各关节的静止位置随体型不同，见 figures.ts。
 *
 * 人体空间（米）：Y 向上，人面朝 +Z，人的左侧在 +X；高度按站立时离地的高度。
 * 静止姿态：直立、双臂自然下垂（掌心朝向大腿、拇指朝前）、两脚平踩、朝前，各关节的静止朝向都与人体空间一致（单位旋转），
 * 关节角度直接按人体空间的轴定义（joints.ts）。
 * 手臂、腿只写右侧，左侧沿 X 镜像得到：位置 x 取反，局部旋转按 mirrorRotation 镜像，同一组角度在两侧含义相同。
 * 骨盆是根；胸廓绕腰椎（chest 关节）弯曲、侧弯、扭转，腿从髋关节摆动。
 * 人台没有头，只有全身人台有手，手指不单独动。颈根、手腕、脚尖是躯干、前臂、脚的末端（拖动它们来摆姿势，见 reach.ts）。
 */

export const CENTRAL_JOINTS = ['pelvis', 'chest', 'neck'] as const;
export type CentralJoint = (typeof CENTRAL_JOINTS)[number];
export const ARM_JOINTS = ['shoulder', 'elbow', 'wrist'] as const;
export const LEG_JOINTS = ['hip', 'knee', 'ankle', 'toe'] as const;
export type LegJoint = (typeof LEG_JOINTS)[number];
export type LimbJoint = (typeof ARM_JOINTS | typeof LEG_JOINTS)[number];
export type TorsoJointName = CentralJoint | LimbJoint;
export const SIDES: readonly HandSide[] = ['right', 'left'];

export function limbName(joint: LimbJoint, side: HandSide): string {
  return `${joint}-${side}`;
}

/** 全部关节名，顺序即骨骼数组下标顺序；父关节总在子关节之前，便于正向运动学顺序遍历 */
export const TORSO_JOINTS: readonly string[] = [
  ...CENTRAL_JOINTS,
  ...[ARM_JOINTS, LEG_JOINTS].flatMap((limb) => SIDES.flatMap((side) => limb.map((joint) => limbName(joint, side)))),
];
export const TORSO_JOINT_COUNT = TORSO_JOINTS.length;

export const torsoJoint = (name: string): number => {
  const i = TORSO_JOINTS.indexOf(name);
  if (i < 0) throw new Error(`未知关节: ${name}`);
  return i;
};

export const PELVIS = 0;

const PARENT_NAME: Record<TorsoJointName, TorsoJointName | null> = {
  pelvis: null,
  chest: 'pelvis',
  neck: 'chest',
  shoulder: 'chest',
  elbow: 'shoulder',
  wrist: 'elbow',
  hip: 'pelvis',
  knee: 'hip',
  ankle: 'knee',
  toe: 'ankle',
};

/** 关节的左右；躯干、头颈为 null */
export const JOINT_SIDE: readonly (HandSide | null)[] = TORSO_JOINTS.map((name) => (name.includes('-') ? (name.split('-')[1] as HandSide) : null));

/** 去掉左右后缀的关节名 */
export const baseName = (joint: number): TorsoJointName => TORSO_JOINTS[joint].split('-')[0] as TorsoJointName;

/** 腿上的关节 */
export const isLegJoint = (joint: number): boolean => (LEG_JOINTS as readonly string[]).includes(baseName(joint));

export const TORSO_PARENT: readonly number[] = TORSO_JOINTS.map((_, i) => {
  const parent = PARENT_NAME[baseName(i)];
  if (parent === null) return -1;
  return torsoJoint((CENTRAL_JOINTS as readonly string[]).includes(parent) ? parent : limbName(parent as LimbJoint, JOINT_SIDE[i]!));
});

/** 每个关节的第一个子关节（末端没有，为 -1） */
export const TORSO_CHILD: readonly number[] = TORSO_JOINTS.map((_, i) => TORSO_PARENT.indexOf(i));

export function mirrorX(v: Vector3): Vector3 {
  return v.set(-v.x, v.y, v.z);
}

/** 沿 X 镜像一个旋转（S·R·S，S 为 X 取反）：绕 X 的分量不变，绕 Y、Z 的分量反向 */
export function mirrorRotation(q: Quaternion): Quaternion {
  return q.set(q.x, -q.y, -q.z, q.w);
}

/** 一种体型在一个姿态下，各关节在人体空间中的朝向与位置 */
export interface TorsoFrames {
  readonly figure: Figure;
  q: Quaternion[];
  p: Vector3[];
  /** 坐着时身下的凳子有多高（凳面离地，米，见 stool.ts）；不坐为 0 */
  stool: number;
  /** 圆柱上方使用长方形坐板。 */
  board: boolean;
  /** 已经坐稳，调腿时不再按脚底和凳面之间的距离摆放。 */
  fixedSeat: boolean;
}

export const createFrames = (figure: Figure): TorsoFrames => ({
  figure,
  q: Array.from({ length: TORSO_JOINT_COUNT }, () => new Quaternion()),
  p: Array.from({ length: TORSO_JOINT_COUNT }, () => new Vector3()),
  stool: 0,
  board: false,
  fixedSeat: false,
});

/** 静止姿态，原地不动（不落到地上）：形体、腿的网格都在它上面定义 */
export function restFrames(figure: Figure): TorsoFrames {
  const frames = createFrames(figure);
  frames.p.forEach((p, j) => p.copy(figure.rest[j]));
  return frames;
}

export function copyFrames(from: TorsoFrames, to: TorsoFrames): TorsoFrames {
  from.q.forEach((q, j) => to.q[j].copy(q));
  from.p.forEach((p, j) => to.p[j].copy(p));
  to.stool = from.stool;
  to.board = from.board;
  to.fixedSeat = from.fixedSeat;
  return to;
}

/** 正向运动学：各关节局部旋转 → 人体空间中的朝向与位置（骨头的长短取自 out 的体型）。有腿的人台踩在地上或坐在凳子上：骨盆的高度由姿势得到（stool.ts） */
export function torsoForwardKinematics(pose: readonly Quaternion[], out: TorsoFrames, allowStool: Support = true): TorsoFrames {
  articulate(pose, out);
  return out.figure.grounded ? settle(out, allowStool) : out;
}

/** 只沿骨架计算位姿。微调在固定骨盆下求解，地台、凳面只用于最终摆放。 */
export function articulate(pose: readonly Quaternion[], out: TorsoFrames): TorsoFrames {
  const { offsets } = out.figure;
  out.stool = 0;
  out.board = false;
  out.fixedSeat = false;
  for (let i = 0; i < TORSO_JOINT_COUNT; i++) {
    const parent = TORSO_PARENT[i];
    if (parent < 0) {
      out.q[i].copy(pose[i]);
      out.p[i].copy(offsets[i]);
    } else {
      out.q[i].multiplyQuaternions(out.q[parent], pose[i]);
      out.p[i].copy(offsets[i]).applyQuaternion(out.q[parent]).add(out.p[parent]);
    }
  }
  return out;
}

/**
 * 两个姿态之间插值：share 从 0（from）到 1（to）。插值的是各关节相对父关节的转动，位置由正向运动学求出：
 * 直接插值位置时骨头会变短，上臂与前臂在肘部脱开
 */
export function interpolateFrames(from: TorsoFrames, to: TorsoFrames, share: number, out: TorsoFrames): TorsoFrames {
  if (to.fixedSeat && share === 1) return copyFrames(to, out);
  between.forEach((q, i) => q.slerpQuaternions(localRotation(from, i, start), localRotation(to, i, end), share));
  const origin = out.figure.rest[PELVIS].z;
  // 还在从凳前落座时按脚底摆放。坐稳后插值也要沿用座位，不能逐帧按脚的位置重新算凳高。
  if (to.fixedSeat && from.p[PELVIS].z === to.p[PELVIS].z) {
    return torsoForwardKinematics(between, out, {
      pelvisY: from.p[PELVIS].y + (to.p[PELVIS].y - from.p[PELVIS].y) * share,
      stool: from.stool + (to.stool - from.stool) * share,
      board: to.board,
    });
  }
  // 两端都不坐凳时，屈膝途中即使经过坐姿也不能升起凳面。
  torsoForwardKinematics(between, out, to.board ? 'board' : from.stool > 0 || to.stool > 0);
  // 从凳前往后坐时，骨盆有额外的水平位移。凳面从起步就固定在身后。
  if (from.p[PELVIS].z !== origin || to.p[PELVIS].z !== origin) {
    const dz = (from.p[PELVIS].z - origin) * (1 - share) + (to.p[PELVIS].z - origin) * share;
    for (const p of out.p) p.z += dz;
    out.stool = from.stool * (1 - share) + to.stool * share;
  }
  return out;
}

/** 位姿 → 各关节局部旋转，与 articulate 相反 */
export function localPose(frames: TorsoFrames, out: Quaternion[]): Quaternion[] {
  out.forEach((q, i) => localRotation(frames, i, q));
  return out;
}

/** 一个关节相对父关节的转动 */
function localRotation({ q }: TorsoFrames, joint: number, out: Quaternion): Quaternion {
  const parent = TORSO_PARENT[joint];
  return parent < 0 ? out.copy(q[joint]) : out.copy(q[parent]).invert().multiply(q[joint]);
}

const between = TORSO_JOINTS.map(() => new Quaternion());
const start = new Quaternion();
const end = new Quaternion();
