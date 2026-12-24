import { MathUtils, Quaternion, Vector3 } from 'three';
import { JOINT_CONSTRAINTS } from './anatomy';
import type { RestRig } from './HandAsset';
import type { HandPose } from './pose';
import { FINGER_CHAINS, JOINT_COUNT, jointIndex, type Finger } from './skeleton';

/**
 * 关节角度：各可动关节的自由度（弧度）按 JOINT_DOFS 顺序排成的数组。
 * 预设手型、手动逐关节微调、摄像头拟合都使用这一种表示，自由度与活动范围统一取自解剖约束（anatomy.ts），
 * 由角度生成姿态也只有 poseFromAngles 这一处实现。
 *
 * 每种关节的自由度：
 *   - hinge：[屈曲]                        R = Rx(−flex)
 *   - saddle（掌指关节）：[屈曲, 侧摆]       R = Ry(spread) · Rx(−flex)
 *   - opposition（拇指腕掌）：[外展, 内收, 额外自转]，见 thumbBaseRotation
 * 屈曲绕局部 X 轴负向、侧摆绕局部 Y 轴（正值偏向拇指一侧），约定见 skeleton.ts。手腕（整手位姿）与固定关节没有关节角度。
 */
export type JointAngles = number[];

export type DofKind = 'hinge' | 'saddle' | 'opposition';

export interface JointDofs {
  joint: number;
  kind: DofKind;
  /** 在关节角度数组中的起始下标 */
  offset: number;
}

export const DOF_SIZE: Record<DofKind, number> = { hinge: 1, saddle: 2, opposition: 3 };

function buildDofs(): { dofs: JointDofs[]; lower: number[]; upper: number[] } {
  const dofs: JointDofs[] = [];
  const lower: number[] = [];
  const upper: number[] = [];
  const range = ([min, max]: readonly [number, number]) => {
    lower.push(MathUtils.degToRad(min));
    upper.push(MathUtils.degToRad(max));
  };
  for (let joint = 0; joint < JOINT_COUNT; joint++) {
    const c = JOINT_CONSTRAINTS[joint];
    if (c.kind === 'root' || c.kind === 'fixed') continue;
    dofs.push({ joint, kind: c.kind, offset: lower.length });
    if (c.kind === 'opposition') [c.lift, c.across, c.twist].forEach(range);
    else range(c.flex);
    if (c.kind === 'saddle') range(c.spread);
  }
  return { dofs, lower, upper };
}

const built = buildDofs();
export const JOINT_DOFS: readonly JointDofs[] = built.dofs;
/** 各自由度的活动范围（弧度） */
export const ANGLE_LOWER: readonly number[] = built.lower;
export const ANGLE_UPPER: readonly number[] = built.upper;
export const ANGLE_COUNT = ANGLE_LOWER.length;

/** 关节第一个自由度在关节角度数组中的下标 */
export function angleOffset(joint: number): number {
  const d = JOINT_DOFS.find((x) => x.joint === joint);
  if (!d) throw new Error(`关节 ${joint} 没有自由度`);
  return d.offset;
}

/** 一根手指的全部自由度在关节角度数组中的下标（从根到尖）；各手指的自由度互不重叠，合起来即全部自由度 */
export function fingerAngles(finger: Finger): number[] {
  const joints = FINGER_CHAINS[finger].map(jointIndex);
  return JOINT_DOFS.filter((d) => joints.includes(d.joint)).flatMap((d) =>
    Array.from({ length: DOF_SIZE[d.kind] }, (_, i) => d.offset + i),
  );
}

/** 静止姿态的关节角度（全 0） */
export const restAngles = (): JointAngles => new Array<number>(ANGLE_COUNT).fill(0);

/** 多组关节角度逐自由度取算术平均：各自由度的活动范围都在 ±180° 以内，不存在绕回 */
export function averageAngles(list: readonly JointAngles[]): JointAngles {
  return restAngles().map((_, i) => list.reduce((sum, angles) => sum + angles[i], 0) / list.length);
}

/**
 * 拇指腕掌关节相对静止姿态的旋转（弧度）：先外展 lift（绕 Y），再内收 across（绕 X 负向），
 * 最后掌骨绕自身轴旋前——旋前量随外展与内收联动（THUMB_PRONATION，对掌），twist 为联动之外的额外自转。
 */
export function thumbBaseRotation(out: Quaternion, lift: number, across: number, twist: number): Quaternion {
  const pronation = -(lift + across) * THUMB_PRONATION + twist;
  return out
    .setFromAxisAngle(AXIS_Y, lift)
    .multiply(q.setFromAxisAngle(AXIS_X, -across))
    .multiply(q.setFromAxisAngle(AXIS_Z, pronation));
}

/**
 * 关节角度 → 姿态（各关节局部旋转）。angles 从下标 start 起按 JOINT_DOFS 排列（拟合器的参数向量前面还有整手位姿）。
 * 手腕与固定关节取静止姿态，整手位姿由调用方另行设置。
 */
export function poseFromAngles(rig: RestRig, angles: ArrayLike<number>, out: HandPose, start = 0): HandPose {
  const rest = rig.localQuaternions;
  for (let j = 0; j < JOINT_COUNT; j++) out[j].copy(rest[j]);
  for (const { joint, kind, offset } of JOINT_DOFS) {
    const a = start + offset;
    const r = out[joint];
    if (kind === 'hinge') r.multiply(q.setFromAxisAngle(AXIS_X, -angles[a]));
    else if (kind === 'saddle') r.multiply(q.setFromAxisAngle(AXIS_Y, angles[a + 1])).multiply(q.setFromAxisAngle(AXIS_X, -angles[a]));
    else r.multiply(thumbBaseRotation(q2, angles[a], angles[a + 1], angles[a + 2]));
  }
  return out;
}

/**
 * 拇指腕掌关节内收、外展时掌骨随之绕自身轴旋前的比例（对掌，使指腹转向其余手指）。
 * 由数值搜索拟合：要求 OK 手势中拇指与食指指腹相对贴合。
 */
const THUMB_PRONATION = 1.2;

const AXIS_X = new Vector3(1, 0, 0);
const AXIS_Y = new Vector3(0, 1, 0);
const AXIS_Z = new Vector3(0, 0, 1);
const q = new Quaternion();
const q2 = new Quaternion();
