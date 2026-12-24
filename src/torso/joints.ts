import { MathUtils, Quaternion, Vector3 } from 'three';
import { JOINT_SIDE, TORSO_JOINT_COUNT, baseName, mirrorRotation, type TorsoJointName } from './skeleton';

/**
 * 人体关节角度：各关节的自由度（弧度）按 TORSO_DOFS 顺序排成的数组。预设与微调都用这一种表示，
 * 由角度生成姿态只有 torsoPoseFromAngles 一处实现。
 *
 * 每个自由度是绕人体空间某根轴（关节静止朝向与人体空间一致，见 skeleton.ts）的转角，正值的含义按右侧写：
 *   - 摆动类：同一关节的各摆动分量合成一个旋转向量（指数映射）。大幅度组合（如手臂上举）也连续、没有万向节锁；
 *   - 自转类（躯干扭转、上臂与大腿内旋、前臂旋前）：摆动之后绕骨骼自身轴（Y）转动。
 * 左侧的局部旋转是右侧的镜像（mirrorRotation），同一组数值在两侧是对称的动作。
 */
export type TorsoAngles = number[];

/** 自由度的名称，界面文案按它取（i18n.ts 的 garment.dofs） */
export type TorsoDofKey = 'flexion' | 'lateral' | 'twist' | 'forward' | 'sideways' | 'rotation' | 'pronation' | 'dorsiflexion';

interface DofSpec {
  key: TorsoDofKey;
  axis: 0 | 1 | 2;
  sign: 1 | -1;
  /** 活动范围（度） */
  range: [number, number];
  /** 在摆动之后绕骨骼自身轴转动 */
  twist?: boolean;
}

const X = 0, Y = 1, Z = 2;

/** 躯干：前屈（绕 X，上端朝前）、侧弯（绕 Z，上端偏向人的右侧） */
const central = (flexion: [number, number], lateral: [number, number]): DofSpec[] => [
  { key: 'flexion', axis: X, sign: 1, range: flexion },
  { key: 'lateral', axis: Z, sign: 1, range: lateral },
];

/**
 * 各关节的自由度（右侧）。手臂静止时竖直向下：
 *   前抬 = 绕 X 负向（远端朝前），侧抬 = 绕 Z 负向（远端朝人的右侧，即外侧），内旋 = 绕 Y 正向（前面转向身体中线）；
 *   肘弯曲朝前；前臂旋前使掌心转向后方。腿静止时同样竖直向下，髋的写法与肩相同；膝弯曲朝后；勾脚抬起脚尖，再绕脚底法线内收前掌。
 * 手腕、脚尖是末端，颈部随胸廓转动，都没有自由度
 */
const JOINT_DOF_SPECS: Record<TorsoJointName, DofSpec[]> = {
  // 骨盆相对地面：坐下时往后倾，重心放在一条腿上时向另一侧斜。它是根，不扭转（转的是镜头）
  pelvis: central([-40, 40], [-25, 25]),
  // 胸廓相对骨盆（腰椎）：前屈、后仰、侧弯，再绕自身的 Y 扭转（前面转向人的左侧）
  chest: [...central([-45, 75], [-40, 40]), { key: 'twist', axis: Y, sign: 1, range: [-60, 60], twist: true }],
  neck: [],
  shoulder: [
    { key: 'forward', axis: X, sign: -1, range: [-50, 180] },
    { key: 'sideways', axis: Z, sign: -1, range: [-20, 180] },
    { key: 'rotation', axis: Y, sign: 1, range: [-80, 80], twist: true },
  ],
  elbow: [
    { key: 'flexion', axis: X, sign: -1, range: [0, 150] },
    { key: 'pronation', axis: Y, sign: 1, range: [-80, 90], twist: true },
  ],
  wrist: [],
  hip: [
    { key: 'forward', axis: X, sign: -1, range: [-35, 125] },
    { key: 'sideways', axis: Z, sign: -1, range: [-30, 70] },
    { key: 'rotation', axis: Y, sign: 1, range: [-60, 55], twist: true },
  ],
  knee: [{ key: 'flexion', axis: X, sign: 1, range: [0, 150] }],
  ankle: [
    { key: 'dorsiflexion', axis: X, sign: -1, range: [-60, 35] },
    { key: 'rotation', axis: Y, sign: 1, range: [-15, 15], twist: true },
  ],
  toe: [],
};

export interface TorsoDof extends DofSpec {
  joint: number;
  /** 在关节角度数组中的下标 */
  index: number;
}

/** 全部自由度，按关节顺序 */
export const TORSO_DOFS: readonly TorsoDof[] = (() => {
  const dofs: TorsoDof[] = [];
  for (let joint = 0; joint < TORSO_JOINT_COUNT; joint++) {
    for (const spec of JOINT_DOF_SPECS[baseName(joint)]) dofs.push({ ...spec, joint, index: dofs.length });
  }
  return dofs;
})();
export const TORSO_ANGLE_COUNT = TORSO_DOFS.length;
/** 各自由度的活动范围（弧度） */
export const TORSO_LOWER: readonly number[] = TORSO_DOFS.map((d) => MathUtils.degToRad(d.range[0]));
export const TORSO_UPPER: readonly number[] = TORSO_DOFS.map((d) => MathUtils.degToRad(d.range[1]));

/** 一个关节的全部自由度 */
export const jointDofs = (joint: number): TorsoDof[] => TORSO_DOFS.filter((d) => d.joint === joint);

/** 静止姿态（直立、双臂下垂）的关节角度：全 0 */
export const restTorsoAngles = (): TorsoAngles => new Array<number>(TORSO_ANGLE_COUNT).fill(0);

/** 关节角度 → 各关节局部旋转 */
export function torsoPoseFromAngles(angles: ArrayLike<number>, out: Quaternion[]): Quaternion[] {
  let d = 0;
  for (let joint = 0; joint < TORSO_JOINT_COUNT; joint++) {
    swing.set(0, 0, 0);
    const first = d;
    for (; d < TORSO_DOFS.length && TORSO_DOFS[d].joint === joint; d++) {
      const dof = TORSO_DOFS[d];
      if (!dof.twist) swing.setComponent(dof.axis, swing.getComponent(dof.axis) + dof.sign * angles[d]);
    }
    const angle = swing.length();
    const q = out[joint];
    if (angle > 0) q.setFromAxisAngle(swing.divideScalar(angle), angle);
    else q.identity();
    for (let k = first; k < d; k++) {
      const dof = TORSO_DOFS[k];
      if (dof.twist) q.multiply(r.setFromAxisAngle(AXES[dof.axis], dof.sign * angles[k]));
    }
    if (JOINT_SIDE[joint] === 'left') mirrorRotation(q);
  }
  return out;
}

export const createTorsoPose = (): Quaternion[] => Array.from({ length: TORSO_JOINT_COUNT }, () => new Quaternion());

const AXES = [new Vector3(1, 0, 0), new Vector3(0, 1, 0), new Vector3(0, 0, 1)];
const swing = new Vector3();
const r = new Quaternion();
