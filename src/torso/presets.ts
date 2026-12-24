import { MathUtils } from 'three';
import type { HandSide } from '../hand/skeleton';
import { TORSO_DOFS, createTorsoPose, torsoPoseFromAngles, restTorsoAngles, type TorsoAngles, type TorsoDofKey } from './joints';
import { FIGURES, type Figure, type Half } from './figures';
import type { Seat } from './stool';
import { PELVIS, createFrames, torsoForwardKinematics, SIDES, limbName, torsoJoint, type CentralJoint, type LimbJoint } from './skeleton';

/** 一个关节各自由度的取值（度），未写的为 0 */
type JointValues = Partial<Record<TorsoDofKey, number>>;

/** 姿势的写法：躯干按关节名；手臂、腿按侧，both 为两侧对称的取值（单侧另写的自由度覆盖它） */
export interface TorsoSpec {
  central?: Partial<Record<CentralJoint, JointValues>>;
  both?: Partial<Record<LimbJoint, JointValues>>;
  right?: Partial<Record<LimbJoint, JointValues>>;
  left?: Partial<Record<LimbJoint, JointValues>>;
}

export interface TorsoPreset {
  /** 名称在界面文案中按 id 取（i18n.ts） */
  id: string;
  spec: TorsoSpec;
}

/** 画上衣褶皱常用的姿势：褶皱集中在肘、腋下、肩和腰。角度相对静止姿态（直立、双臂下垂、掌心朝向大腿） */
const UPPER_PRESETS: readonly TorsoPreset[] = [
  { id: 'stand', spec: { both: { shoulder: { sideways: 8 }, elbow: { flexion: 12, pronation: 15 } } } },
  {
    // 叉腰：肘部向外撑开，上臂内旋使前臂在身体两侧的平面内弯向腰部
    id: 'akimbo',
    spec: { central: { chest: { flexion: -3 } }, both: { shoulder: { sideways: 45, forward: -8, rotation: 80 }, elbow: { flexion: 95, pronation: 10 } } },
  },
  {
    // 端着东西：上臂贴近身体，前臂水平向前
    id: 'hold',
    spec: { both: { shoulder: { forward: 12, sideways: 10, rotation: 10 }, elbow: { flexion: 95, pronation: 60 } } },
  },
  {
    // 双臂前伸
    id: 'reach',
    spec: { central: { chest: { flexion: 8 } }, both: { shoulder: { forward: 80, sideways: 8 }, elbow: { flexion: 15, pronation: 50 } } },
  },
  {
    // 右手举过头顶，身体随之向左侧弯
    id: 'raise',
    spec: {
      central: { chest: { lateral: -8 } },
      right: { shoulder: { sideways: 150, forward: 20, rotation: -10 }, elbow: { flexion: 25, pronation: 20 } },
      // 身体向左弯，左臂比站立时多让开一些
      left: { shoulder: { sideways: 13 }, elbow: { flexion: 12, pronation: 15 } },
    },
  },
  {
    // 转身：胸廓向左扭转，右臂向前、左臂向后摆
    id: 'twist',
    spec: {
      central: { chest: { twist: 35, flexion: 6 } },
      right: { shoulder: { forward: 45, sideways: 12, rotation: 20 }, elbow: { flexion: 70, pronation: 40 } },
      left: { shoulder: { forward: -25, sideways: 15 }, elbow: { flexion: 25, pronation: 15 } },
    },
  },
];

/**
 * 画裤子、裙子褶皱常用的姿势：褶皱集中在胯、膝窝、裤脚，坐下时裙子铺在腿上、垂过凳边。角度相对静止姿态（直立、两脚平踩）。
 * 标有片段与帧号的姿势取自 CMU 动作捕捉库（http://mocap.cs.cmu.edu，可自由使用）中真人的姿势：按大腿、小腿、脚与骨盆的朝向，
 * 连同脚踩实地面、两腿不相碰，一起求出这里的角度
 */
const LOWER_PRESETS: readonly TorsoPreset[] = [
  {
    // 双腿等量内旋，收拢前掌，脚底仍平踩地面。
    id: 'upright',
    spec: { both: { hip: { rotation: 7 } } },
  },
  {
    // 侧坐：从 113_15 第 434 帧收拢双膝，膝盖偏右，小腿一起斜向左后方，双脚并拢着地。
    id: 'sit',
    spec: {
      central: { pelvis: { flexion: -10 }, chest: { flexion: 10 } },
      right: { hip: { forward: 72.6, sideways: 9, rotation: -19.5 }, knee: { flexion: 96 }, ankle: { dorsiflexion: 11, rotation: 8.5 } },
      left: { hip: { forward: 76, sideways: -11, rotation: 18.5 }, knee: { flexion: 97 }, ankle: { dorsiflexion: 10, rotation: 5 } },
    },
  },
  {
    // 并腿坐：沿用 113_15 的骨盆后倾，双膝内收，右脚比左脚后撤约 5 cm。
    id: 'kneesTogether',
    // 女款静姿的脚踝已靠拢，屈膝后相应减少内收，留出两只脚的宽度。
    spec: {
      central: { pelvis: { flexion: -12 } },
      both: { hip: { forward: 72, sideways: 1.5 } },
      right: { hip: { rotation: 1 }, knee: { flexion: 95 }, ankle: { dorsiflexion: 10 } },
      left: { hip: { forward: 72.8, rotation: -1 }, knee: { flexion: 88 }, ankle: { dorsiflexion: 3 } },
    },
  },
  {
    // 深蹲时骨盆略后倾给前腰留出空间，腰椎前屈使躯干朝膝盖前倾。
    id: 'squat',
    spec: {
      central: { pelvis: { flexion: -26 }, chest: { flexion: 48 } },
      // 屈髋扣除骨盆转角后与屈膝、踝背屈平衡，脚掌单独内收。
      both: { hip: { forward: 84, sideways: 3, rotation: -3 }, knee: { flexion: 140 }, ankle: { dorsiflexion: 30, rotation: 7 } },
    },
  },
  {
    // 鸭子坐：髋内旋，脚踝落在臀外侧，脚背向下。
    id: 'wSit',
    spec: {
      central: { pelvis: { flexion: -7 } },
      both: {
        hip: { forward: 66.6, sideways: 7, rotation: 55 },
        knee: { flexion: 150 },
        ankle: { dorsiflexion: -51 },
      },
    },
  },
  {
    // 正坐：双膝向前，小腿平放，脚跟收在坐骨下，骨盆立起。
    id: 'seiza',
    spec: {
      both: {
        hip: { forward: 60.6, sideways: 1, rotation: 3 },
        knee: { flexion: 150 },
        ankle: { dorsiflexion: -60 },
      },
    },
  },
];

export const TORSO_PRESETS: Readonly<Record<Half, readonly TorsoPreset[]>> = { upper: UPPER_PRESETS, lower: LOWER_PRESETS };
/** 一打开时的姿势 */
export const FIRST_PRESET: Readonly<Record<Half, string>> = { upper: 'stand', lower: 'upright' };

const deg = MathUtils.degToRad;

/** 姿势写法 → 关节角度 */
export function torsoAnglesFromSpec(spec: TorsoSpec): TorsoAngles {
  const angles = restTorsoAngles();
  const write = (jointName: string, values: JointValues = {}) => {
    const joint = torsoJoint(jointName);
    for (const [key, value] of Object.entries(values)) {
      const dof = TORSO_DOFS.find((d) => d.joint === joint && d.key === key);
      if (!dof) throw new Error(`关节 ${jointName} 没有自由度 ${key}`);
      angles[dof.index] = deg(value);
    }
  };
  for (const [joint, values] of Object.entries(spec.central ?? {})) write(joint, values);
  for (const side of SIDES as HandSide[]) {
    for (const source of [spec.both, spec[side]]) {
      for (const [joint, values] of Object.entries(source ?? {})) write(limbName(joint as LimbJoint, side), values);
    }
  }
  return angles;
}

/** 从原始坐姿求一次支撑高度，拖腿、换衣或恢复微调时均沿用同一座位。 */
const seats = new Map<string, Seat & { readonly id: string }>();
for (const id of ['sit', 'kneesTogether']) {
  const pose = torsoPoseFromAngles(torsoAnglesById(id), createTorsoPose());
  const { p, stool, board } = torsoForwardKinematics(pose, createFrames(FIGURES.lower), id === 'sit' ? 'board' : true);
  seats.set(id, { id, pelvisY: p[PELVIS].y, stool, board });
}

export const presetSeat = (id: string) => seats.get(id) ?? null;

export function torsoAnglesById(id: string): TorsoAngles {
  const preset = [...UPPER_PRESETS, ...LOWER_PRESETS].find((p) => p.id === id);
  if (!preset) throw new Error(`未知姿势: ${id}`);
  return torsoAnglesFromSpec(preset.spec);
}

/** 穿衣和重放预设的共同起点。 */
export function standingAngles({ half }: Figure): TorsoAngles {
  return torsoAnglesById(FIRST_PRESET[half]);
}
