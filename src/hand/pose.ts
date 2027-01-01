import { MathUtils, type Quaternion } from 'three';
import type { RestRig } from './HandAsset';
import { angleOffset, poseFromAngles, restAngles, type JointAngles } from './joints';
import { FINGER_CHAINS, JOINT_COUNT, LONG_FINGERS, jointIndex, type LongFinger } from './skeleton';

/**
 * 手部姿态：每个关节相对父关节的局部朝向（按 JOINTS 顺序），由关节角度生成（joints.ts 的 poseFromAngles），
 * 由 HandModel 应用。
 */
export type HandPose = Quaternion[];

export const createPose = (rig: RestRig): HandPose => rig.localQuaternions.map((q) => q.clone());

export function copyPose(out: HandPose, src: HandPose): HandPose {
  for (let i = 0; i < JOINT_COUNT; i++) out[i].copy(src[i]);
  return out;
}

/** 按比例 t 把 out 逐关节球面插值到 target，用于平滑过渡与追踪去抖。 */
export function slerpPose(out: HandPose, target: HandPose, t: number): HandPose {
  for (let i = 0; i < JOINT_COUNT; i++) out[i].slerp(target[i], t);
  return out;
}

// ───────────────────────────── 参数化手型 ─────────────────────────────

/** 长指参数（角度，单位：度，相对模型静止姿态） */
export interface FingerParams {
  /** 掌指关节（MCP）屈曲，负值为过伸 */
  base: number;
  /** 近端指间关节（PIP）屈曲；远端指间关节按解剖联动取其约 2/3 */
  curl: number;
  /** 侧向张开，正值为远离中指 */
  spread: number;
}

/** 拇指参数（角度，单位：度） */
export interface ThumbParams {
  /** 腕掌关节在掌面内向小指方向的内收 */
  across: number;
  /** 腕掌关节向掌心前方的外展（对掌时抬起） */
  lift: number;
  /** 掌指关节 + 指间关节屈曲 */
  curl: number;
  /** 腕掌关节绕拇指长轴的旋转，正值让指腹转向其余四指 */
  twist: number;
}

export interface PoseParams {
  thumb: ThumbParams;
  index: FingerParams;
  middle: FingerParams;
  ring: FingerParams;
  pinky: FingerParams;
}

/** 远端指间关节与近端指间关节的屈曲联动比 */
const DIP_COUPLING = 0.7;
/** 握拳时无名指、小指掌骨随掌指关节屈曲（掌弓收拢）的比例 */
const METACARPAL_CUPPING: Record<LongFinger, number> = { index: 0, middle: 0, ring: 0.08, pinky: 0.16 };
/** 张开方向：右手模型局部 +Y 旋转朝拇指侧，故食指为正，无名指、小指为负 */
const SPREAD_SIGN: Record<LongFinger, number> = { index: 1, middle: 0.25, ring: -1, pinky: -1 };
/** 拇指掌指关节屈曲约为指间关节的这一比例 */
const THUMB_MCP_SHARE = 0.55;

const deg = MathUtils.degToRad;

/**
 * 手型参数 → 关节角度：按手部联动展开（远端指间关节随近端、掌骨随掌指关节、拇指两节按比例）。
 * 预设手型以手型参数书写，之后统一以关节角度保存与微调；预设落在各关节活动范围内由测试保证。
 */
export function anglesFromParams(params: PoseParams): JointAngles {
  const angles = restAngles();
  const set = (joint: number, k: number, degrees: number) => (angles[angleOffset(joint) + k] = deg(degrees));
  for (const f of LONG_FINGERS) {
    const p = params[f];
    const [meta, prox, inter, distal] = FINGER_CHAINS[f].map(jointIndex);
    if (METACARPAL_CUPPING[f] > 0) set(meta, 0, p.base * METACARPAL_CUPPING[f]);
    set(prox, 0, p.base);
    set(prox, 1, p.spread * SPREAD_SIGN[f]);
    set(inter, 0, p.curl);
    set(distal, 0, p.curl * DIP_COUPLING);
  }
  const t = params.thumb;
  const [meta, prox, distal] = FINGER_CHAINS.thumb.map(jointIndex);
  set(meta, 0, t.lift);
  set(meta, 1, t.across);
  set(meta, 2, t.twist);
  set(prox, 0, t.curl * THUMB_MCP_SHARE);
  set(distal, 0, t.curl);
  return angles;
}

/** 手型参数直接生成姿态 */
export const poseFromParams = (rig: RestRig, params: PoseParams, out: HandPose): HandPose => poseFromAngles(rig, anglesFromParams(params), out);

