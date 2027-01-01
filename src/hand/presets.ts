import { Euler, MathUtils, Matrix4, Quaternion, Vector3 } from 'three';
import type { JointAngles } from './joints';
import { anglesFromParams, type FingerParams, type PoseParams, type ThumbParams } from './pose';
import type { LongFinger } from './skeleton';

const f = (base: number, curl: number, spread = 0): FingerParams => ({ base, curl, spread });
const t = (across: number, lift: number, curl: number, twist = 0): ThumbParams => ({ across, lift, curl, twist });
const all = (finger: FingerParams) => ({ index: finger, middle: { ...finger }, ring: { ...finger }, pinky: { ...finger } });

/**
 * 收拢的拇指压在弯曲手指的中节上（各手型压哪几根见 PosePreset.thumbRest）。角度由数值搜索得出：
 * 指尖压在这几根手指的中节上，拇指两节顺着弯曲的手指贴放，且不穿入手指与手掌；条件见 test/joints.test.ts。
 */
const FIST_THUMB = t(5, 10, 84.5);
const VICTORY_THUMB = t(35.5, 3.5, 90);
const MIDDLE_RING_THUMB = t(23, 2, 89);
const FIST: Omit<PoseParams, 'thumb'> = {
  index: f(86, 100),
  middle: f(90, 100),
  ring: f(92, 100),
  pinky: f(94, 100),
};

export interface PosePreset {
  /** 名称在界面文案中按 id 取（i18n.ts） */
  id: string;
  params: PoseParams;
  /** 拇指收拢、压在这几根弯曲手指的中节上（握拳、剪刀手等）；拇指伸出的手型没有 */
  thumbRest?: readonly LongFinger[];
}

/** 常用绘画参考手型。角度相对模型静止姿态（手指基本伸直、拇指自然外展） */
export const POSE_PRESETS: readonly PosePreset[] = [
  {
    id: 'relaxed',
    params: { thumb: t(4, 6, 14), index: f(10, 16, 3), middle: f(14, 22, 1), ring: f(18, 28, 2), pinky: f(22, 34, 5) },
  },
  { id: 'open', params: { thumb: t(-22, -6, -6), ...all(f(-6, 0, 14)) } },
  { id: 'flat', params: { thumb: t(6, -8, 0), ...all(f(0, 0, -3)) } },
  { id: 'fist', params: { thumb: FIST_THUMB, ...FIST }, thumbRest: ['index', 'middle'] },
  { id: 'point', params: { thumb: MIDDLE_RING_THUMB, ...FIST, index: f(0, 0, 2) }, thumbRest: ['middle', 'ring'] },
  {
    id: 'victory',
    params: { thumb: VICTORY_THUMB, ...FIST, index: f(0, 0, 10), middle: f(0, 0, 8) },
    thumbRest: ['ring', 'pinky'],
  },
  {
    id: 'ok',
    params: { thumb: t(35, 12, -4), index: f(42, 55), middle: f(10, 12, 6), ring: f(14, 16, 8), pinky: f(18, 20, 12) },
  },
  { id: 'thumbs-up', params: { thumb: t(-12, 4, -10), ...FIST } },
  {
    id: 'rock',
    params: { thumb: MIDDLE_RING_THUMB, ...FIST, index: f(0, 0, 6), pinky: f(0, 0, 10) },
    thumbRest: ['middle', 'ring'],
  },
  { id: 'gun', params: { thumb: t(-16, 0, 0), ...FIST, index: f(0, 0, 0) } },
  { id: 'call', params: { thumb: t(-20, 0, -4), ...FIST, pinky: f(0, 0, 16) } },
  {
    id: 'pinch',
    params: { thumb: t(35, 12, -4), index: f(42, 55), middle: f(48, 56, 2), ring: f(58, 66, 4), pinky: f(66, 76, 6) },
  },
  { id: 'claw', params: { thumb: t(8, 22, 40), ...all(f(4, 84, 10)) } },
  // 握杯、握笔的角度由数值搜索得出，指腹贴着直径 7 厘米的杯子、8 毫米的笔，条件见 test/joints.test.ts
  {
    id: 'grip',
    params: { thumb: t(2, 34, 35, 30), index: f(21, 41, 2), middle: f(36, 41), ring: f(33, 37), pinky: f(23, 32, 2) },
  },
  {
    id: 'pen',
    params: { thumb: t(24, 9, 22), index: f(53, 50, -12.5), middle: f(66, 48, 1), ring: f(62, 74), pinky: f(68, 78) },
  },
  { id: 'knife', params: { thumb: t(26, 2, 12), ...all(f(0, 0, -3)) } },
];

export const presetById = (id: string): PosePreset => {
  const preset = POSE_PRESETS.find((p) => p.id === id);
  if (!preset) throw new Error(`未知手型: ${id}`);
  return preset;
};

// ───────────────────────────── 朝向与摆放 ─────────────────────────────

/**
 * 模型原始朝向为手指 -Y、掌心 -X；展示时统一转成「手指朝上、手背朝向 +Z（默认镜头）」。
 * 列向量分别是模型 X/Y/Z 轴在展示空间中的方向。
 */
export const CANONICAL_ORIENTATION = new Quaternion().setFromRotationMatrix(
  new Matrix4().makeBasis(new Vector3(0, 0, 1), new Vector3(0, -1, 0), new Vector3(1, 0, 0)),
);

/** 一只手的摆放：右手中心位置（米）与在标准朝向之上的附加旋转（右手语义），左手自动镜像 */
export interface HandPlacement {
  position: Vector3;
  rotation: Quaternion;
}

/** 单手展示：居中 */
export const SINGLE_PLACEMENT: HandPlacement = { position: new Vector3(), rotation: new Quaternion() };

/** 双手展示：两手并排，各自略向外转 */
export const PAIR_PLACEMENT: HandPlacement = {
  position: new Vector3(0.07, 0, 0),
  rotation: new Quaternion().setFromEuler(new Euler(0, MathUtils.degToRad(-12), 0)),
};

/** 预设手型对应的关节角度 */
export const anglesById = (id: string): JointAngles => anglesFromParams(presetById(id).params);
