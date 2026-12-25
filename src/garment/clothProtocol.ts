import { TORSO_JOINT_COUNT, type TorsoFrames } from '../torso/skeleton';
import type { UpperFigure } from '../torso/figures';
import type { FabricTuning, GarmentKind, ShirtFit } from './garments';
import type { CutSheet } from './cut';
import type { Trims } from './trims';
import type { WindState } from './Wind';

/** 主线程（ClothClient）与布料模拟的 Worker（cloth.worker.ts）之间的消息 */

/** 各关节的四元数（每个 4 个数）与位置（每个 3 个数），凳面的高度 */
export interface PoseArrays {
  q: Float32Array;
  p: Float32Array;
  stool: number;
  board: boolean;
  fixedSeat: boolean;
}

/** 衣服在某一姿态下的形状：各顶点（裁片顶点，之后是前片交叠的边、皮带的顶点）的位置、法线与这一姿态 */
export interface DressedFrame extends ClothShape {
  positions: Float32Array;
  normals: Float32Array;
}

/** 与求解器同序的坐标。编号相同才能把存档还原到同一张裁片上。 */
export interface ClothShape {
  pattern: number;
  particles: Float32Array;
  pose: PoseArrays;
}

/** 衣服网格的三角形里连续的一段，同一种材料：布，皮革（带身、带环），牛角（方扣、扣针） */
export interface GarmentPart {
  material: 'cloth' | 'leather' | 'horn';
  start: number;
  count: number;
}

/** 线稿分区：0 为人台和场景，1～4 为腰带各部件，之后是纽扣和布面。 */
export const BUTTON_ID = 5;
export const FABRIC_ID = BUTTON_ID + 1;

/** 显示一件衣服所需的、穿着期间不变的数据：网格（顶点为裁片顶点，缝线两侧的 UV 各自独立，之后是前片交叠的边、皮带的顶点）、裁片图与不参与模拟的部件 */
export interface DressedGarment {
  /** 夹层单侧留给布料的空间（米），人台蒙皮与求解器共用。 */
  crevice: number;
  index: Uint32Array;
  parts: GarmentPart[];
  uv: Float32Array;
  /** 各顶点的蒙皮关节与权重（每个 INFLUENCES 个）：布料还没算到当前姿态时，衣服由骨骼带过去 */
  joints: Uint16Array;
  weights: Float32Array;
  /** 裁片上的线稿分区，含熨出的折面、前片交叠的边。 */
  lineIds: Float32Array;
  sheet: CutSheet;
  trims: Trims;
}

export interface DressOptions {
  upperFigure: UpperFigure;
  kind: GarmentKind;
  fit: ShirtFit;
  /** 衬衫袖口到手臂的哪里（SLEEVE_LENGTH）；其他衣服不可调，为最长 */
  sleeve: number;
  pleatedLength: number | null;
  tuning: FabricTuning;
  unbuttoned: number;
}

/** 按下时点中的显示三角形、重心坐标，以及指针从按下处移动的距离（人体空间，米）。 */
export interface ClothGrab {
  id: number;
  vertices: [number, number, number];
  weights: [number, number, number];
  offset: [number, number, number];
}

export type ClothRestart = 'standing' | 'frontSeat' | 'drape' | 'lift';

/** 主线程 → Worker */
export type ClothRequest =
  /** 穿上一件衣服（或重新穿上）：id 用来丢弃之前那件的过期结果；fit 为衬衫的版型，tuning 为面料参数，unbuttoned 按位记录解开的衬衫纽扣 */
  | ({ type: 'dress'; id: number; restore?: ClothShape } & DressOptions)
  /** 推进一帧：上一帧之后人台依次经过的姿态（最后一个是现在的），重置时从站立起步，或在目标姿势直接铺裙子 */
  | { type: 'step'; id: number; route: PoseArrays[]; restart: ClothRestart | null; wind: WindState; grab: ClothGrab | null; dt: number };

/** 只传递可跨线程复制的诊断数据，界面按当前语言提供处理建议。 */
export interface ClothFailure {
  reason: 'worker' | 'insecure' | 'unsupported' | 'adapter' | 'device' | 'pipeline' | 'simulation';
  detail: string;
}

/** Worker → 主线程 */
export type ClothResponse =
  /** 衣服穿上了：显示用的数据，站立姿态下的形状 */
  | { type: 'dressed'; id: number; garment: DressedGarment; frame: DressedFrame; restored?: DressedFrame }
  /** 一帧的结果；布料静止、人台不动、没有风时没有新形状（frame 为 null） */
  | { type: 'stepped'; id: number; frame: DressedFrame | null }
  | { type: 'unavailable'; id: number; failure: ClothFailure }
  /** 显卡设备丢失（驱动重启、系统休眠），要重新穿上 */
  | { type: 'lost' };

/** 数组 → 骨骼位姿，写入 out */
export function readPose({ q, p, stool, board, fixedSeat }: PoseArrays, out: TorsoFrames): TorsoFrames {
  out.q.forEach((to, j) => to.fromArray(q, j * 4));
  out.p.forEach((to, j) => to.fromArray(p, j * 3));
  out.stool = stool;
  out.board = board;
  out.fixedSeat = fixedSeat;
  return out;
}

/** 骨骼位姿 → 数组 */
export function poseArrays(frames: TorsoFrames): PoseArrays {
  const pose = { q: new Float32Array(TORSO_JOINT_COUNT * 4), p: new Float32Array(TORSO_JOINT_COUNT * 3), stool: frames.stool, board: frames.board, fixedSeat: frames.fixedSeat };
  frames.q.forEach((q, j) => q.toArray(pose.q, j * 4));
  frames.p.forEach((p, j) => p.toArray(pose.p, j * 3));
  return pose;
}
