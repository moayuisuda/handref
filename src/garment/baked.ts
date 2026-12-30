import { torsoPoseFromAngles, createTorsoPose } from '../torso/joints';
import { presetSeat, torsoAnglesById } from '../torso/presets';
import { createFrames, torsoForwardKinematics, type TorsoFrames } from '../torso/skeleton';
import type { Figure } from '../torso/figures';
import { sameCut, sameDress, type DressOptions } from './clothProtocol';
import type { Standing } from './ClothSolver';
import { DEFAULT_CUT, DETAIL, GARMENT_KINDS, TOP_KINDS, defaultTuning, type GarmentKind } from './garments';
import { defaultPose } from './poses';

/**
 * 预先算好的布形：没调过的每件衣服，两档精度，各有站好时和摆好默认姿势停稳后的样子，打开就能显示，不必现算。
 * 文件里依次是这两份求解顶点的坐标（Float32，与版型网格同序），由 npm run bake-garments 用同一套模拟生成；
 * 改了版型、面料、姿势或求解器要重新生成，test/baked.test.ts 会比对。
 */
type Level = keyof typeof DETAIL;
const LEVELS = Object.keys(DETAIL) as Level[];

export interface Baked {
  standing: Standing;
  /** 默认姿势停稳后的求解顶点 */
  posed: Float32Array;
  /** 面料没调过，posed 就是它停稳的样子；调过的以 posed 为起点继续模拟，变成新面料该有的样子 */
  settled: boolean;
}

/** 没调过的这件衣服 */
function defaultDress(kind: GarmentKind, detail: number): DressOptions {
  const upperFigure = (TOP_KINDS as readonly GarmentKind[]).includes(kind) ? DEFAULT_CUT.upperFigure : 'female';
  return { kind, ...DEFAULT_CUT, upperFigure, tuning: defaultTuning(kind), detail };
}

/** 默认姿势下人台的姿态 */
export function defaultFrames(kind: GarmentKind, figure: Figure): TorsoFrames {
  const id = defaultPose(kind);
  return torsoForwardKinematics(torsoPoseFromAngles(torsoAnglesById(id), createTorsoPose()), createFrames(figure), presetSeat(id) ?? true);
}

const fileOf = (kind: GarmentKind, level: Level) => new URL(`./baked/${kind}-${level}.bin`, import.meta.url);

/** 只调过面料的也从这里起步，不必从裁片穿一遍。换过版型、长度或解开扣子的没有预先算好的，文件没取到时也一样：由模拟从头穿上 */
export async function bakedDress(options: DressOptions): Promise<Baked | undefined> {
  const level = LEVELS.find((name) => DETAIL[name] === options.detail);
  const untouched = defaultDress(options.kind, options.detail);
  if (!level || !sameCut(options, untouched)) return;
  const response = await fetch(fileOf(options.kind, level)).catch(() => undefined);
  if (!response?.ok) return;
  const both = new Float32Array(await response.arrayBuffer());
  const half = both.length / 2;
  // 扣子都扣着，不经过拨开门襟的那几步
  return { standing: { positions: both.slice(0, half), releaseStep: 0 }, posed: both.slice(half), settled: sameDress(options, untouched) };
}

/** 全部文件，生成和比对时逐个处理 */
export const BAKED_FILES = GARMENT_KINDS.flatMap((kind) => LEVELS.map((level) => ({ name: `${kind}-${level}`, options: defaultDress(kind, DETAIL[level]), url: fileOf(kind, level) })));
