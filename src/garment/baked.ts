import { torsoPoseFromAngles, createTorsoPose } from '../torso/joints';
import { presetSeat, torsoAnglesById, type PresetId } from '../torso/presets';
import { createFrames, torsoForwardKinematics, type TorsoFrames } from '../torso/skeleton';
import { figureFor, type Figure } from '../torso/figures';
import { poseArrays, sameCut, sameDress, type BakedRestore, type ClothShape, type DressOptions } from './clothProtocol';
import type { Standing } from './ClothSolver';
import { DEFAULT_CUT, DETAIL, GARMENT_KINDS, TOP_KINDS, defaultTuning, defaultWind, garmentSpec, type GarmentKind } from './garments';
import { bakedPoses } from './poses';

/**
 * 预先算好的布形：没调过的每件衣服，两档精度，站好时的样子，和 bakedPoses 里各个姿势停稳后的样子，不必现算就能显示。
 * 每个文件是一份求解顶点的坐标（Float32，与动作或收尾用的求解网格同序，见 ClothSimulation），穿上这件衣服才下载，由 npm run bake-garments 用同一套模拟生成；
 * 改了版型、面料、姿势或求解器要重新生成，test/baked.test.ts 会比对。
 */
type Level = keyof typeof DETAIL;
const LEVELS = Object.keys(DETAIL) as Level[];

/** 没调过的这件衣服 */
function defaultDress(kind: GarmentKind, detail: number): DressOptions {
  const upperFigure = (TOP_KINDS as readonly GarmentKind[]).includes(kind) ? DEFAULT_CUT.upperFigure : 'female';
  return { kind, ...DEFAULT_CUT, upperFigure, tuning: defaultTuning(kind), detail };
}

/** 摆好这个预设时人台的姿态 */
export const presetFrames = (id: PresetId, figure: Figure): TorsoFrames =>
  torsoForwardKinematics(torsoPoseFromAngles(torsoAnglesById(id), createTorsoPose()), createFrames(figure), presetSeat(id) ?? true);

export const bakedFile = (kind: GarmentKind, level: Level, shape: 'standing' | PresetId) => new URL(`./baked/${kind}-${level}-${shape}.bin`, import.meta.url);

/** 只调过面料的也能用。换过版型、长度或解开扣子的没有预先算好的，文件没取到时也一样 */
async function load(options: DressOptions, shape: 'standing' | PresetId): Promise<Float32Array | undefined> {
  const level = LEVELS.find((name) => DETAIL[name] === options.detail);
  if (!level || !sameCut(options, defaultDress(options.kind, options.detail))) return;
  const file = await fetch(bakedFile(options.kind, level, shape)).then((response) => response.ok ? response.arrayBuffer() : undefined).catch(() => undefined);
  return file && new Float32Array(file);
}

/** 衣服穿好后先把各个姿势下载到浏览器缓存里，选的时候不必等网络 */
export function preloadPoses(options: DressOptions): void {
  for (const preset of bakedPoses(options.kind)) void load(options, preset);
}

/** 站好的样子，不必从裁片穿一遍 */
export async function bakedStanding(options: DressOptions): Promise<Standing | undefined> {
  const positions = await load(options, 'standing');
  // 扣子都扣着，不经过拨开门襟的那几步
  return positions && { positions, releaseStep: 0 };
}

/** settled：面料和风都没调过，就是它停稳的样子；调过的以它为起点继续模拟，变成该有的样子 */
export async function bakedPose(options: DressOptions, { preset, wind }: BakedRestore): Promise<Omit<ClothShape, 'pattern'> & { settled: boolean } | undefined> {
  const particles = await load(options, preset);
  if (!particles) return;
  const { kind, fit, upperFigure, detail } = options;
  const figure = figureFor(garmentSpec(kind, fit, upperFigure).category, upperFigure);
  const calm = defaultWind(kind);
  const settled = sameDress(options, defaultDress(kind, detail)) && wind.speed === calm.speed && wind.azimuth === calm.azimuth;
  return { particles, pose: poseArrays(presetFrames(preset, figure)), settled };
}

/** 预先算好的全部衣服，生成和比对时逐件处理 */
export const BAKED_DRESSES = GARMENT_KINDS.flatMap((kind) => LEVELS.map((level) => ({ name: `${kind}-${level}`, level, options: defaultDress(kind, DETAIL[level]), presets: bakedPoses(kind) })));
