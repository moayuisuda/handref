import { DETAIL, GARMENT_KINDS, KINDS, OUTFIT_KINDS, TOP_KINDS, defaultTuning, defaultWind, stiffnessFixed, type FabricTuning, type GarmentKind } from '../garment/garments';
import type { ClothRecord } from '../garment/clothArchive';
import { CALM, type WindState } from '../garment/Wind';
import { CATEGORIES, type Category } from '../torso/figures';
import type { Settings } from '../settings';
import { defaultPose, hasPose, standingPose } from '../garment/poses';
import { torsoAnglesById } from '../torso/presets';
import { recutBottom } from './bottoms';
import { rewriteCloths, rewriteSettings } from './rewrite';
import { wristAngles } from './wrists';

/**
 * 打开网页时统一把用户浏览器里的旧数据（设置、布形存档）转成当前格式，之后其余代码只认当前格式。
 * 以后存储的内容变了格式，在这里转换；转换过的数据再跑一遍不变。
 */

/** 袖长原来只有两档，换成手臂上的位置：短袖到上臂的四分之三。大衣、羽绒服不可调，一律最长 */
const OLD_SLEEVES: Record<string, number> = { short: 0.75, long: 2 };

/** 返回是否有改动 */
function sleevePosition(target: { sleeve: number }, adjustable = true): boolean {
  if (typeof target.sleeve === 'number') return false;
  target.sleeve = OLD_SLEEVES[adjustable ? target.sleeve : 'long'];
  return true;
}

/** 布形存档：模型精度原来不可调，都是现在的 1 倍。返回是否有改动 */
function originalDetail(target: { detail?: number }): boolean {
  if (target.detail !== undefined) return false;
  target.detail = 1;
  return true;
}

/**
 * 设置里原来总记着精度，没调过就是 1 倍；现在只记用户选定的，没选过为 null。
 * 精度原来能连续调，现在只有两档，中间的（旧设置，或读取旧存档带来的）换成较近的一档。返回是否有改动
 */
function chosenDetail(garment: { chosenDetail?: number | null; detail?: number }): boolean {
  const { chosenDetail: before, detail = DETAIL.fine } = garment;
  const chosen = before !== undefined ? before : detail === DETAIL.fine ? null : detail;
  delete garment.detail;
  garment.chosenDetail = chosen && (chosen > Math.sqrt(DETAIL.fast * DETAIL.fine) ? DETAIL.fine : DETAIL.fast);
  return garment.chosenDetail !== before;
}

/** 设置里存着每一件衣服的面料参数和风：新增的衣服用默认值补上。返回是否有改动 */
function newGarments({ tuning, wind }: { tuning: Partial<Record<GarmentKind, FabricTuning>>; wind: Partial<Record<GarmentKind, WindState>> }): boolean {
  const missing = GARMENT_KINDS.filter((kind) => !tuning[kind] || !wind[kind]);
  for (const kind of missing) {
    tuning[kind] ??= defaultTuning(kind);
    wind[kind] ??= defaultWind(kind);
  }
  return missing.length > 0;
}

/** 软硬不可调的衣服，把以前调过的倍数换回 1。返回是否有改动 */
function fixedStiffness(kind: GarmentKind, tuning: FabricTuning): boolean {
  if (!stiffnessFixed(kind) || tuning.stiffness === 1) return false;
  tuning.stiffness = 1;
  return true;
}

/** 衣服原来都不透明。返回是否有改动 */
function opaqueCloth({ shading }: Settings): boolean {
  if (shading.seeThrough !== undefined) return false;
  shading.seeThrough = false;
  return true;
}

/**
 * 大袖衫、浴衣原来归在上装里，现在单独一类。正穿着的连同姿势搬过去，上装换回衬衫；
 * 没穿着的，套装从默认的大袖衫开始。返回是否有改动
 */
function ownCategory({ garment, pose }: Settings): boolean {
  if (garment.full) return false;
  const upper = garment.upper as Omit<Settings['garment'][Category], 'kind'> & { kind: GarmentKind };
  const worn = OUTFIT_KINDS.find((kind) => kind === upper.kind);
  garment.full = worn ? { kind: worn, pose: upper.pose, seat: upper.seat } : { kind: 'daxiushan', pose: defaultPose('daxiushan') };
  if (worn) {
    Object.assign(upper, { kind: 'shirt', pose: defaultPose('shirt') });
    delete upper.seat;
    if (pose.subject === 'upper') pose.subject = 'full';
  }
  return true;
}

/** 布形存档里只有上装记体型，其余固定为 female：原来套装记着 full，下装记着存档时上装的体型。返回是否有改动 */
function ownFigure({ options }: ClothRecord): boolean {
  if ((TOP_KINDS as readonly string[]).includes(options.kind) || options.upperFigure === 'female') return false;
  options.upperFigure = 'female';
  return true;
}

/** 布形存档里的姿势同样换（见 ownPoses），角度随后由 presetAngles 更新。返回是否有改动 */
function ownRecordPose(record: ClothRecord): boolean {
  const { presetId, options: { kind } } = record;
  if (!presetId || hasPose(kind, presetId)) return false;
  record.presetId = standingPose(kind);
  return true;
}

/** 布形存档同时记着预设和它的角度：预设调整后换成现在的角度，手臂才不会插进身体。返回是否有改动 */
function presetAngles(record: ClothRecord): boolean {
  if (!record.presetId) return false;
  const angles = torsoAnglesById(record.presetId);
  if (angles.every((a, i) => a === record.angles[i])) return false;
  record.angles = [...angles];
  return true;
}

/** 各件衣服能摆的姿势会改：摆不了的换成它的站姿。返回是否有改动 */
function ownPoses(worn: Settings['garment'][Category]): boolean {
  if (typeof worn.pose !== 'string' || hasPose(worn.kind, worn.pose)) return false;
  worn.pose = standingPose(worn.kind);
  return true;
}

/** 设置里存的是预设名，或微调过的角度。返回是否有改动 */
const savedPose = ({ pose }: Settings['garment'][Category]): boolean => typeof pose !== 'string' && wristAngles(pose);

type OldWind = { wind?: WindState | Partial<Record<GarmentKind, WindState>> } & Record<'upper' | 'lower', { wind?: WindState }>;

/**
 * 风现在每件衣服各存一份。最早只有下装吹风，存在 garment.wind 上；后来上下装各存一份，存在 upper、lower 里。
 * 各件衣服沿用当时所在半身的风，浴衣那时是上装；大袖衫没有随旧格式发布过，用自己的默认。返回是否有改动
 */
function windPerGarment(garment: OldWind): boolean {
  const { wind, upper, lower } = garment;
  if (wind && !('speed' in wind)) return false;
  const spread = (kinds: readonly GarmentKind[], old: WindState) => kinds.map((kind) => [kind, { ...old }]);
  garment.wind = Object.fromEntries([...spread([...KINDS.upper, 'yukata'], upper.wind ?? CALM), ...spread(KINDS.lower, (lower.wind ?? wind) as WindState)]);
  delete upper.wind;
  delete lower.wind;
  return true;
}

/**
 * 在读取任何本地数据之前调用，不必等它完成：设置在返回前已同步转好；布形的写事务最先创建，
 * IndexedDB 会让之后的读取排在它后面。入口若用顶层 await 等待，打包会把摄像头识别库并进首页的静态依赖。
 */
export async function migrateStoredData(): Promise<void> {
  const results = await Promise.allSettled([
    rewriteSettings((settings) => {
      const { garment } = settings;
      return [opaqueCloth(settings), ownCategory(settings), ...CATEGORIES.map((category) => savedPose(garment[category])), ...CATEGORIES.map((category) => ownPoses(garment[category])), sleevePosition(garment), chosenDetail(garment), windPerGarment(garment as OldWind), newGarments(garment), ...GARMENT_KINDS.map((kind) => fixedStiffness(kind, garment.tuning[kind]))].includes(true);
    }),
    rewriteCloths((record) => [ownFigure(record), wristAngles(record.angles), sleevePosition(record.options, record.options.kind === 'shirt'), originalDetail(record.options), fixedStiffness(record.options.kind, record.options.tuning), ownRecordPose(record), presetAngles(record), recutBottom(record)].includes(true)),
  ]);
  // 浏览器禁用站点存储或记录损坏时，仍允许打开工具
  for (const r of results) if (r.status === 'rejected') console.warn('无法迁移 HandRef 本地数据', r.reason);
}
