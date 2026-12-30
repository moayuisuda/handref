import { torsoAnglesById, torsoAnglesFromSpec, type PresetId } from '../torso/presets';
import type { TorsoAngles } from '../torso/joints';
import type { GarmentKind } from './garments';

/** 至少一个，第一个是穿衣时的站姿 */
export type PoseSet = readonly [PresetId, ...PresetId[]];

const TOPS: PoseSet = ['stand', 'akimbo', 'hold', 'reach', 'raise', 'twist'];
const BOTTOMS: PoseSet = ['upright', 'sit', 'kneesTogether', 'squat', 'wSit', 'seiza'];
/** 大袖衫：以作揖代替端物，侧坐代替举手 */
const HANFU: PoseSet = ['stand', 'akimbo', 'bow', 'reach', 'twist', 'sideSitHands'];
/** 和服：站着时双手在身前交叠，另有双手放在腿上的两种坐姿 */
const KIMONO: PoseSet = ['standClasped', 'reach', 'raise', 'twist', 'seizaHands', 'sideSitHands'];

/** 每件衣服能摆哪些姿势，按界面上的顺序。面板、换装、存档校验和穿衣的起点都从这里取，角度见 torso/presets.ts */
export const GARMENT_POSES: Readonly<Record<GarmentKind, PoseSet>> = {
  shirt: TOPS,
  coat: TOPS,
  down: TOPS,
  daxiushan: HANFU,
  yukata: KIMONO,
  pleated: BOTTOMS,
  skirt: BOTTOMS,
  trousers: BOTTOMS,
  yukataSkirt: BOTTOMS,
};

export const hasPose = (kind: GarmentKind, id: string): boolean => (GARMENT_POSES[kind] as readonly string[]).includes(id);
export const standingPose = (kind: GarmentKind): PresetId => GARMENT_POSES[kind][0];

/** 选中这件衣服时先摆的姿势，没列出的就是站姿。衣服总是先站着穿好，再摆成它 */
const DEFAULT_POSES: Partial<Record<GarmentKind, PresetId>> = { daxiushan: 'bow' };
export const defaultPose = (kind: GarmentKind): PresetId => DEFAULT_POSES[kind] ?? standingPose(kind);

/** 跪在地上的姿势，下摆要在腿边慢慢堆好，从头摆要好几秒 */
const KNEELING: readonly PresetId[] = ['seiza', 'seizaHands', 'wSit'];
/** 这件衣服预先算好的姿势（baked.ts），选了直接显示 */
export const bakedPoses = (kind: GarmentKind): readonly PresetId[] =>
  GARMENT_POSES[kind].filter((id) => id === defaultPose(kind) || KNEELING.includes(id));

/** 穿衣和重放预设的共同起点 */
export const standingAngles = (kind: GarmentKind): TorsoAngles => torsoAnglesById(standingPose(kind));

/**
 * 裁片在双臂平举时穿上，再依次经过这些姿势放到站姿。和服的手臂先抬到正前方、袖子完全离开胯，再放下：
 * 从两侧往下放，袖兜靠身体的一边会顶在胯上折进去，或勾进おはしょり的下沿，卡在胯和袖子之间
 */
const LOWERING: Partial<Record<GarmentKind, readonly TorsoAngles[]>> = {
  yukata: [torsoAnglesFromSpec({ both: { shoulder: { forward: 85, sideways: 20 }, elbow: { flexion: 25 } } })],
};
export const dressingPath = (kind: GarmentKind): readonly TorsoAngles[] => [...(LOWERING[kind] ?? []), standingAngles(kind)];
