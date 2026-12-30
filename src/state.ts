import type { ArchiveStatus } from './garment/clothArchive';
import type { ClothFailure, GpuProblem } from './garment/clothProtocol';
import { DEFAULT_CUT, DETAIL, GARMENT_KINDS, defaultTuning, defaultWind, type FabricTuning, type GarmentKind, type KindOf, type ShirtFit } from './garment/garments';
import type { WindState } from './garment/Wind';
import type { HandStyle } from './hand/body';
import type { JointAngles } from './hand/joints';
import { anglesById } from './hand/presets';
import type { HandSide } from './hand/skeleton';
import type { Locale } from './i18n';
import { approach } from './torso/approach';
import { figureFor, CATEGORIES, type Figure, type Category, type UpperFigure } from './torso/figures';
import type { TorsoAngles } from './torso/joints';
import { presetSeat, torsoAnglesById } from './torso/presets';
import { GARMENT_POSES, defaultPose, hasPose } from './garment/poses';
import { limbName, torsoJoint } from './torso/skeleton';

/** 画什么（画面顶部的下拉选择）：手，或穿在人台上的一类衣服 */
export const SUBJECTS = ['hands', ...CATEGORIES] as const;
export type Subject = (typeof SUBJECTS)[number];
/** 手的主体下显示单手还是双手 */
export type HandsMode = 'single' | 'both';
export type PoseSource = 'preset' | 'camera';
export const SHADING_MODES = ['skin', 'notan', 'lineart'] as const;
export type ShadingMode = (typeof SHADING_MODES)[number];

export const TIMER_SECONDS = [3, 5, 10];
/** 面板与本地配置共用的数值范围。 */
export const RANGES = {
  fov: { min: 8, max: 100, step: 1 },
  lineWidth: { min: 0.5, max: 5, step: 0.25 },
  lineThreshold: { min: 3, max: 60, step: 1 },
  notanThreshold: { min: 0, max: 0.9, step: 0.01 },
  intensity: { min: 0, max: 6, step: 0.1 },
  ambient: { min: 0, max: 2, step: 0.05 },
  rim: { min: 0, max: 2, step: 0.05 },
} as const;

export interface LightState {
  /** 方位角（度）：0 为正对镜头方向打光，正值来自右侧 */
  azimuth: number;
  /** 高度角（度）：正值来自上方 */
  elevation: number;
  intensity: number;
  ambient: number;
  rim: number;
}

/**
 * 一类人台上穿的衣服与姿势：关节角度（弧度，torso/joints.ts）与对应的预设（被微调后为 null），两者写的是同一份关节角度；
 * editing：关节微调中选中的关节（torso/skeleton.ts 的下标），没有选中时为 null
 */
export interface Dressed<K extends GarmentKind = GarmentKind> {
  kind: K;
  angles: TorsoAngles;
  presetId: string | null;
  /** 微调后 presetId 清空，仍保留落座时的座位。 */
  seat: ReturnType<typeof presetSeat>;
  editing: number | null;
}

export interface AppState {
  /** 界面语言 */
  locale: Locale;
  /** 手模类型 */
  style: HandStyle;
  /** 真人手模的骨感程度，0 为原始手模，1 为最大形变。 */
  boniness: number;
  subject: Subject;
  handsMode: HandsMode;
  /** 单手时显示哪只手 */
  singleSide: HandSide;
  /** 双手时手型与微调作用于哪只手（两只手的手型各自独立） */
  editSide: HandSide;
  /**
   * 每只手的关节角度（弧度，joints.ts），手的姿态只由它生成。三种来源都写这同一份数据：
   * 预设手型展开到这里，摄像头追踪逐帧写入，微调逐关节修改。
   */
  angles: Record<HandSide, JointAngles>;
  /** 当前手型对应的预设（被微调后为 null） */
  presetId: Record<HandSide, string | null>;
  /**
   * 褶皱：上装人台、衬衫的版型，每件衣服各自调过的面料参数，
   * 与各自穿哪件、什么姿势（Dressed）。
   * failure：本次布料计算的错误，仅用于提示和诊断，不保存到配置；
   * gpuProblem：用不了 WebGPU 的原因，这时衣服由 CPU 计算，同样不保存；
   * fineTuning：开启了关节微调，画面上显示可拖动的关节点；
   * held：风中定格，布停在这一刻
   */
  garment: {
    upperFigure: UpperFigure;
    fit: ShirtFit;
    /** 衬衫袖口到手臂的哪里（SLEEVE_LENGTH） */
    sleeve: number;
    /** 百褶裙腰头以下的长度（厘米）。未调节时使用原版长度。 */
    pleatedLength: number | null;
    /** 从领口往下，位 i 为 1 表示第 i + 1 颗纽扣解开。 */
    unbuttoned: number;
    /** 用户选定的模型精度（DETAIL），没选过为 null；读取旧存档时为存档的精度。实际用的精度见 clothDetail */
    chosenDetail: number | null;
    tuning: Record<GarmentKind, FabricTuning>;
    /** 吹着每件衣服的风 */
    wind: Record<GarmentKind, WindState>;
    failure: ClothFailure | null;
    gpuProblem: GpuProblem | null;
    archive: ArchiveStatus | null;
    fineTuning: boolean;
    /** 允许直接拖拽布面，和关节微调互斥。 */
    pulling: boolean;
    held: boolean;
  } & { [H in Category]: Dressed<KindOf[H]> };

  /** 手的摆放来源：预设摆放（单手居中、双手并排），或摄像头追踪到的位置与朝向 */
  source: PoseSource;
  tracking: {
    /** 正在开启摄像头时为识别模型的下载进度（0~1，下载完后等待摄像头权限时为 1）；未在开启时为 null */
    starting: number | null;
    /** 定格：不再把追踪结果写入关节角度，此时可以微调 */
    frozen: boolean;
    /** 倒计时定格的秒数 */
    timerSeconds: number;
    /** 倒计时剩余秒数；未在倒数时为 null */
    countdown: number | null;
  };

  shading: {
    mode: ShadingMode;
    skinTone: SkinTone;
    /** 二分：主光的受光强度（0~1）低于它为暗面 */
    notanThreshold: number;
    toonSteps: 2 | 3;
    lineWidth: number;
    /** 开始绘制结构线的表面法线夹角（度） */
    lineThreshold: number;
    lineShade: boolean;
    /** 衣服显示成半透明，用来看里面的身体 */
    seeThrough: boolean;
  };
  light: LightState;
  view: { fov: number; background: Background };
}

export const SKIN_TONES = ['#f1c7a8', '#d9a07c', '#a8714f', '#6b4630'] as const;
export type SkinTone = (typeof SKIN_TONES)[number];
/** 画布背景色（线稿模式下固定为纸色，不用这里的颜色） */
export const BACKGROUNDS = ['#f2f3f5', '#e6e4df', '#787878', '#171717'] as const;
export type Background = (typeof BACKGROUNDS)[number];

export const LIGHT_PRESETS: readonly { id: string; light: Pick<LightState, 'azimuth' | 'elevation' | 'rim'> }[] = [
  { id: 'rembrandt', light: { azimuth: -45, elevation: 40, rim: 0.2 } },
  { id: 'side', light: { azimuth: -90, elevation: 10, rim: 0.2 } },
  { id: 'front', light: { azimuth: 0, elevation: 15, rim: 0 } },
  { id: 'top', light: { azimuth: 0, elevation: 80, rim: 0.2 } },
  { id: 'under', light: { azimuth: 20, elevation: -55, rim: 0.2 } },
  { id: 'back', light: { azimuth: 160, elevation: 25, rim: 1.2 } },
];

const presetPose = (id: string) => ({ angles: torsoAnglesById(id), presetId: id, seat: presetSeat(id) });

export function createInitialState(locale: Locale): AppState {
  return {
    locale,
    style: 'realistic',
    boniness: 0.3,
    subject: 'hands',
    handsMode: 'single',
    singleSide: 'right',
    editSide: 'right',
    angles: { right: anglesById('relaxed'), left: anglesById('relaxed') },
    presetId: { right: 'relaxed', left: 'relaxed' },
    garment: {
      ...DEFAULT_CUT,
      chosenDetail: null,
      tuning: Object.fromEntries(GARMENT_KINDS.map((kind) => [kind, defaultTuning(kind)])) as Record<GarmentKind, FabricTuning>,
      wind: Object.fromEntries(GARMENT_KINDS.map((kind) => [kind, defaultWind(kind)])) as Record<GarmentKind, WindState>,
      failure: null,
      gpuProblem: null,
      archive: null,
      fineTuning: false,
      pulling: false,
      held: false,
      upper: { kind: 'shirt', ...presetPose(defaultPose('shirt')), editing: null },
      lower: { kind: 'pleated', ...presetPose(defaultPose('pleated')), editing: null },
      full: { kind: 'daxiushan', ...presetPose(defaultPose('daxiushan')), editing: null },
    },
    source: 'preset',
    tracking: { starting: null, frozen: false, timerSeconds: 5, countdown: null },
    shading: { mode: 'skin', skinTone: SKIN_TONES[0], notanThreshold: 0.35, toonSteps: 2, lineWidth: 1.5, lineThreshold: 12, lineShade: false, seeThrough: false },
    light: { azimuth: -45, elevation: 40, intensity: 2.6, ambient: 0.5, rim: 0.2 },
    view: { fov: 35, background: BACKGROUNDS[0] },
  };
}

/** 极简状态容器：update 内直接修改草稿，之后通知订阅者（附带修改前的快照便于比较） */
export class Store<T extends object> {
  private readonly listeners = new Set<(state: T, prev: T) => void>();

  constructor(private state: T) {}

  get(): Readonly<T> {
    return this.state;
  }

  update(mutate: (draft: T) => void): void {
    const prev = structuredClone(this.state);
    mutate(this.state);
    this.listeners.forEach((fn) => fn(this.state, prev));
  }

  subscribe(fn: (state: T, prev: T) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }
}

// ───────────────────────────── 状态操作 ─────────────────────────────

/** 显示的手 */
export const shownSides = (s: AppState): HandSide[] => (s.handsMode === 'single' ? [s.singleSide] : ['right', 'left']);

/** 手型与微调作用的手：单手时为显示的那只，双手时为选中编辑的那只 */
export const editedSide = (s: AppState): HandSide => (shownSides(s).length === 1 ? s.singleSide : s.editSide);

/** 部分手的关节角度 */
export type HandAngles = Partial<Record<HandSide, JointAngles>>;

/** 一帧摄像头追踪结果：正在追踪的手，以及本帧检测到的手的关节角度 */
export interface TrackedHands {
  sides: HandSide[];
  angles: HandAngles;
}

/** 写入追踪结果：追踪到几只手就显示几只，手型即追踪到的关节角度 */
export function applyTracking(s: AppState, { sides, angles }: TrackedHands): void {
  s.handsMode = sides.length === 2 ? 'both' : 'single';
  if (sides.length === 1) s.singleSide = sides[0];
  writeAngles(s, angles);
}

/** 定格：此后不再写入追踪结果，手型取定格时（平均）的关节角度 */
export function freezeTracking(s: AppState, settled: HandAngles): void {
  s.tracking.frozen = true;
  writeAngles(s, settled);
}

function writeAngles(s: AppState, angles: HandAngles): void {
  for (const side of Object.keys(angles) as HandSide[]) {
    s.angles[side] = angles[side]!;
    s.presetId[side] = null;
  }
}

/** 画面上是哪一类衣服；画的是手时为 null */
export const shownCategory = (s: Readonly<AppState>): Category | null => (s.subject === 'hands' ? null : s.subject);

/** 这一类衣服穿在哪个人台上 */
export const figureWorn = ({ garment }: Readonly<AppState>, category: Category): Figure => figureFor(category, garment.upperFigure);

/** 换到的画面：主体，以及同时换上的衣服 */
export interface Scene {
  subject: Subject;
  kind?: GarmentKind;
}

/** 这个画面里的人台；画手时为 null */
export const sceneFigure = (s: Readonly<AppState>, { subject }: Scene): Figure | null => (subject === 'hands' ? null : figureWorn(s, subject));

/** 换画面 */
export function setScene(s: AppState, { subject, kind }: Scene): void {
  if (s.subject !== subject) setSubject(s, subject);
  if (subject !== 'hands' && kind) alterGarment(s, (garment) => changeKind(garment[subject], kind));
}

/** 模型精度：所有衣服的网格点数是原来的几倍。用户没选过时，显卡用精细，CPU 慢得多，用性能 */
export function clothDetail({ chosenDetail, gpuProblem }: Readonly<AppState['garment']>): number {
  return chosenDetail ?? (gpuProblem ? DETAIL.fast : DETAIL.fine);
}

/** 换衣服：特意选过、新衣服也能摆的姿势留着，否则用它的默认姿势。微调过的角度只在能摆的姿势相同的衣服之间保留 */
function changeKind(worn: Dressed, kind: GarmentKind): void {
  const { presetId } = worn;
  const kept = presetId === null ? GARMENT_POSES[kind] === GARMENT_POSES[worn.kind] : presetId !== defaultPose(worn.kind) && hasPose(kind, presetId);
  Object.assign(worn, { kind }, kept ? null : presetPose(defaultPose(kind)));
}

/** 切换主体；摄像头只追踪手，切走时关闭 */
export function setSubject(s: AppState, subject: Subject): void {
  s.subject = subject;
  s.garment.archive = null;
  if (subject === 'hands') s.garment.pulling = false;
  s.garment.held = false;
  if (subject !== 'hands') s.source = 'preset';
}

/** 打开微调时先选中的关节 */
const FIRST_EDITED: Record<Category, number> = {
  upper: torsoJoint(limbName('elbow', 'right')), lower: torsoJoint(limbName('knee', 'right')), full: torsoJoint(limbName('elbow', 'right')),
};

/** 开关关节微调 */
export function setFineTuning(s: AppState, on: boolean): void {
  s.garment.fineTuning = on;
  if (on) s.garment.pulling = false;
  for (const category of CATEGORIES) s.garment[category].editing = on ? FIRST_EDITED[category] : null;
}

/** 改动衣服、姿势或风：褶子都要重新算，不再定格 */
export function alterGarment(s: AppState, edit: (garment: AppState['garment']) => void): void {
  edit(s.garment);
  s.garment.archive = null;
  s.garment.held = false;
}

export function applyTorsoPreset(s: AppState, category: Category, id: string): void {
  alterGarment(s, (garment) => Object.assign(garment[category], presetPose(id)));
}

/** 微调人台的姿势：写入改过的关节角度（弧度）。手臂碰到身体、两腿碰到一起就停在那里 */
export function setTorsoAngles(s: AppState, category: Category, angles: TorsoAngles): void {
  alterGarment(s, (garment) => {
    const { angles: from } = garment[category];
    Object.assign(garment[category], { angles: approach(figureWorn(s, category), from, angles), presetId: null });
  });
}

export function applyPreset(s: AppState, id: string): void {
  const side = editedSide(s);
  s.angles[side] = anglesById(id);
  s.presetId[side] = id;
}

/** 微调一个自由度（弧度） */
export function setAngle(s: AppState, index: number, value: number): void {
  const side = editedSide(s);
  s.angles[side][index] = value;
  s.presetId[side] = null;
}

