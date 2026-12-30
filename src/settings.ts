import { CATEGORIES, UPPER_FIGURES, type Category } from './torso/figures';
import { DETAIL, GARMENT_KINDS, KINDS, PLEATED_LENGTH, SHARPNESS_RANGE, SHIRT_BUTTONS, SHIRT_FITS, SLEEVE_LENGTH, STIFFNESS_RANGE, type FabricTuning } from './garment/garments';
import { WIND_FROM, WIND_SPEED, type WindState } from './garment/Wind';
import { HAND_STYLES } from './hand/body';
import { ANGLE_LOWER, ANGLE_UPPER, type JointAngles } from './hand/joints';
import { anglesById, POSE_PRESETS } from './hand/presets';
import type { Locale } from './i18n';
import type { CameraRig, Framing } from './render/CameraRig';
import {
  BACKGROUNDS, RANGES, SHADING_MODES, SKIN_TONES, SUBJECTS, TIMER_SECONDS,
  applyTorsoPreset, createInitialState, type AppState, type Store,
} from './state';
import { TORSO_LOWER, TORSO_UPPER, type TorsoAngles } from './torso/joints';
import { GARMENT_POSES } from './garment/poses';
import { presetSeat } from './torso/presets';

export const STORAGE_KEY = 'handref.settings';
const SIDES = ['left', 'right'] as const;

// 预设只记 id，微调或定格后才保存角度，避免同一姿势有两份数据。
type Pose = Pick<AppState, 'subject' | 'handsMode' | 'singleSide' | 'editSide'> & {
  left: string | JointAngles;
  right: string | JointAngles;
};

export interface Settings extends Pick<AppState, 'style' | 'boniness' | 'shading' | 'light' | 'view'> {
  pose: Pose;
  garment: Pick<AppState['garment'], 'upperFigure' | 'fit' | 'sleeve' | 'pleatedLength' | 'tuning' | 'wind' | 'unbuttoned' | 'chosenDetail'> & { [H in Category]: { kind: AppState['garment'][H]['kind']; pose: string | TorsoAngles; seat?: string } };
  timerSeconds: number;
  framing: Framing;
}

function capturePose(s: Readonly<AppState>): Pose {
  return {
    subject: s.subject, handsMode: s.handsMode, singleSide: s.singleSide, editSide: s.editSide,
    left: s.presetId.left ?? s.angles.left.slice(),
    right: s.presetId.right ?? s.angles.right.slice(),
  };
}

function captureGarment({ garment }: Readonly<AppState>): Settings['garment'] {
  const { upperFigure, fit, sleeve, pleatedLength, tuning, wind, unbuttoned, chosenDetail, upper, lower, full } = garment;
  const worn = ({ kind, presetId, angles, seat }: AppState['garment'][Category]) => ({ kind, pose: presetId ?? angles.slice(), seat: presetId ? undefined : seat?.id });
  return { upperFigure, fit, sleeve, pleatedLength, tuning, wind, unbuttoned, chosenDetail, upper: worn(upper), lower: worn(lower), full: worn(full) } as Settings['garment'];
}

const live = (s: Readonly<AppState>) => s.source === 'camera' && !s.tracking.frozen;

/** 追踪开始前保留上一个稳定手型，直到用户明确选定或定格新的姿势。 */
export function observeSettings(store: Store<AppState>, rig: Pick<CameraRig, 'framing'>) {
  let pose = capturePose(store.get());
  let framing = rig.framing;
  store.subscribe((s, prev) => {
    if (live(s) && !live(prev)) pose = capturePose(prev);
  });
  return (): string => {
    const s = store.get();
    const { style, boniness, shading, light, view } = s;
    // 摄像头会自动重新取景，恢复预设布局时沿用手动构图。
    if (s.source === 'preset') framing = rig.framing;
    const settings: Settings = {
      style, boniness, shading, light, view, framing,
      pose: live(s) ? pose : capturePose(s),
      garment: captureGarment(s),
      timerSeconds: s.tracking.timerSeconds,
    };
    return JSON.stringify(settings);
  };
}

function inRange(value: number, { min, max }: { min: number; max: number }): boolean {
  return Number.isFinite(value) && value >= min && value <= max;
}

function validPose(pose: string | number[], presets: readonly string[], lower: readonly number[], upper: readonly number[]): boolean {
  if (typeof pose === 'string') return presets.includes(pose);
  return Array.isArray(pose) && pose.length === lower.length &&
    pose.every((a, i) => Number.isFinite(a) && a >= lower[i] && a <= upper[i]);
}

function validTuning(t: FabricTuning | undefined): boolean {
  return t !== undefined && inRange(t.stiffness, STIFFNESS_RANGE) && inRange(t.sharpness, SHARPNESS_RANGE);
}

function validWind(w: WindState | undefined): boolean {
  return w !== undefined && inRange(w.speed, WIND_SPEED) && WIND_FROM.some((from) => from.azimuth === w.azimuth);
}

function validGarment(g: Settings['garment']): boolean {
  if (CATEGORIES.some((category) => g[category].seat !== undefined && (typeof g[category].pose === 'string' || !presetSeat(g[category].seat!)))) return false;
  return (g.pleatedLength === null || (Number.isInteger(g.pleatedLength) && inRange(g.pleatedLength, PLEATED_LENGTH))) &&
    Number.isInteger(g.unbuttoned) && g.unbuttoned >= 0 && g.unbuttoned < 2 ** SHIRT_BUTTONS &&
    UPPER_FIGURES.includes(g.upperFigure) && SHIRT_FITS.includes(g.fit) && inRange(g.sleeve, SLEEVE_LENGTH) && (g.chosenDetail === null || inRange(g.chosenDetail, { min: DETAIL.fast, max: DETAIL.fine })) && GARMENT_KINDS.every((kind) => validTuning(g.tuning?.[kind]) && validWind(g.wind?.[kind])) &&
    CATEGORIES.every((category) => (KINDS[category] as readonly string[]).includes(g[category].kind) && validPose(g[category].pose, GARMENT_POSES[g[category].kind], TORSO_LOWER, TORSO_UPPER));
}

function validFraming(f: Framing): boolean {
  return (f.manual === undefined || f.manual === true) &&
    [f.position, f.target, f.up].every((v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite)) &&
    f.position.some((n, i) => n !== f.target[i]) && Math.hypot(...f.up) > 0;
}

function valid(s: Settings): boolean {
  const { pose, shading, light, view } = s;
  const poses = SUBJECTS.includes(pose.subject) && (pose.handsMode === 'single' || pose.handsMode === 'both') &&
    SIDES.includes(pose.singleSide) && SIDES.includes(pose.editSide) &&
    SIDES.every((side) => validPose(pose[side], POSE_PRESETS.map(({ id }) => id), ANGLE_LOWER, ANGLE_UPPER));
  const material = SHADING_MODES.includes(shading.mode) && SKIN_TONES.includes(shading.skinTone) &&
    (shading.toonSteps === 2 || shading.toonSteps === 3) && typeof shading.lineShade === 'boolean' && typeof shading.seeThrough === 'boolean' &&
    inRange(shading.lineWidth, RANGES.lineWidth) && inRange(shading.lineThreshold, RANGES.lineThreshold) &&
    inRange(shading.notanThreshold, RANGES.notanThreshold);
  const lighting = inRange(light.azimuth, { min: -180, max: 180 }) && inRange(light.elevation, { min: -90, max: 90 }) &&
    inRange(light.intensity, RANGES.intensity) && inRange(light.ambient, RANGES.ambient) && inRange(light.rim, RANGES.rim);
  const camera = BACKGROUNDS.includes(view.background) && inRange(view.fov, RANGES.fov) && validFraming(s.framing);
  return poses && material && lighting && camera && TIMER_SECONDS.includes(s.timerSeconds) &&
    HAND_STYLES.includes(s.style) && validGarment(s.garment) && inRange(s.boniness, { min: 0, max: 1 });
}

/** 只恢复配置字段。摄像头、下载和倒计时一律从空闲状态开始。 */
export function loadSettings(locale: Locale, read = () => localStorage.getItem(STORAGE_KEY)) {
  const state = createInitialState(locale);
  const defaults = { state, framing: null };
  try {
    const raw = read();
    if (!raw) return defaults;
    const settings: Settings = JSON.parse(raw);
    if (!valid(settings)) return defaults;
    const { pose, timerSeconds, framing, style, boniness, shading, light, view } = settings;
    const { subject, handsMode, singleSide, editSide } = pose;
    Object.assign(state, { style, boniness, shading, light, view, subject, handsMode, singleSide, editSide });
    state.tracking.timerSeconds = timerSeconds;
    const { upperFigure, fit, sleeve, pleatedLength, tuning, wind, unbuttoned, chosenDetail } = settings.garment;
    Object.assign(state.garment, { upperFigure, fit, sleeve, pleatedLength, tuning, wind, unbuttoned, chosenDetail });
    for (const category of CATEGORIES) {
      const { kind, pose: worn, seat } = settings.garment[category];
      Object.assign(state.garment[category], { kind });
      if (typeof worn === 'string') applyTorsoPreset(state, category, worn);
      else Object.assign(state.garment[category], { angles: worn, presetId: null, seat: seat ? presetSeat(seat) : null });
    }
    for (const side of SIDES) {
      const value = pose[side];
      state.presetId[side] = typeof value === 'string' ? value : null;
      state.angles[side] = typeof value === 'string' ? anglesById(value) : value;
    }
    return { state, framing };
  } catch {
    // 浏览器禁用站点存储或本地记录损坏时，仍允许打开工具。
    return defaults;
  }
}

export function persistSettings(store: Store<AppState>, rig: CameraRig): void {
  const snapshot = observeSettings(store, rig);
  let previous = snapshot();
  let timer: number | undefined;

  // 合并连续拖动，离开页面时同步提交最后一次修改。实时追踪帧不进入存储。
  function flush() {
    if (timer === undefined) return;
    window.clearTimeout(timer);
    timer = undefined;
    const data = snapshot();
    if (previous === data) return;
    try {
      localStorage.setItem(STORAGE_KEY, data);
      previous = data;
    } catch (error) {
      console.warn('无法保存 HandRef 设置', error);
    }
  }

  function schedule() {
    timer ??= window.setTimeout(flush, 200);
  }

  store.subscribe(schedule);
  rig.onChange(schedule);
  window.addEventListener('pagehide', flush);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) flush();
  });
}
