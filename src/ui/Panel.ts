import { MathUtils } from 'three';
import { HALVES, UPPER_FIGURES, type Half } from '../torso/figures';
import { KINDS, PLEATED_LENGTH, DEFAULT_PLEATED_LENGTH, SHARPNESS_RANGE, SHIRT_BUTTONS, SHIRT_FITS, SLEEVE_LENGTH, STIFFNESS_RANGE } from '../garment/garments';
import { ANGLE_LOWER, ANGLE_UPPER, JOINT_DOFS, type DofKind } from '../hand/joints';
import { POSE_PRESETS } from '../hand/presets';
import { FINGERS, FINGER_CHAINS, JOINTS, jointIndex, type Finger } from '../hand/skeleton';
import { HAND_STYLES } from '../hand/body';
import { MESSAGES, tr, type Messages } from '../i18n';
import {
  LIGHT_PRESETS,
  BACKGROUNDS,
  RANGES,
  SHADING_MODES,
  SKIN_TONES,
  TIMER_SECONDS,
  alterGarment,
  applyPreset,
  applyTorsoPreset,
  editedSide,
  shownHalf,
  shownSides,
  setAngle,
  setTorsoAngles,
  Store,
  type AppState,
} from '../state';
import { TORSO_LOWER, TORSO_UPPER, jointDofs } from '../torso/joints';
import { TORSO_PRESETS } from '../torso/presets';
import { ARM_JOINTS, LEG_JOINTS, SIDES as TORSO_SIDES, limbName, baseName, torsoJoint } from '../torso/skeleton';
import { button, chips, foldout, group, h, row, section, segmented, showWhen, slider, swatches, text, toggle, watch, type Binding, type Label } from './controls';
import { lightBox } from './LightBox';
import { WIND_FROM, WIND_SPEED } from '../garment/Wind';

export interface PanelActions {
  toggleCamera(): void;
  pressFreeze(): void;
  /** 在 store.update 的草稿上定格当前追踪到的手 */
  freeze(draft: AppState): void;
  /** 重新穿上当前的衣服 */
  redress(): void;
  /** 导出最近几秒的手部识别结果；网址不带 ?record 时为 null，不显示按钮 */
  exportTracking: (() => void) | null;
}

type S = Store<AppState>;
const deg = (v: number) => `${v}°`;
const isGarment = (s: Readonly<AppState>) => shownHalf(s) !== null;
const isHands = (s: Readonly<AppState>) => s.subject === 'hands';

/**
 * 右侧控制面板：姿势的来源在最上（手：摄像头；人台：姿势预设与微调），
 * 其余按「模型（手）/ 衣服 → 风（下装）→ 手型（手）→ 着色 → 光照 → 视角」的顺序
 */
export function createPanel(store: S, actions: PanelActions, cameraError: HTMLElement): HTMLElement {
  const panel = h(
    'aside',
    { class: 'panel' },
    showWhen(store, cameraSection(store, actions, cameraError), isHands),
    ...HALVES.map((half) => showWhen(store, torsoPoseSection(store, half), (s) => s.subject === half)),
    showWhen(store, modelSection(store), isHands),
    showWhen(store, garmentSection(store, actions), isGarment),
    showWhen(store, windSection(store), (s) => s.subject === 'lower'),
    showWhen(store, poseSection(store, actions), isHands),
    shadingSection(store),
    lightSection(store),
    viewSection(store),
  );
  store.subscribe((s, prev) => {
    if (s.subject !== prev.subject) panel.scrollTop = 0;
  });
  return panel;
}

const SIDES = [
  { value: 'left' as const, label: tr((m) => m.hands.left) },
  { value: 'right' as const, label: tr((m) => m.hands.right) },
];

/**
 * 手模的设置：单手、双手（预设模式下才可选；摄像头模式下手的数量由检测结果决定），单手时选左右，以及手模的类型与骨感
 */
function modelSection(store: S): HTMLElement {
  const handsMode = segmented(
    store,
    [
      { value: 'single', label: tr((m) => m.hands.single) },
      { value: 'both', label: tr((m) => m.hands.both) },
    ],
    { get: (s) => s.handsMode, set: (s, v) => (s.handsMode = v) },
  );
  const count = group(
    handsMode,
    showWhen(
      store,
      segmented(store, SIDES, { get: (s) => s.singleSide, set: (s, v) => (s.singleSide = v) }),
      (s) => s.handsMode === 'single',
    ),
  );
  const style = segmented(
    store,
    HAND_STYLES.map((value) => ({ value, label: tr((m) => m.hands[value]) })),
    { get: (s) => s.style, set: (s, v) => (s.style = v) },
  );
  const boniness = slider(
    store,
    tr((m) => m.hands.boniness),
    { min: 0, max: 100, step: 1, format: (v) => `${v}%` },
    { get: (s) => Math.round(s.boniness * 100), set: (s, v) => (s.boniness = v / 100) },
  );
  return section(store, 'model', tr((m) => m.hands.title), [
    showWhen(store, count, (s) => s.source === 'preset'),
    row(store, tr((m) => m.hands.style), style),
    showWhen(store, boniness, (s) => s.style === 'realistic'),
  ]);
}

/** 衣服：穿哪件、衬衫的版型、面料的软硬与折痕锐度（每件衣服各自记住）；衣服在大幅动作后缠住、翻折时可以重新穿上 */
function garmentSection(store: S, actions: PanelActions): HTMLElement {
  type Garment = AppState['garment'];
  const bind = <V>(get: (garment: Readonly<Garment>) => V, set: (garment: Garment, v: V) => void): Binding<AppState, V> => ({
    get: (s) => get(s.garment),
    set: (s, v) => alterGarment(s, (garment) => set(garment, v)),
  });
  const upperFigure = segmented(
    store,
    UPPER_FIGURES.map((value) => ({ value, label: tr((m) => m.garment.figures[value]) })),
    bind((g) => g.upperFigure, (g, v) => (g.upperFigure = v)),
  );
  const kindOf = (half: Half) =>
    segmented(
      store,
      KINDS[half].map((value) => ({ value, label: tr((m) => m.garment.kinds[value]) })),
      bind((g) => g[half].kind, (g, v) => (g[half].kind = v)),
    );
  const fit = segmented(
    store,
    SHIRT_FITS.map((value) => ({ value, label: tr((m) => m.garment.fits[value]) })),
    bind((g) => g.fit, (g, v) => (g.fit = v)),
  );
  const sleeve = slider(
    store,
    tr((m) => m.garment.sleeve),
    { ...SLEEVE_LENGTH, format: (v) => `${Math.round(MathUtils.mapLinear(v, SLEEVE_LENGTH.min, SLEEVE_LENGTH.max, 0, 100))}%`, ends: [tr((m) => m.garment.sleeveless), tr((m) => m.garment.long)] },
    bind((g) => g.sleeve, (g, v) => (g.sleeve = v)),
  );
  const pleatedLength = slider(
    store,
    tr((m) => m.garment.pleatedLength),
    { ...PLEATED_LENGTH, format: (v) => `${v} cm`, ends: [tr((m) => m.garment.short), tr((m) => m.garment.long)] },
    bind((g) => g.pleatedLength ?? DEFAULT_PLEATED_LENGTH, (g, v) => (g.pleatedLength = v)),
  );
  const unbutton = chips(
    store,
    Array.from({ length: SHIRT_BUTTONS }, (_, i) => ({ value: i, label: String(i + 1) })),
    (s, i) => Boolean(s.garment.unbuttoned & (1 << i)),
    (s, i) => (s.garment.unbuttoned ^= 1 << i),
    SHIRT_BUTTONS,
  );
  // 这一栏只在画面上是人台时显示
  const tuning = (s: Readonly<AppState>) => s.garment.tuning[s.garment[shownHalf(s) ?? 'upper'].kind];
  const isShirt = (s: Readonly<AppState>) => s.subject === 'upper' && s.garment.upper.kind === 'shirt';
  // 软硬按倍数的对数调节：滑杆的值是 log₂(倍数)，软一倍与硬一倍对称
  const stiffness = slider(
    store,
    tr((m) => m.garment.stiffness),
    {
      min: Math.log2(STIFFNESS_RANGE.min),
      max: Math.log2(STIFFNESS_RANGE.max),
      step: 0.1,
      format: (v) => `×${(2 ** v).toFixed(2)}`,
      ends: [tr((m) => m.garment.soft), tr((m) => m.garment.stiff)],
    },
    { get: (s) => Math.log2(tuning(s).stiffness), set: (s, v) => alterGarment(s, () => (tuning(s).stiffness = 2 ** v)) },
  );
  const sharpness = slider(
    store,
    tr((m) => m.garment.sharpness),
    { ...SHARPNESS_RANGE, step: 0.05, format: (v) => `${Math.round(v * 100)}%`, ends: [tr((m) => m.garment.rounded), tr((m) => m.garment.sharp)] },
    { get: (s) => tuning(s).sharpness, set: (s, v) => alterGarment(s, () => (tuning(s).sharpness = v)) },
  );
  return section(store, 'garment', tr((m) => m.garment.title), [
    ...HALVES.map((half) => showWhen(store, kindOf(half), (s) => s.subject === half)),
    showWhen(store, row(store, tr((m) => m.garment.figure), upperFigure), (s) => s.subject === 'upper'),
    showWhen(store, group(
      row(store, tr((m) => m.garment.fit), fit),
      row(store, tr((m) => m.garment.unbutton), unbutton),
    ), isShirt),
    showWhen(store, pleatedLength, (s) => s.subject === 'lower' && s.garment.lower.kind === 'pleated'),
    showWhen(store, sleeve, isShirt),
    stiffness,
    sharpness,
    button(store, tr((m) => m.garment.redress), () => {
      store.update((s) => (s.garment.held = false));
      actions.redress();
    }),
  ]);
}

/** 风：风速、吹来的方向；风中的裙摆一直在动，定格后停在这一刻，慢慢画 */
function windSection(store: S): HTMLElement {
  const speed = slider(
    store,
    tr((m) => m.wind.speed),
    { ...WIND_SPEED, step: 0.5, format: (v) => `${v.toFixed(1)} m/s`, ends: [tr((m) => m.wind.calm), tr((m) => m.wind.strong)] },
    { get: (s) => s.garment.wind.speed, set: (s, v) => alterGarment(s, (garment) => (garment.wind.speed = v)) },
  );
  const azimuth = segmented(
    store,
    WIND_FROM.map(({ id, azimuth: value }) => ({ value, label: tr((m) => m.wind.from[id]) })),
    { get: (s) => s.garment.wind.azimuth, set: (s, v) => alterGarment(s, (garment) => (garment.wind.azimuth = v)) },
  );
  const held = toggle(store, tr((m) => m.wind.hold), {
    get: (s) => s.garment.held,
    set: (s, v) => {
      s.garment.held = v;
      if (v) s.garment.pulling = false;
    },
  });
  return section(store, 'wind', tr((m) => m.wind.title), [
    speed,
    showWhen(store, group(row(store, tr((m) => m.wind.direction), azimuth), held), (s) => s.garment.wind.speed > 0),
  ]);
}

/**
 * 人台的姿势：预设；开启关节微调（画面底部的快捷栏）时画面上出现可拖动的关节点（PoseHandles.ts），
 * 这里显示选中关节的滑杆；拖动、选关节、滑杆改的是同一份状态
 */
function torsoPoseSection(store: S, half: Half): HTMLElement {
  type PartKey = keyof Messages['garment']['parts'];
  // 上半身：躯干（胸）与两臂各一组；下半身：躯干（骨盆）与两腿各一组。按人自己的左右，肢体末端没有自由度
  const limbs = half === 'upper' ? ({ name: 'arm', joints: ARM_JOINTS } as const) : ({ name: 'leg', joints: LEG_JOINTS } as const);
  const parts: { id: PartKey; joints: number[] }[] = [
    { id: 'trunk', joints: [torsoJoint(half === 'upper' ? 'chest' : 'pelvis')] },
    ...TORSO_SIDES.map((side) => ({
      id: `${limbs.name}-${side}` as const,
      joints: limbs.joints.map((j) => torsoJoint(limbName(j, side))).filter((joint) => jointDofs(joint).length > 0),
    })),
  ];
  type JointKey = keyof Messages['garment']['joints'];
  const groups = parts.map(({ id, joints }) => ({
    id,
    label: text(store, tr((m) => m.garment.parts[id])),
    initial: joints[0],
    joints: joints.map((joint) => ({
      id: joint,
      label: text(store, tr((m) => m.garment.joints[baseName(joint) as JointKey])),
      sliders: jointDofs(joint).map(({ key, index }) =>
        angleSlider(store, tr((m) => m.garment.dofs[key]), TORSO_LOWER[index], TORSO_UPPER[index], {
          get: (s) => s.garment[half].angles[index],
          set: (s, v) => setTorsoAngles(s, half, s.garment[half].angles.map((a, i) => (i === index ? v : a))),
        }),
      ),
    })),
  }));
  const editing: Binding<AppState, number | null> = { get: (s) => s.garment[half].editing, set: (s, joint) => (s.garment[half].editing = joint) };
  const editor = group(h('p', { class: 'hint' }, text(store, tr((m) => m.garment.fineTuneHint[half]))), ...jointEditor(store, editing, groups));
  return section(store, 'pose', tr((m) => m.garment.pose), [
    chips(
      store,
      TORSO_PRESETS[half].map((p) => ({ value: p.id, label: tr((m) => m.garment.presets[p.id]) })),
      (s, id) => s.garment[half].presetId === id,
      (s, id) => applyTorsoPreset(s, half, id),
      3,
    ),
    showWhen(store, editor, (s) => s.garment.fineTuning),
  ]);
}

/**
 * 手型：预设与逐关节微调。两者与摄像头追踪修改的是同一份关节角度，任何来源下都可用；
 * 追踪中编辑手型会先定格（否则下一帧就被追踪结果覆盖），手的朝向与位置保持追踪到的样子
 */
function poseSection(store: S, actions: PanelActions): HTMLElement {
  const edit = (s: AppState) => {
    if (s.source === 'camera' && !s.tracking.frozen) actions.freeze(s);
  };
  // 两只手时先选给哪只手设置：放在手型最上方，下面的预设与微调都作用于它
  const target = segmented(store, SIDES, { get: (s) => s.editSide, set: (s, v) => (s.editSide = v) });
  target.classList.add('tabs');
  const fine = foldout(store, tr((m) => m.pose.fineTune), handJointEditor(store, edit));
  return section(store, 'pose', tr((m) => m.pose.title), [
    showWhen(store, target, (s) => shownSides(s).length === 2),
    chips(
      store,
      POSE_PRESETS.map((p) => ({ value: p.id, label: tr((m) => m.pose.presets[p.id]) })),
      (s, id) => s.presetId[editedSide(s)] === id,
      (s, id) => {
        edit(s);
        applyPreset(s, id);
      },
      4,
    ),
    fine,
  ]);
}

/** 关节角度滑杆：显示为整数度，范围取活动范围 */
function angleSlider(store: S, label: (s: Readonly<AppState>) => string, lower: number, upper: number, bind: Binding<AppState, number>): HTMLElement {
  const [min, max] = [lower, upper].map((a) => Math.round(MathUtils.radToDeg(a)));
  return slider(store, label, { min, max, step: 1, format: deg }, {
    get: (s) => Math.round(MathUtils.radToDeg(bind.get(s))),
    set: (s, v) => bind.set(s, MathUtils.degToRad(v)),
  });
}

interface EditorJoint {
  id: number;
  label: Label<object>;
  sliders: HTMLElement[];
}

interface EditorGroup {
  id: string;
  label: Label<object>;
  /** 第一次切到这组时选中的关节 */
  initial: number;
  joints: EditorJoint[];
}

/**
 * 关节微调（手与上半身共用）：先选一组（手指、身体部位），再选组内的关节，只显示这个关节的自由度滑杆。
 * selected：选中的关节，没有为 null；切回一组时回到它上次选中的关节
 * （选择器的文字随界面语言，由调用方给出已绑定应用 Store 的文字节点）
 */
function jointEditor<T extends object, J extends number | null>(store: Store<T>, selected: Binding<T, J | number>, groups: EditorGroup[]): HTMLElement[] {
  const groupOf = (s: Readonly<T>) => groups.find((g) => g.joints.some((j) => j.id === selected.get(s)));
  const last = new Map(groups.map((g) => [g.id, g.initial]));
  watch(store, (s) => {
    const g = groupOf(s);
    if (g) last.set(g.id, selected.get(s)!);
  });
  const groupPicker = segmented(
    store,
    groups.map((g) => ({ value: g.id, label: g.label })),
    { get: (s) => groupOf(s)?.id ?? '', set: (s, id) => selected.set(s, last.get(id)!) },
  );
  // 组是作用对象，用页签；关节在其下用分段选择，层级分明
  groupPicker.classList.add('tabs');
  const jointPickers = groups.map((g) =>
    showWhen(store, segmented<T, J | number>(store, g.joints.map((j) => ({ value: j.id, label: j.label })), selected), (s) => groupOf(s) === g),
  );
  const sliderGroups = groups.flatMap((g) => g.joints.map((j) => showWhen(store, group(...j.sliders), (s) => selected.get(s) === j.id)));
  return [group(groupPicker, ...jointPickers), ...sliderGroups];
}

type JointKey = keyof Messages['pose']['joints'];
type DofKey = keyof Messages['pose']['dofs'];

/** 关节以其远侧骨骼命名：掌骨起点为腕掌关节、近节指骨起点为掌指关节……拇指没有中节指骨，末节起点即指间关节 */
function jointKey(finger: Finger, joint: number): JointKey {
  const name = JOINTS[joint];
  if (name.endsWith('metacarpal')) return 'carpometacarpal';
  if (name.endsWith('proximal')) return 'metacarpophalangeal';
  if (name.endsWith('intermediate')) return 'proximal';
  return finger === 'thumb' ? 'interphalangeal' : 'distal';
}

/** 各自由度的滑杆标题，顺序与 joints.ts 一致；四指掌骨只能屈曲，即握拳时的掌弓收拢 */
function dofKeys(kind: DofKind, joint: JointKey): DofKey[] {
  if (kind === 'opposition') return ['abduction', 'adduction', 'rotation'];
  if (kind === 'saddle') return ['flexion', 'spread'];
  return [joint === 'carpometacarpal' ? 'cup' : 'flexion'];
}

/** 手的关节微调：每根手指一组；滑杆显示并修改正在编辑的那只手，修改前先调用 edit。默认各手指选掌指关节：最常调 */
function handJointEditor(store: S, edit: (s: AppState) => void): HTMLElement[] {
  const groups = FINGERS.map((finger) => {
    const dofs = JOINT_DOFS.filter((d) => FINGER_CHAINS[finger].map(jointIndex).includes(d.joint));
    return {
      id: finger,
      label: text(store, tr((m) => m.pose.fingers[finger])),
      initial: jointIndex(FINGER_CHAINS[finger][1]),
      joints: dofs.map(({ joint, kind, offset }) => ({
        id: joint,
        label: text(store, tr((m) => m.pose.joints[jointKey(finger, joint)])),
        sliders: dofKeys(kind, jointKey(finger, joint)).map((dof, k) => {
          const i = offset + k;
          return angleSlider(store, tr((m) => m.pose.dofs[dof]), ANGLE_LOWER[i], ANGLE_UPPER[i], {
            get: (s) => s.angles[editedSide(s)][i],
            set: (s, v) => {
              edit(s);
              setAngle(s, i, v);
            },
          });
        }),
      })),
    };
  });
  // 选中哪个关节只是面板的浏览位置，放在面板自己的小 Store 里，不进应用状态
  const picked = new Store({ joint: groups.find((g) => g.id === 'index')!.initial });
  return jointEditor(picked, { get: (s) => s.joint, set: (s, joint) => (s.joint = joint) }, groups);
}

/**
 * 摄像头：未开启时只有开启按钮（主操作）；开启后按钮退为次要的「停止」，
 * 下面是出错原因（有时才显示）、倒计时定格（秒数与按钮同一行、等高），网址带 ?record 时还有导出。
 */
function cameraSection(store: S, actions: PanelActions, error: HTMLElement): HTMLElement {
  const power = button(store, '', actions.toggleCamera, 'primary');
  watch(store, (s) => {
    const m = MESSAGES[s.locale].camera;
    const on = s.source === 'camera';
    const { starting } = s.tracking;
    const busy = starting !== null;
    // 开启中：先下载识别模型（按钮显示进度），再等待摄像头权限；按钮转圈并禁用，避免重复开启
    power.textContent = on ? m.stop : !busy ? m.start : starting < 1 ? m.loadingModel(Math.round(starting * 100)) : m.opening;
    power.classList.toggle('primary', !on);
    power.classList.toggle('loading', busy);
    power.style.setProperty('--progress', busy ? `${starting * 100}%` : '0%');
    power.disabled = busy;
    power.setAttribute('aria-busy', String(busy));
  });
  const tracking = group(
    freezeTimer(store, actions),
    ...(actions.exportTracking ? [button(store, tr((m) => m.camera.export), actions.exportTracking)] : []),
  );
  return section(
    store,
    'camera',
    tr((m) => m.camera.title),
    [
      power,
      // 出错原因（出错时已退出摄像头模式）独立于下面的追踪操作，有内容就显示
      error,
      showWhen(store, tracking, (s) => s.source === 'camera'),
    ],
    tr((m) => m.camera.hint),
  );
}

/** 倒计时定格：选秒数 + 一个按钮（开始倒数 / 取消 / 定格后继续追踪） */
function freezeTimer(store: S, actions: PanelActions): HTMLElement {
  const start = button(store, '', actions.pressFreeze);
  watch(store, (s) => {
    const m = MESSAGES[s.locale].camera;
    const { countdown, frozen } = s.tracking;
    start.textContent = countdown !== null ? m.cancel(countdown) : frozen ? m.resume : m.freeze;
    start.classList.toggle('counting', countdown !== null);
    // 追踪中定格是主操作；倒数时退为可取消的状态按钮
    start.classList.toggle('primary', countdown === null);
  });
  const seconds = segmented(
    store,
    TIMER_SECONDS.map((n) => ({ value: n, label: `${n}s` })),
    { get: (s) => s.tracking.timerSeconds, set: (s, v) => (s.tracking.timerSeconds = v) },
  );
  start.classList.add('grow');
  return h('div', { class: 'inline' }, seconds, start);
}

function shadingSection(store: S): HTMLElement {
  const isLine = (s: Readonly<AppState>) => s.shading.mode === 'lineart';
  const tones = swatches(store, SKIN_TONES, { get: (s) => s.shading.skinTone, set: (s, v) => (s.shading.skinTone = v) });
  const levels = segmented(
    store,
    [
      { value: 2 as const, label: tr((m) => m.shading.twoLevels) },
      { value: 3 as const, label: tr((m) => m.shading.threeLevels) },
    ],
    { get: (s) => s.shading.toonSteps, set: (s, v) => (s.shading.toonSteps = v) },
  );
  return section(store, 'shading', tr((m) => m.shading.title), [
    chips(
      store,
      SHADING_MODES.map((mode) => ({
        value: mode,
        label: tr((m) => m.shading.modes[mode].name),
        title: tr((m) => m.shading.modes[mode].hint),
      })),
      (s, id) => s.shading.mode === id,
      (s, id) => (s.shading.mode = id as AppState['shading']['mode']),
      3,
    ),
    // 块面手按体块着色、人台用衣服的颜色，不用肤色
    showWhen(store, row(store, tr((m) => m.shading.skinTone), tones), (s) => s.shading.mode === 'skin' && s.style !== 'planar' && isHands(s)),
    showWhen(
      store,
      slider(
        store,
        tr((m) => m.shading.threshold),
        { ...RANGES.notanThreshold, format: (v) => `${Math.round(v * 100)}%`, ends: [tr((m) => m.shading.lessShadow), tr((m) => m.shading.moreShadow)] },
        { get: (s) => s.shading.notanThreshold, set: (s, v) => (s.shading.notanThreshold = v) },
      ),
      (s) => s.shading.mode === 'notan',
    ),
    showWhen(store, row(store, tr((m) => m.shading.levels), levels), (s) => isLine(s) && s.shading.lineShade),
    showWhen(
      store,
      group(
        slider(
          store,
          tr((m) => m.shading.lineWidth),
          { ...RANGES.lineWidth, format: (v) => `${v}px` },
          { get: (s) => s.shading.lineWidth, set: (s, v) => (s.shading.lineWidth = v) },
        ),
        slider(
          store,
          tr((m) => m.shading.lineThreshold),
          { ...RANGES.lineThreshold, format: (v) => `${v}°`, ends: [tr((m) => m.shading.moreLines), tr((m) => m.shading.fewerLines)] },
          { get: (s) => s.shading.lineThreshold, set: (s, v) => (s.shading.lineThreshold = v) },
        ),
        toggle(store, tr((m) => m.shading.lineShade), { get: (s) => s.shading.lineShade, set: (s, v) => (s.shading.lineShade = v) }),
      ),
      isLine,
    ),
  ]);
}

function lightSection(store: S): HTMLElement {
  const light = <K extends keyof AppState['light']>(key: K): Binding<AppState, AppState['light'][K]> => ({
    get: (s) => s.light[key],
    set: (s, v) => (s.light[key] = v),
  });
  // 强度调得少，收在折叠组里
  const strength = foldout(
    store,
    tr((m) => m.light.strength),
    [
      group(
        slider(store, tr((m) => m.light.key), { ...RANGES.intensity, format: (v) => v.toFixed(1) }, light('intensity')),
        slider(store, tr((m) => m.light.ambient), { ...RANGES.ambient, format: (v) => v.toFixed(2) }, light('ambient')),
        slider(store, tr((m) => m.light.rim), { ...RANGES.rim, format: (v) => v.toFixed(2) }, light('rim')),
      ),
    ],
  );
  return section(store, 'light', tr((m) => m.light.title), [
    chips(
      store,
      LIGHT_PRESETS.map((p) => ({ value: p.id, label: tr((m) => m.light.presets[p.id]) })),
      (s, id) => {
        const p = LIGHT_PRESETS.find((x) => x.id === id)!.light;
        return s.light.azimuth === p.azimuth && s.light.elevation === p.elevation;
      },
      (s, id) => Object.assign(s.light, LIGHT_PRESETS.find((x) => x.id === id)!.light),
      3,
    ),
    lightBox(store),
    strength,
  ]);
}

function viewSection(store: S): HTMLElement {
  const view = <K extends keyof AppState['view']>(key: K): Binding<AppState, AppState['view'][K]> => ({
    get: (s) => s.view[key],
    set: (s, v) => (s.view[key] = v),
  });
  const fov = slider(
    store,
    tr((m) => m.view.perspective),
    { ...RANGES.fov, format: deg, ends: [tr((m) => m.view.telephoto), tr((m) => m.view.wide)] },
    view('fov'),
  );
  return section(store, 'view', tr((m) => m.view.title), [fov, row(store, tr((m) => m.view.background), swatches(store, BACKGROUNDS, view('background')))]);
}
