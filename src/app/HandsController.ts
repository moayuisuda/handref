import { Group, Quaternion, Vector2, Vector3, type Material } from 'three';
import { measureGirth } from '../hand/girth';
import type { HandAsset } from '../hand/HandAsset';
import { HandModel, type HandFrame } from '../hand/HandModel';
import { averageAngles, poseFromAngles, type JointAngles } from '../hand/joints';
import { createPose, slerpPose, type HandPose } from '../hand/pose';
import { CANONICAL_ORIENTATION, PAIR_PLACEMENT, SINGLE_PLACEMENT } from '../hand/presets';
import type { HandSide } from '../hand/skeleton';
import { averageQuaternions } from '../math/average';
import { shownSides, type AppState, type HandAngles, type TrackedHands } from '../state';
import type { TrackedHand, TrackingFrame } from '../tracking/HandTracker';
import { mirrorObservation, observeHand, palmSpan, type HandObservation } from '../tracking/geometry';
import { HandFitter, type FitConstraint } from '../tracking/HandFitter';
import { HandInteraction } from '../tracking/HandInteraction';
import { restLandmarks } from '../tracking/landmarks';

const SIDES: readonly HandSide[] = ['right', 'left'];
/** 指数平滑速率（1/秒）：切换手型时柔和过渡；追踪时足够跟手又能滤掉抖动 */
const PRESET_RATE = 9;
const TRACKING_RATE = 22;
/** 单只手的包围半径（米），用于镜头取景 */
const HAND_RADIUS = 0.125;
/** 追踪中一只手连续多久没被检测到就隐藏（毫秒）；短暂漏检不闪烁 */
const LOST_TIMEOUT = 400;
/** 定格时平均的时间窗口（毫秒） */
const FREEZE_WINDOW = 500;
/** MediaPipe 左右判断的置信度低于此值、或拟合误差（米）超过此值时，去试拟合另一侧 */
const CONFIDENT_SCORE = 0.9;
const SUSPECT_ERROR = 0.006;
/** 另一侧的拟合误差须小于当前的这一比例才改判，避免两种假设相近时来回跳 */
const MIRROR_MARGIN = 0.75;
interface HandTarget {
  pose: HandPose;
  position: Vector3;
  quaternion: Quaternion;
}

/** 一只手在画面中的位置：各关键点的平均（像素） */
function imageCenter(hand: TrackedHand): Vector2 {
  const center = new Vector2();
  for (const p of hand.image) center.add(new Vector2(p.x, p.y));
  return center.divideScalar(hand.image.length);
}

/** 一帧追踪结果（右手空间）：关节角度、整手朝向，以及手部中心在摄像头空间的位置 */
interface Sample {
  time: number;
  angles: JointAngles;
  rotation: Quaternion;
  position: Vector3;
}

/**
 * 管理左右两只手，由状态计算每只手的目标姿态与摆放，每帧平滑逼近目标。
 * 手的姿态只由状态中的关节角度生成（预设、追踪、微调写的是同一份）；摆放则分来源：
 *   - 预设模式：双手布局；
 *   - 摄像头模式：追踪到的整手朝向与位置。
 * 追踪本身（track）只拟合并记录结果，由调用方把关节角度写入状态。
 */
export class HandsController {
  readonly group = new Group();
  readonly hands: Record<HandSide, HandModel>;

  /** 在拟合前取本帧的附加约束。备用拟合器独立起算，不沿用另一侧的遮挡历史。 */
  trackingConstraint?: (fit: HandFitter, obs: HandObservation, fresh: boolean, hand: TrackedHand) => FitConstraint | undefined;

  private readonly targets: Record<HandSide, HandTarget>;
  /** 每只（显示的）手各自一个拟合器：追踪时以该手上一帧的解为起点 */
  private fitters: Record<HandSide, HandFitter>;
  /** 每只（显示的）手最近 FREEZE_WINDOW 毫秒的追踪结果：最后一个即当前摆放，定格时取平均 */
  private readonly samples: Record<HandSide, Sample[]> = { right: [], left: [] };
  /** 判断左右时用来试拟合另一侧的备用拟合器 */
  private probe: HandFitter;
  /** 双手的联合求解：远近与不互相穿过 */
  private readonly interaction: HandInteraction;
  /** 模型手掌刚性线段总长：画面像素按它换算成模型尺寸 */
  private readonly modelPalmSpan: number;
  private rate = PRESET_RATE;
  /** 追踪中每只（显示的）手最后一次被检测到的时间 */
  private readonly lastSeen: Record<HandSide, number> = { right: -Infinity, left: -Infinity };
  /** 每只（显示的）手最后一次被检测到时在画面中的位置（关键点的平均，像素），用来识别重复检测 */
  private readonly lastImageCenter: Record<HandSide, Vector2> = { right: new Vector2(), left: new Vector2() };
  /** 追踪中摄像头所在的方向（从显示的手的中心指向摄像头，单位向量）；未追踪时为 null */
  private webcam: Vector3 | null = null;

  constructor(private readonly asset: HandAsset, material: Material) {
    this.hands = {
      right: new HandModel(asset, material, 'right'),
      left: new HandModel(asset, material, 'left'),
    };
    this.targets = {
      right: { pose: createPose(asset.rig), position: new Vector3(), quaternion: new Quaternion() },
      left: { pose: createPose(asset.rig), position: new Vector3(), quaternion: new Quaternion() },
    };
    this.fitters = { right: new HandFitter(asset), left: new HandFitter(asset) };
    this.probe = new HandFitter(asset);
    this.interaction = new HandInteraction(measureGirth(asset));
    this.modelPalmSpan = palmSpan(restLandmarks(asset.rig));
    this.group.add(this.hands.right.root, this.hands.left.root);
  }

  get visibleHands(): HandModel[] {
    return SIDES.map((s) => this.hands[s]).filter((h) => h.visible);
  }

  set material(material: Material) {
    for (const side of SIDES) this.hands[side].material = material;
  }

  /** 显示用的手模；姿态求解与摄像头拟合始终基于原始手模（各手模关节朝向一致，姿态通用） */
  set body(asset: HandAsset) {
    for (const side of SIDES) this.hands[side].body = asset;
  }

  /** 状态变化时调用：更新显示哪些手、各自的姿态与摆放。摄像头模式下还没追踪到的手保持预设摆放 */
  sync(s: AppState): void {
    const camera = s.source === 'camera';
    this.rate = camera ? TRACKING_RATE : PRESET_RATE;
    const shown = shownSides(s);
    const placement = s.handsMode === 'both' ? PAIR_PLACEMENT : SINGLE_PLACEMENT;
    for (const side of SIDES) {
      this.hands[side].visible = shown.includes(side);
      this.hands[side].boniness = s.boniness;
      const target = this.targets[side];
      poseFromAngles(this.asset.rig, s.angles[side], target.pose);
      target.position.copy(placement.position);
      target.quaternion.multiplyQuaternions(placement.rotation, CANONICAL_ORIENTATION);
    }
    if (camera) this.placeTracked(shown.filter((side) => this.samples[side].length > 0));
  }

  /**
   * 摄像头帧：拟合每只检测到的手并记录结果，返回正在追踪的手与本帧的关节角度；画面中没有手时返回 null
   * （保留最后的姿势，方便放下手后继续对照）。
   */
  track(frame: TrackingFrame, now: number): TrackedHands | null {
    if (frame.hands.length === 0) return null;

    // 置信度高的手先定左右；两只手被判成同一侧时，后一只只能是另一侧（是重复检测则丢弃，见 isDuplicate）
    const taken = new Map<HandSide, Vector2>();
    for (const hand of [...frame.hands].sort((a, b) => b.score - a.score)) {
      const candidates = [hand.side, opposite(hand.side)].filter((side) => !taken.has(side));
      if (candidates.length === 0) break;
      const center = imageCenter(hand);
      const owner = taken.get(hand.side);
      if (owner && this.isDuplicate(center, owner, candidates[0], now)) continue;
      taken.set(this.fitHand(hand, candidates, frame, now), center);
    }

    // 两只手：联合求解远近与不穿插（可能改动两手的解）；按真实左右排序，时序先验前后帧一致
    const sides = SIDES.filter((side) => taken.has(side));
    for (const side of sides) this.lastImageCenter[displaySideOf(side)].copy(taken.get(side)!);
    const fitterOf = (side: HandSide) => this.fitters[displaySideOf(side)];
    let scales = [1];
    if (sides.length === 2) {
      scales = this.interaction.solve([{ fitter: fitterOf('right'), mirrored: false }, { fitter: fitterOf('left'), mirrored: true }], now);
    } else this.interaction.reset();

    const angles: HandAngles = {};
    sides.forEach((side, i) => {
      const display = displaySideOf(side);
      const fitter = this.fitters[display];
      // 位置在右手空间求出：真实左手翻回摄像头空间、镜像显示再整体翻转，两者抵消；真实右手只需镜像翻转
      const position = fitter.handCenter(new Vector3()).multiplyScalar(scales[i]);
      if (side === 'right') flipX(position);
      this.lastSeen[display] = now;
      this.remember(display, { time: now, angles: fitter.angles(), rotation: fitter.wristRotation(new Quaternion()), position });
      angles[display] = fitter.angles();
    });
    return { sides: SIDES.filter((side) => now - this.lastSeen[side] < LOST_TIMEOUT), angles };
  }

  /**
   * 定格：每只手的追踪结果换成最后 FREEZE_WINDOW 毫秒内各帧的平均（倒计时定格时手是静止的，各帧的识别噪声相互抵消），
   * 返回平均后的关节角度，由调用方写入状态。
   */
  settle(sides: readonly HandSide[]): HandAngles {
    const settled: HandAngles = {};
    for (const side of sides) {
      const samples = this.samples[side];
      if (samples.length === 0) continue;
      const position = new Vector3();
      samples.forEach((h) => position.add(h.position));
      const mean: Sample = {
        time: samples[samples.length - 1].time,
        angles: averageAngles(samples.map((h) => h.angles)),
        rotation: averageQuaternions(samples.map((h) => h.rotation), new Quaternion()),
        position: position.divideScalar(samples.length),
      };
      this.samples[side] = [mean];
      settled[side] = mean.angles;
    }
    return settled;
  }

  /** 按追踪结果摆放：整手朝向与位置取追踪结果；位置以这些手的中点为中心（单手即居中），左手位于镜像节点下，X 取反 */
  private placeTracked(sides: HandSide[]): void {
    if (sides.length === 0) return;
    const latest = sides.map((side) => this.samples[side][this.samples[side].length - 1]);
    const placed = latest.map((h) => h.position);
    const center = new Vector3();
    placed.forEach((p) => center.add(p));
    center.divideScalar(placed.length);
    // 手按摄像头坐标系摆放后以中心居中：摄像头（原点）相对居中后的手位于 −center
    this.webcam = center.clone().negate().normalize();
    sides.forEach((side, i) => {
      const target = this.targets[side];
      target.quaternion.copy(latest[i].rotation);
      const p = target.position.subVectors(placed[i], center);
      if (side === 'left') flipX(p);
    });
  }

  /**
   * 拟合一只手，返回它真实的左右（结果在该侧显示的拟合器中）。
   * MediaPipe 的左右判断偶尔出错（尤其手背朝镜头时），而左手的关键点无法被右手模型很好地对齐：
   * 刚出现时判断置信度不高、或按判断的一侧拟合误差偏大时，再按另一侧试拟合，误差明显更小就改判。
   */
  private fitHand(hand: TrackedHand, candidates: HandSide[], frame: TrackingFrame, now: number): HandSide {
    const observation = observeHand(hand, frame.width, frame.height, this.modelPalmSpan);

    let side = candidates[0];
    const labeledDisplay = displaySideOf(side);
    // 这只手刚出现（或丢失后、定格后重新出现）：上一帧的解已不可信，重新多起点求解
    const fresh = now - this.lastSeen[labeledDisplay] >= LOST_TIMEOUT;
    const fitter = this.fitters[labeledDisplay];
    if (fresh) fitter.reset();
    const input = toRightHandSpace(observation, side);
    fitter.solve(input, now, this.trackingConstraint?.(fitter, input, fresh, hand));
    // 置信度低只在刚出现时复查（之后沿用已确认的结果，避免每帧多做一次完整求解）；拟合误差大则随时复查
    const suspicious = (fresh && hand.score < CONFIDENT_SCORE) || fitter.error > SUSPECT_ERROR;
    if (candidates.length > 1 && suspicious) {
      const other = candidates[1];
      this.probe.reset();
      const alternative = toRightHandSpace(observation, other);
      this.probe.solve(alternative, now, this.trackingConstraint?.(this.probe, alternative, true, hand));
      if (this.probe.error < MIRROR_MARGIN * fitter.error) {
        // 改判：试拟合的结果直接成为那一侧的追踪状态
        const display = displaySideOf(other);
        [this.fitters[display], this.probe] = [this.probe, this.fitters[display]];
        side = other;
      }
    }
    return side;
  }

  /** 记下这一帧的拟合结果，只保留定格平均所需的时间窗口 */
  private remember(side: HandSide, sample: Sample): void {
    const samples = this.samples[side];
    samples.push(sample);
    while (samples[0].time < sample.time - FREEZE_WINDOW) samples.shift();
  }

  /**
   * 两只手被判成同一侧、后一只（画面位置 center）只能当作另一侧 side 时，判断它是不是 MediaPipe 对已占用那一侧的手
   * （画面位置 owner）的重复检测（两手相叠后分开时偶尔出现）。单看这一帧分不开：被判错侧的另一只手与重复检测，
   * 拟合误差、与那只手的远近都可能差不多（手指交错、手叠在掌上时两只真手也挨得很近）。分得开的是时间上的连续性：
   * 另一只手接着 side 那只手上一次的位置，重复检测则突然跑到已占用那只手旁边。
   * 是重复检测就丢弃，side 那只手保持上一次的结果，而不是被一只拟合不上的变形手取代。
   * side 那只手最近没被检测到时无从比较，当作另一只手。
   */
  private isDuplicate(center: Vector2, owner: Vector2, side: HandSide, now: number): boolean {
    const display = displaySideOf(side);
    if (now - this.lastSeen[display] >= LOST_TIMEOUT) return false;
    return center.distanceTo(owner) < center.distanceTo(this.lastImageCenter[display]);
  }

  /** 离开摄像头模式时清除追踪记忆，下次重新开始 */
  resetTracking(): void {
    this.lastSeen.right = this.lastSeen.left = -Infinity;
    this.samples.right.length = this.samples.left.length = 0;
    this.interaction.reset();
    this.webcam = null;
  }

  /**
   * 摄像头相对显示的手所在的方向（单位向量）；未在追踪时为 null。
   * 手在画面中偏离中心时，摄像头是斜着看它们的（如手在画面下方，就是从上往下看），从这个方向看才与摄像头画面一致。
   */
  webcamDirection(): Vector3 | null {
    return this.webcam?.clone() ?? null;
  }

  update(dt: number): void {
    const t = 1 - Math.exp(-this.rate * dt);
    for (const side of SIDES) {
      const hand = this.hands[side];
      const target = this.targets[side];
      hand.applyPose(slerpPose(hand.pose, target.pose, t));
      hand.placement.position.lerp(target.position, t);
      hand.placement.quaternion.slerp(target.quaternion, t);
    }
  }

  /** 视角参考系：取主手（右手优先）的解剖方向 */
  referenceFrame(): HandFrame {
    return this.visibleHands[0].frame();
  }

  /**
   * 取景半径（米）。手部总是以原点为中心摆放（单手居中、双手对称或以两手中点居中），
   * 按目标位置而非过渡中的当前位置计算，切换布局时镜头可以直接对准终态。
   */
  framingRadius(): number {
    const spread = Math.max(...this.visibleHands.map((h) => this.targets[h.side].position.length()));
    return HAND_RADIUS + spread;
  }
}

const opposite = (side: HandSide): HandSide => (side === 'left' ? 'right' : 'left');

function flipX(v: Vector3): Vector3 {
  return v.set(-v.x, v.y, v.z);
}

/** 镜像显示（像照镜子）：真实的手显示为另一只 */
const displaySideOf = opposite;

/** 拟合统一在右手空间进行：真实左手的观测沿 X 镜像 */
const toRightHandSpace = (o: HandObservation, side: HandSide): HandObservation => (side === 'left' ? mirrorObservation(o) : o);
