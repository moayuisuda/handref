import { Vector3, type PerspectiveCamera } from 'three';
import { ClothDrag } from '../ui/ClothDrag';
import { ClothClient } from '../garment/ClothClient';
import { garmentPoints } from './garmentFraming';
import { DressedForm, type GarmentMaterials } from '../garment/DressedForm';
import { applyRecord, clothNames, readCloth, writeCloth, type ArchiveAction, type ArchiveStatus, type ClothRecord } from '../garment/clothArchive';
import type { ClothFailure, ClothShape, DressedFrame, DressedGarment, DressOptions } from '../garment/clothProtocol';
import { SLEEVE_LENGTH, garmentSpec, sizedGarment, type GarmentKind, type GarmentSpec } from '../garment/garments';
import { standingAngles } from '../torso/presets';
import { CALM, type WindState } from '../garment/Wind';
import { shownHalf, type AppState, type Store } from '../state';
import type { Seat } from '../torso/stool';
import type { LegForm } from '../torso/dressForm';
import { figureFor, type Figure } from '../torso/figures';
import { createTorsoPose, torsoPoseFromAngles, type TorsoAngles } from '../torso/joints';
import { TORSO_JOINT_COUNT, createFrames, torsoForwardKinematics, type TorsoFrames } from '../torso/skeleton';

/**
 * 平滑速率（1/秒）：切换姿势时柔和过渡，衣服有时间跟上；微调时跟手。
 * 前后两次指数平滑（即临界阻尼的弹簧）：动作缓缓起步、缓缓停下；只平滑一次的话，一开始就是全速，像被猛地拽走
 */
const PRESET_RATE = 7;
const EDITING_RATE = 60;
/** 版型、面料参数停止变化多久后重新穿上（秒）：拖动滑杆时不必每一格都重穿 */
const REDRESS_DELAY = 0.3;

/** 决定褶子形状的全部选择：哪件衣服、版型（及由它们得到的规格）、面料参数；任何一项变了都要重新穿上 */
interface Outfit extends DressOptions {
  spec: GarmentSpec;
}

const sameOutfit = (a: Outfit, b: Outfit) =>
  a.spec === b.spec && a.pleatedLength === b.pleatedLength && a.sleeve === b.sleeve && a.unbuttoned === b.unbuttoned &&
  a.tuning.stiffness === b.tuning.stiffness && a.tuning.sharpness === b.tuning.sharpness;

/**
 * 褶皱：穿着衣服的半身人台（上半身或下半身），正对前方。姿态只由状态中的关节角度生成（预设、微调写的是同一份），每帧平滑逼近；
 * 布料在 Worker 中模拟（见 ClothClient），上装先随骨骼走，下装与腿同步显示。
 * 换衣或选预设从站立起步，手动微调沿用当前的布形。
 */
export class GarmentController {
  readonly model: DressedForm;
  readonly drag: ClothDrag;

  private readonly target = createTorsoPose();
  /** 第一次平滑的结果 */
  private readonly led = createTorsoPose();
  private readonly current = createTorsoPose();
  private frames: TorsoFrames;
  private goal: TorsoFrames;
  /** 上次取景时的关节位置。风吹或拉动布料时，不因衣褶变化移动镜头。 */
  private readonly framed = Array.from({ length: TORSO_JOINT_COUNT }, () => new Vector3());
  private readonly cloth: ClothClient;
  /** 正穿着的衣服 */
  private worn: Outfit | null = null;
  /** 状态中选定、还没穿上的衣服，与离穿上还有多久（秒） */
  private pending: { outfit: Outfit; delay: number } | null = null;
  /** 正在穿衣服，第一帧就绪前保留旧画面。 */
  private dressing = false;
  private drapeMesh: DressedGarment | null = null;
  /** 正常落座时凳面要给腿让路；开始微调后沿用落座时的高度。 */
  private fixedSeat: Seat | null = null;
  private rate = PRESET_RATE;
  private angles: TorsoAngles | null = null;
  private wind: WindState = CALM;
  private latest: ClothShape | null = null;
  private autosave: 'release' | 'settle' | null = null;
  private requested: ClothRecord | null = null;
  private restoring: { record: ClothRecord; manual: boolean } | null = null;

  /** figure：一开始的人台；legs：下半身人台的网格；onFailure：报告布料错误，成功时清除 */
  constructor(figure: Figure, legs: () => LegForm, canvas: HTMLCanvasElement, camera: PerspectiveCamera, private readonly store: Store<AppState>, onFailure: (failure: ClothFailure | null) => void) {
    this.model = new DressedForm(figure, legs);
    this.frames = createFrames(figure);
    this.goal = createFrames(figure);
    this.drag = new ClothDrag(canvas, camera, this.model);
    this.cloth = new ClothClient({
      grab: (dt) => {
        const grab = this.drag.sample(dt);
        if (grab) this.autosave = 'release';
        return grab;
      },
      dressed: (garment, frame, restored) => {
        // 同款换版时旧网格一直可见，抓取的三角形不能沿用到新网格。
        this.drag.release();
        onFailure(null);
        const loading = this.restoring;
        this.restoring = null;
        // 调完裙长马上重铺时，新网格要和重铺首帧一起换上，跳过站姿、存档和落座。
        if (this.cloth.drapeQueued) {
          this.drapeMesh = garment;
          return;
        }
        this.model.wear(garment);
        this.dressing = false;
        if (loading && restored && this.matches(loading.record)) {
          this.snapToGoal();
          this.latest = restored;
          this.model.show(restored, true);
          if (this.wind.speed > 0) {
            this.store.update(({ garment }) => {
              garment.pulling = false;
              garment.held = true;
            });
          } else this.model.update(this.goal, 0, this.goal.stool);
          if (loading.manual) void this.write(loading.record, { loaded: true });
          return;
        }
        if (loading && !restored) this.notify('incompatible');
        if (restored) this.cloth.restart('standing');
        if (this.goal.board) {
          // 等凳前的第一帧，不闪回凳子中心的站姿。
          this.model.undress();
          this.replay();
          return;
        }
        this.model.show(frame);
        this.model.update(this.frames, 0, this.goal.stool);
      },
      stepped: (frame, immediate) => this.showStep(frame, immediate),
      unavailable: (failure) => {
        this.drapeMesh = null;
        this.dressing = false;
        this.model.undress();
        onFailure(failure);
      },
      lost: () => this.retry(),
    });
  }

  /** 衣服还在准备、画面上没有可以显示的（重新穿上同一件时旧的还在，不算） */
  get preparing(): boolean {
    return this.dressing && !this.model.dressed;
  }

  setMaterials(materials: GarmentMaterials): void {
    this.model.setMaterials(materials);
  }

  /** 画面上是人台时，状态变化后调用：换人台或衣服立即穿上，版型、面料参数变了稍后重新穿上（见 update）；更新目标姿态与风 */
  sync(s: AppState): void {
    const { upperFigure, fit, sleeve, tuning, fineTuning, wind, held } = s.garment;
    const half = shownHalf(s)!;
    const { kind, angles, presetId, seat } = s.garment[half];
    this.fixedSeat = presetId ? null : seat;
    this.rate = fineTuning ? EDITING_RATE : PRESET_RATE;
    this.wind = half === 'lower' ? { ...wind } : CALM;
    if (held && !this.cloth.held) {
      this.model.finishFrame(this.goal.stool);
      if (this.autosave) this.saveDraft();
      this.autosave = null;
    }
    this.cloth.held = held;
    const outfit: Outfit = {
      kind, fit, upperFigure, spec: garmentSpec(kind, fit, upperFigure),
      sleeve: kind === 'shirt' ? sleeve : SLEEVE_LENGTH.max,
      pleatedLength: kind === 'pleated' ? s.garment.pleatedLength : null,
      tuning: { ...tuning[kind] },
      unbuttoned: kind === 'shirt' ? s.garment.unbuttoned : 0,
    };
    if (this.requested) {
      const requested = this.requested;
      this.requested = null;
      this.dress(outfit, requested);
    } else if (kind !== this.worn?.kind || figureFor(half, upperFigure) !== this.frames.figure) this.dress(outfit);
    else if (sameOutfit(outfit, this.worn)) this.pending = null;
    else if (!this.pending || !sameOutfit(outfit, this.pending.outfit)) this.pending = { outfit, delay: REDRESS_DELAY };
    // 选预设会生成新角度数组，即使重选同一个动作也能重新起步。调风、切画风不会触发。
    const replay = presetId && angles !== this.angles && !this.dressing;
    this.angles = angles;
    torsoPoseFromAngles(angles, this.target);
    torsoForwardKinematics(this.target, this.goal, seat ?? true);
    if (replay) this.replay();
  }

  /** 以已显示的求解帧为准，定格后不取 Worker 中还在计算的下一帧。 */
  private showStep(frame: DressedFrame | null, immediate: boolean): void {
    if (frame) {
      if (this.drapeMesh) {
        this.model.wear(this.drapeMesh);
        this.drapeMesh = null;
        this.dressing = false;
      }
      this.latest = frame;
      this.model.show(frame, immediate);
    }
    // 松手先存一次，避免刷新丢失。无风时等求解器休眠，再用稳定的布形替换。
    if (this.autosave === 'release' && !immediate) {
      this.saveDraft();
      this.autosave = frame && !this.wind.speed ? 'settle' : null;
    } else if (this.autosave === 'settle' && !frame) {
      this.autosave = null;
      this.saveDraft();
    }
  }

  private record(): ClothRecord | null {
    const { worn, latest } = this;
    const s = this.store.get();
    if (!worn || !latest || this.dressing || this.pending || s.subject !== worn.spec.half) return null;
    const { spec, ...options } = worn;
    const { angles, presetId, seat } = s.garment[spec.half];
    const { pattern, particles, pose } = latest;
    return { options, angles: angles.slice(), presetId, seat: seat?.id, wind: this.wind, shape: { pattern, particles, pose } };
  }

  private matches(record: ClothRecord): boolean {
    const { options, presetId, angles, seat, wind } = record;
    const s = this.store.get();
    if (!this.worn || this.pending || s.subject !== this.worn.spec.half) return false;
    const current = s.garment[s.subject];
    const spec = garmentSpec(options.kind, options.fit, options.upperFigure);
    return sameOutfit(this.worn, { ...options, spec }) && presetId === current.presetId && seat === current.seat?.id &&
      angles.length === current.angles.length && angles.every((angle, i) => angle === current.angles[i]) &&
      wind.speed === this.wind.speed && wind.azimuth === this.wind.azimuth;
  }

  private notify(status: ArchiveStatus): void {
    this.store.update(({ garment }) => { garment.archive = status; });
  }

  private saveDraft(): void {
    const record = this.record();
    if (record) void this.write(record);
  }

  private async write(record: ClothRecord, action?: { name: string } | { loaded: true }): Promise<void> {
    try {
      const saving = action && 'name' in action;
      await writeCloth(record.options.kind, record, saving ? action.name : undefined);
      if (action && this.matches(record)) this.notify(saving ? 'saved' : 'loaded');
    } catch {
      this.notify('failed');
    }
  }

  async archive(action: ArchiveAction, choose: (kind: GarmentKind, names: string[]) => Promise<string | null>): Promise<void> {
    const worn = this.worn;
    if (this.store.get().garment.archive) this.store.update((s) => { s.garment.archive = null; });
    if (!worn || this.dressing || this.pending) return this.notify('busy');
    // 取打开弹窗时的完整求解帧。输入名称期间有风，布料可能已吹到别处。
    const snapshot = action === 'save' ? this.record() : null;
    if (action === 'save' && !snapshot) return this.notify('busy');
    const current = () => worn === this.worn && this.store.get().subject === worn.spec.half;
    try {
      const names = await clothNames(worn.kind);
      if (!current()) return;
      const name = await choose(worn.kind, names);
      if (!name || !current()) return;
      if (snapshot) {
        this.autosave = null;
        return this.write(snapshot, { name });
      }
      const record = await readCloth(worn.kind, name);
      if (!current()) return;
      if (!record) return this.notify('empty');
      this.requested = record;
      this.store.update((s) => applyRecord(s, record));
    } catch {
      this.notify('failed');
    }
  }

  private async restoreFor(outfit: Outfit, manual?: ClothRecord): Promise<ClothShape | undefined> {
    const record = manual ?? await readCloth(outfit.kind).catch(() => undefined);
    if (!record || this.worn !== outfit || !this.matches(record)) return;
    this.restoring = { record, manual: !!manual };
    return record.shape;
  }

  /** 设备丢失或手动重试时，按当前选项重新创建模拟。 */
  retry(): void {
    const outfit = this.pending?.outfit ?? this.worn;
    if (outfit) this.dress(outfit);
  }

  /** 已穿好的衣服原地重铺。换版期间顶点不再对应，等新网格就绪。 */
  redress(): void {
    const outfit = this.pending?.outfit ?? this.worn;
    if (!outfit) return;
    this.restoring = null;
    this.autosave = null;
    void writeCloth(outfit.kind, null).catch(() => this.notify('failed'));
    if (!this.pending && !this.dressing) {
      this.latest = null;
      this.drag.release();
      this.cloth.restart('lift');
      return;
    }
    if (this.pending) this.dress(outfit);
    if (outfit.kind === 'pleated' || outfit.kind === 'skirt') this.restartAtTarget('drape');
  }

  update(dt: number): void {
    if (this.pending && (this.pending.delay -= dt) <= 0) this.dress(this.pending.outfit);
    if (this.cloth.held) return;
    const t = 1 - Math.exp(-this.rate * dt);
    if (!this.dressing) {
      for (let i = 0; i < TORSO_JOINT_COUNT; i++) this.current[i].slerp(this.led[i].slerp(this.target[i], t), t);
    }
    const support = this.fixedSeat ?? (this.goal.board ? 'board' : this.goal.stool > 0);
    torsoForwardKinematics(this.current, this.frames, support);
    // 重新穿上时旧的衣服留在原来的姿势，等新的做好
    if (!this.dressing && this.model.dressed) this.model.update(this.frames, dt, this.goal.stool);
    this.cloth.step(this.frames, this.wind, dt);
  }

  framingPoints(): Vector3[] {
    const { spec, pleatedLength, sleeve } = this.pending?.outfit ?? this.worn!;
    const pose = this.model.shownLower ?? this.goal;
    pose.p.forEach((point, i) => this.framed[i].copy(point));
    return garmentPoints(pose, sizedGarment(spec, pleatedLength, sleeve));
  }

  /** 坐下时布料经常比姿势目标慢几帧，按画面上的关节跟进，忽略亚毫米的移动。 */
  get framingMoved(): boolean {
    const pose = this.model.shownLower;
    return !!pose && pose.p.some((point, i) => point.distanceToSquared(this.framed[i]) > 0.0005 ** 2);
  }

  private replay(): void {
    this.latest = this.autosave = null;
    if (this.goal.board) return this.restartAtTarget('frontSeat');
    this.startStanding();
    const frame = this.cloth.restart('standing');
    if (frame) this.model.show(frame, true);
  }

  /** 一开始就把完整目标交给求解器，凳前起步的位移和落座速度由它统一控制。 */
  private snapToGoal(): void {
    for (const pose of [this.led, this.current]) this.target.forEach((q, i) => pose[i].copy(q));
  }

  private restartAtTarget(mode: 'frontSeat' | 'drape'): void {
    this.latest = this.autosave = null;
    this.drag.release();
    this.snapToGoal();
    this.cloth.restart(mode);
  }

  private startStanding(): void {
    this.drag.release();
    const { figure } = this.frames;
    const angles = standingAngles(figure);
    for (const pose of [this.led, this.current]) torsoPoseFromAngles(angles, pose);
    torsoForwardKinematics(this.current, this.frames);
  }

  /**
   * 穿上一件衣服：人台回到站立姿态，等 Worker 生成好网格（dressed）。
   * 换成另一件时先脱下；同一件重新穿上时，旧的留到新的做好再换，画面不闪
   */
  private dress(outfit: Outfit, manual?: ClothRecord): void {
    this.drapeMesh = null;
    this.latest = this.autosave = this.restoring = null;
    const figure = figureFor(outfit.spec.half, outfit.upperFigure);
    if (figure !== this.frames.figure) {
      this.model.stand(figure);
      this.frames = createFrames(figure);
      this.goal = createFrames(figure);
    } else if (outfit.kind !== this.worn?.kind) this.model.undress();
    this.worn = outfit;
    this.pending = null;
    this.startStanding();
    this.dressing = true;
    const { spec, ...options } = outfit;
    void this.cloth.dress(options, this.restoreFor(outfit, manual));
  }
}
