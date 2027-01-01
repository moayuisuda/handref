import { Vector3, type PerspectiveCamera } from 'three';
import { ClothDrag } from '../ui/ClothDrag';
import { ClothClient } from '../garment/ClothClient';
import { garmentPoints } from './garmentFraming';
import { DressedForm, type GarmentMaterials } from '../garment/DressedForm';
import { applyRecord, clothNames, readCloth, writeCloth, type ArchiveAction, type ArchiveStatus, type ClothRecord } from '../garment/clothArchive';
import { foldKey, readFold, writeFold } from '../garment/foldCache';
import { readPose, sameCut, sameDress, type ClothFailure, type ClothShape, type DressedFrame, type DressedGarment, type DressOptions, type Restore } from '../garment/clothProtocol';
import { SLEEVE_LENGTH, garmentSpec, sizedGarment, type GarmentKind, type GarmentSpec } from '../garment/garments';
import { bakedPoses, standingAngles, standingPose } from '../garment/poses';
import { CALM, type WindState } from '../garment/Wind';
import { shownCategory, type AppState, type Store } from '../state';
import type { Seat } from '../torso/stool';
import type { SkinnedForm } from '../torso/dressForm';
import { figureFor, type Figure, type FormName } from '../torso/figures';
import { approachPose, createTorsoPose, torsoPoseFromAngles, type TorsoAngles } from '../torso/joints';
import { TORSO_JOINT_COUNT, createFrames, localPose, torsoForwardKinematics, type TorsoFrames } from '../torso/skeleton';

/**
 * 平滑速率（1/秒，见 approachPose）：切换姿势时柔和过渡，衣服有时间跟上；微调时跟手
 */
const PRESET_RATE = 7;
const EDITING_RATE = 60;
/** 版型停止变化多久后重新穿上（秒）：拖动滑杆时不必每一格都重穿 */
const REDRESS_DELAY = 0.3;
/** 有风时布不会静止：人台摆好后再吹这么多帧（两三秒），取当时的样子存进本地缓存 */
const BLOWN_FRAMES = 150;
/** 布形对应的人台离目标姿势不超过这么远算摆好了（米） */
const ARRIVED = 0.002;

/** 用户在等什么。dressing：衣服，画面里还没有主体；posing：选的姿势，画面停在原来的样子 */
export type Waiting = 'dressing' | 'posing';

/** 决定褶子形状的全部选择：哪件衣服、版型（及由它们得到的规格）、面料参数 */
interface Outfit extends DressOptions {
  spec: GarmentSpec;
}

/** 毫秒。这么短的时间里又丢一次，多半是这台设备算不动，不再自动重来，由用户决定要不要重试 */
const LOSS_INTERVAL = 60_000;

/**
 * 褶皱：穿着衣服的人台（上半身、下半身或全身），正对前方。姿态只由状态中的关节角度生成（预设、微调写的是同一份），每帧平滑逼近；
 * 布料在 Worker 中模拟（见 ClothClient），上装先随骨骼走，下装与腿同步显示。
 * 换衣或选预设从站立起步，手动微调、调软硬和折痕沿用当前的布形；同一套搭配以前算过的（foldCache.ts）直接显示。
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
  /** 上次丢失显卡的时刻 */
  private lostAt = -Infinity;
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
  /** 穿好后要直接还原的布形是给哪套搭配（key）的。record：来自存档；没有的是本地算过的，或预先算好的 */
  private restoring: { key: string; record?: ClothRecord; manual?: boolean } | null = null;

  /** 现在这套搭配在本地缓存里的键 */
  private key = '';
  /** 布形由这套搭配自然垂成。拉扯过的、存档里的不是，不能存进缓存，也不能拿缓存把它换掉 */
  private natural = false;
  /** 这套搭配停稳后要存进缓存。moved：换成它之后布已经动过；blown：摆好之后吹了多少帧。null：不用存 */
  private unsaved: { moved: boolean; blown: number } | null = null;
  /** 正在查缓存。replay：选了姿势，没算过就从头摆；hold：等结果期间画面停住，不接着动 */
  private recalling: { replay: boolean; hold: boolean } | null = null;

  /** 读取存档后人台停在存下的位置，存的时候可能还没摆到位。换姿势、微调时才接着动 */
  private stopped = false;

  /**
   * figure：一开始的人台；forms：取已加载的蒙皮人台网格；onFailure：报告布料错误，成功时清除。onLost：显卡丢失的详情，供上报。
   * onRecalled：选的姿势查完缓存（见 recalls），画面开始变。cut：人台已经处在选的姿势，否则从站姿摆过去
   */
  constructor(figure: Figure, forms: (name: FormName) => SkinnedForm, canvas: HTMLCanvasElement, camera: PerspectiveCamera, private readonly store: Store<AppState>, onFailure: (failure: ClothFailure | null) => void, onLost: (detail: string) => void, private readonly onRecalled: (cut: boolean) => void) {
    this.model = new DressedForm(figure, forms);
    this.frames = createFrames(figure);
    this.goal = createFrames(figure);
    this.drag = new ClothDrag(canvas, camera, this.model);
    const fail = (failure: ClothFailure) => {
      this.drapeMesh = null;
      this.dressing = false;
      this.model.undress();
      onFailure(failure);
    };
    this.cloth = new ClothClient({
      grab: (dt) => {
        const grab = this.drag.sample(dt);
        if (grab) {
          this.autosave = 'release';
          this.handled();
        }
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
        this.model.wear(garment, this.worn!.spec.clothColor);
        this.dressing = false;
        const record = loading?.record;
        if (restored && loading?.key === this.key) {
          this.showRestored(restored);
          if (!record) return;
          // 存档停在保存的那一刻，风不能再把它吹走
          this.stopped = true;
          this.handled();
          if (this.wind.speed > 0) {
            this.store.update(({ garment }) => {
              garment.pulling = false;
              garment.held = true;
            });
          }
          if (loading.manual) void this.write(record, { loaded: true });
          return;
        }
        if (record && !restored) this.notify('incompatible');
        if (restored) this.cloth.restart('standing');
        if (this.goal.board) {
          // 等凳前的第一帧，不闪回凳子中心的站姿。
          this.model.undress();
          this.startOver();
          return;
        }
        this.model.show(frame);
        this.model.update(this.frames, 0, this.goal.stool);
      },
      stepped: (frame, immediate) => this.showStep(frame, immediate),
      unavailable: fail,
      lost: (detail) => {
        const now = performance.now();
        const repeated = now - this.lostAt < LOSS_INTERVAL;
        this.lostAt = now;
        const { subject, garment } = this.store.get();
        onLost(`${detail}; pose: ${subject === 'hands' ? 'none' : garment[subject].presetId ?? 'tuned'}`);
        if (repeated) fail({ reason: 'simulation', detail: `Device lost again: ${detail}` });
        else this.retry();
      },
    });
  }

  /** 重新穿上同一件时旧的还在画面上，不算等待 */
  get waiting(): Waiting | null {
    if (this.dressing && !this.model.dressed) return 'dressing';
    return this.recalls ? 'posing' : null;
  }

  /** 正在换成以前算过的样子，或还在查有没有算过，画面停住 */
  get recalls(): boolean {
    return !!this.recalling?.hold;
  }

  setMaterials(materials: GarmentMaterials): void {
    this.model.setMaterials(materials);
  }

  /** 画面上是人台时，状态变化后调用：换人台或衣服立即穿上，版型变了稍后重新穿上（见 update），面料参数当场生效；更新目标姿态与风 */
  sync(s: AppState): void {
    const { fit, sleeve, tuning, detail, fineTuning, held } = s.garment;
    const category = shownCategory(s)!;
    const { kind, angles, presetId, seat } = s.garment[category];
    const upperFigure = category === 'upper' ? s.garment.upperFigure : 'female';
    this.fixedSeat = presetId ? null : seat;
    this.rate = fineTuning ? EDITING_RATE : PRESET_RATE;
    this.wind = { ...s.garment.wind[kind] };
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
      detail,
    };
    const key = foldKey(outfit, angles, seat, this.wind);
    const altered = key !== this.key;
    this.key = key;
    if (altered) this.track();
    if (this.requested) {
      const requested = this.requested;
      this.requested = null;
      this.dress(outfit, requested);
    } else if (kind !== this.worn?.kind || figureFor(category, upperFigure) !== this.frames.figure) this.dress(outfit);
    else if (sameDress(outfit, this.worn)) this.pending = null;
    else if (!this.dressing && this.model.dressed && sameCut(outfit, this.worn)) {
      this.pending = null;
      this.worn = outfit;
      this.cloth.tune(outfit.tuning);
      if (this.natural) void this.recall(false);
    }
    else if (!this.pending || !sameDress(outfit, this.pending.outfit)) this.pending = { outfit, delay: REDRESS_DELAY };
    // 选预设会生成新角度数组，即使重选同一个动作也能重新起步。调风、切画风不会触发。
    const replay = presetId && angles !== this.angles && !this.dressing;
    if (angles !== this.angles) this.stopped = false;
    this.angles = angles;
    torsoPoseFromAngles(angles, this.target);
    torsoForwardKinematics(this.target, this.goal, seat ?? true);
    if (replay) this.replay(altered);
  }

  /** 以已显示的求解帧为准，定格后不取 Worker 中还在计算的下一帧。 */
  private showStep(frame: DressedFrame | null, immediate: boolean): void {
    if (this.recalls) return;
    if (frame) {
      if (this.drapeMesh) {
        this.model.wear(this.drapeMesh, this.worn!.spec.clothColor);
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
    this.saveFold(frame);
  }

  /** 直接显示一份停稳的布形，人台处在它的姿势 */
  private showRestored(frame: DressedFrame): void {
    this.standAt(readPose(frame.pose, this.frames));
    this.latest = frame;
    this.model.show(frame, true);
    this.model.update(this.frames, 0, this.goal.stool);
  }

  /** 换了搭配，或同一套重新起步：停稳后存一次 */
  private track(): void {
    this.unsaved = this.natural ? { moved: false, blown: 0 } : null;
  }

  /** 从现在起布形是用户摆弄出来的 */
  private handled(): void {
    this.natural = false;
    this.unsaved = this.recalling = null;
  }

  /** 这套搭配第一次停稳时存进本地缓存。frame 为 null 表示布已静止 */
  private saveFold(frame: DressedFrame | null): void {
    const { unsaved, latest, goal } = this;
    // 等着换版时，画面上还是上一件
    if (!unsaved || !latest || this.pending || this.dressing) return;
    const arrived = goal.p.every((point, i) => Math.hypot(point.x - latest.pose.p[3 * i], point.y - latest.pose.p[3 * i + 1], point.z - latest.pose.p[3 * i + 2]) < ARRIVED);
    if (frame) {
      unsaved.moved = true;
      unsaved.blown = arrived && this.wind.speed > 0 ? unsaved.blown + 1 : 0;
    }
    // 换搭配之前发出的一帧可能正好静止，要等布动过再停下才算
    if (!arrived || (frame ? unsaved.blown < BLOWN_FRAMES : !unsaved.moved)) return;
    this.unsaved = null;
    const { pattern, particles, pose } = latest;
    // 存不下（无痕模式、空间已满）时下次照样现算
    void writeFold(this.key, { pattern, particles, pose }).catch(() => {});
  }

  /** 查这套搭配以前有没有算过，有就直接换成停稳后的样子。replay：选了姿势，没有结果之前先不动，没算过时从头摆 */
  private async recall(replay: boolean): Promise<void> {
    // 选了姿势、还没查完又调了面料：按新的面料重查，姿势照样要摆
    replay ||= !!this.recalling?.replay;
    const { key } = this;
    const request = this.recalling = { replay, hold: replay };
    const cached = await readFold(key).catch(() => undefined);
    if (this.recalling !== request) return;
    const restore = cached ?? (replay ? this.baked() : undefined);
    if (restore && key === this.key) {
      request.hold = true;
      const frame = await this.cloth.restore(restore);
      if (this.recalling !== request) return;
      this.recalling = null;
      if (frame) {
        // 预先算好的，调过面料或风时会接着动，停稳后照样存
        if (cached) this.unsaved = null;
        this.showRestored(frame);
        if (replay) this.onRecalled(true);
        return;
      }
    }
    this.recalling = null;
    if (!replay) return;
    this.startOver();
    const { worn } = this;
    this.onRecalled(!!worn && this.store.get().garment[worn.spec.category].presetId === standingPose(worn.kind));
  }

  private record(): ClothRecord | null {
    const { worn, latest } = this;
    const s = this.store.get();
    if (!worn || !latest || this.dressing || this.pending || s.subject !== worn.spec.category) return null;
    const { spec, ...options } = worn;
    const { angles, presetId, seat } = s.garment[spec.category];
    const { pattern, particles, pose } = latest;
    return { options, angles: angles.slice(), presetId, seat: seat?.id, wind: this.wind, shape: { pattern, particles, pose } };
  }

  private matches(record: ClothRecord): boolean {
    const { options, presetId, angles, seat, wind } = record;
    const s = this.store.get();
    if (!this.worn || this.pending || s.subject !== this.worn.spec.category) return false;
    const current = s.garment[s.subject];
    return sameDress(this.worn, options) && presetId === current.presetId && seat === current.seat?.id &&
      angles.length === current.angles.length && angles.every((angle, i) => angle === current.angles[i]) &&
      wind.speed === this.wind.speed && wind.azimuth === this.wind.azimuth;
  }

  /** 正穿着的衣服，现在的姿势预先算好了就用它 */
  private baked(): Restore | undefined {
    const { worn, wind } = this;
    const s = this.store.get();
    if (!worn || this.pending || s.subject !== worn.spec.category) return;
    const { presetId } = s.garment[s.subject];
    const preset = bakedPoses(worn.kind).find((id) => id === presetId);
    return preset && { preset, wind };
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
    const current = () => worn === this.worn && this.store.get().subject === worn.spec.category;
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

  private async restoreFor(outfit: Outfit, manual?: ClothRecord): Promise<Restore | undefined> {
    const record = manual ?? await readCloth(outfit.kind).catch(() => undefined);
    if (this.worn !== outfit) return;
    const { key } = this;
    if (record && this.matches(record)) {
      this.restoring = { key, record, manual: !!manual };
      return record.shape;
    }
    const cached = await readFold(key).catch(() => undefined);
    if (this.worn !== outfit) return;
    const restore = cached ?? this.baked();
    if (restore) this.restoring = { key };
    return restore;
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
      this.drag.release();
      this.unfold();
      this.cloth.restart('lift');
      return;
    }
    if (this.pending) this.dress(outfit);
    if (outfit.spec.category === 'lower' && outfit.spec.style !== 'trousers') this.restartAtTarget('drape');
  }

  update(dt: number): void {
    if (this.pending && (this.pending.delay -= dt) <= 0) this.dress(this.pending.outfit);
    if (this.cloth.held || this.recalls) return;
    if (!this.stopped) {
      if (!this.dressing) approachPose(this.led, this.current, this.target, 1 - Math.exp(-this.rate * dt));
      const support = this.fixedSeat ?? (this.goal.board ? 'board' : this.goal.stool > 0);
      torsoForwardKinematics(this.current, this.frames, support);
    }
    // 重新穿上时旧的衣服留在原来的姿势，等新的做好
    if (!this.dressing && this.model.dressed) this.model.update(this.frames, dt, this.goal.stool);
    this.cloth.step(this.frames, this.wind, dt);
  }

  framingPoints(): Vector3[] {
    const { spec, pleatedLength, sleeve } = this.pending?.outfit ?? this.worn!;
    const pose = this.model.shownPose ?? this.goal;
    pose.p.forEach((point, i) => this.framed[i].copy(point));
    return garmentPoints(pose, sizedGarment(spec, pleatedLength, sleeve));
  }

  /** 蒙皮的人台跟着布料走，经常比姿势目标慢几帧，按画面上的关节跟进，忽略亚毫米的移动。 */
  get framingMoved(): boolean {
    const pose = this.model.shownPose;
    return !!pose && !this.recalls && pose.p.some((point, i) => point.distanceToSquared(this.framed[i]) > 0.0005 ** 2);
  }

  /** 选了预设：以前算过的直接显示。altered 为 false 是重选同一个动作，用户要的就是重新摆一遍 */
  private replay(altered: boolean): void {
    this.unfold();
    if (altered) void this.recall(true);
    else this.startOver();
  }

  /** 布重新自然垂下，不再是用户摆弄过的样子 */
  private unfold(): void {
    this.latest = this.autosave = this.recalling = null;
    this.natural = true;
    this.track();
  }

  /** 按现在的姿势从头摆 */
  private startOver(): void {
    if (this.goal.board) return this.restartAtTarget('frontSeat');
    this.startStanding();
    const frame = this.cloth.restart('standing');
    if (frame) this.model.show(frame, true);
  }

  /** 人台直接处在这一位姿，之后从这里接着动 */
  private standAt(frames: TorsoFrames): void {
    for (const pose of [this.led, this.current]) localPose(frames, pose);
  }

  /** 一开始就把完整目标交给求解器，凳前起步的位移和落座速度由它统一控制。 */
  private restartAtTarget(mode: 'frontSeat' | 'drape'): void {
    this.stopped = false;
    this.latest = this.autosave = null;
    this.drag.release();
    this.standAt(this.goal);
    this.cloth.restart(mode);
  }

  private startStanding(): void {
    this.stopped = false;
    this.drag.release();
    const angles = standingAngles(this.worn!.kind);
    for (const pose of [this.led, this.current]) torsoPoseFromAngles(angles, pose);
    torsoForwardKinematics(this.current, this.frames);
  }

  /**
   * 穿上一件衣服：人台回到站立姿态，等 Worker 生成好网格（dressed）。
   * 换成另一件时先脱下；同一件重新穿上时，旧的留到新的做好再换，画面不闪
   */
  private dress(outfit: Outfit, manual?: ClothRecord): void {
    this.drapeMesh = null;
    this.restoring = null;
    this.unfold();
    const figure = figureFor(outfit.spec.category, outfit.upperFigure);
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
