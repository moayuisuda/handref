import {
  Color,
  NeutralToneMapping,
  PCFShadowMap,
  Scene,
  SRGBColorSpace,
  Vector3,
  WebGLRenderer,
} from 'three';
import { bodyPoint, scenePoint } from '../garment/DressedForm';
import type { ArchiveAction } from '../garment/clothArchive';
import { chooseClothArchive } from '../ui/ClothArchiveDialog';
import { FINISHES } from '../garment/garments';
import { HandBodies } from '../hand/body';
import type { SubjectModels } from './SubjectModels';
import { LocalizedError, errorText, type LocalizedText } from '../i18n';
import { CameraRig, type Framing } from '../render/CameraRig';
import { Lighting } from '../render/Lighting';
import { Shading } from '../render/Shading';
import { applyTracking, figureWorn, freezeTracking, shownCategory, shownSides, type AppState, type Store } from '../state';
import { HandTracker, type TrackingFrame } from '../tracking/HandTracker';
import type { TrackingRecorder } from '../tracking/TrackingRecorder';
import { download } from '../ui/controls';
import { PoseHandles } from '../ui/PoseHandles';
import { WebcamPreview } from '../ui/WebcamPreview';
import { GarmentController, type Waiting } from './GarmentController';
import { HandsController } from './HandsController';
import { HAND_VIEWS, TORSO_VIEWS } from './views';

const PAPER = '#f4f1ea';
/** 主体总是以原点为中心摆放，镜头与光照都围绕原点 */
const ORIGIN = new Vector3();
/** 未在追踪时「回正」的方向：世界正前方 */
const FRONT = new Vector3(0, 0, 1);
/** 打开页面、切换主体时的初始视角 */
const INITIAL_VIEW = { hands: 'back-34', upper: 'torso-34', lower: 'torso-34', full: 'torso-34' } as const;

/**
 * 应用主体：持有渲染器与各子系统，把状态变化分发给它们，并驱动每帧更新。
 * 主体是手（单手、双手）或穿着衣服的人台（上装、下装、套装），同一时刻只显示一种；摄像头只用来追踪手。
 */
/** 摄像头出错的原因：text 显示给用户，error 用于上报 */
export interface CameraFailure {
  error: Error;
  text: LocalizedText;
}

function createRenderer(): WebGLRenderer {
  try {
    return new WebGLRenderer({ antialias: true });
  } catch {
    // three 只在浏览器不给 WebGL 时抛错，原文对用户没有用
    throw new LocalizedError((m) => m.errors.noWebgl);
  }
}

export class App {
  readonly preview: WebcamPreview;
  /** 关节微调中画面上可拖动的关节点 */
  readonly poseHandles: PoseHandles;
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  readonly rig: CameraRig;
  private readonly lighting: Lighting;
  private readonly shading: Shading;
  private handController?: HandsController;
  private bodies?: HandBodies;
  /** 穿着衣服的人台：生成网格要一点时间，第一次切换过去时才创建 */
  private garmentController: GarmentController | null = null;
  private readonly tracker: HandTracker;
  /** 刚开启摄像头、还没检测到手：检测到时把视角对准摄像头所在方向 */
  private aimAtWebcam = false;
  private toolbarFraction = 0;
  private waiting: Waiting | null | undefined;
  private lastTime = performance.now();

  constructor(
    private readonly container: HTMLElement,
    private readonly store: Store<AppState>,
    private readonly models: SubjectModels,
    /** 摄像头开启或追踪出错时显示原因，重新开启或停止时清除（null） */
    private readonly onCameraError: (failure: CameraFailure | null) => void,
    /** 记录最近的手部识别结果，供导出重放（网址带 ?record 时才有） */
    private readonly recorder: TrackingRecorder | null,
    /** 开始、结束等待时调用，据此显示加载提示 */
    private readonly onWaiting: (waiting: Waiting | null) => void,
    /** 布料计算时丢失显卡，只用于上报，衣服会自动重新穿上 */
    private readonly onGpuLost: (detail: string) => void,
  ) {
    this.renderer = createRenderer();
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.outputColorSpace = SRGBColorSpace;
    this.renderer.toneMapping = NeutralToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = PCFShadowMap;
    container.append(this.renderer.domElement);

    this.rig = new CameraRig(this.renderer.domElement, () => this.showsGarment ? 'orbit' : 'trackball');
    this.lighting = new Lighting(this.scene, this.renderer);
    this.shading = new Shading();
    this.tracker = new HandTracker(
      (frame) => this.onTrackingFrame(frame),
      (error) => {
        // 退出摄像头模式（apply 会收尾并清空状态），再显示出错原因
        this.store.update((s) => (s.source = 'preset'));
        this.onCameraError({ error, text: (m) => m.errors.trackingFailed(errorText(error, m)) });
      },
    );
    this.preview = new WebcamPreview(this.tracker.video);
    this.poseHandles = new PoseHandles(store, this.rig.camera, { toScene: scenePoint, toBody: bodyPoint }, this.renderer.domElement);

    store.subscribe((s, prev) => this.apply(s, prev));
    this.apply(store.get(), null);
    // 持久化的主体可能是人台，首帧的姿态与视角都要匹配当前主体。
    this.subjectController.update(1);
  }

  /** 工具栏挂载后再取景，首帧就使用实际画布宽高和可用范围。 */
  start(toolbar: HTMLElement, framing: Framing | null): void {
    this.resize(toolbar);
    if (!framing) this.view(this.initialView, true);
    else if (this.showsGarment && !framing.manual) this.reframe(framing, true);
    else this.rig.restore(framing);

    new ResizeObserver(() => {
      if (!this.resize(toolbar) || !this.showsGarment) return;
      const view = this.rig.framing;
      if (!view.manual) this.reframe(view, true);
    }).observe(this.container);
    this.renderer.setAnimationLoop(() => this.frame());
  }

  private get showsGarment(): boolean {
    return shownCategory(this.store.get()) !== null;
  }

  private get initialView(): string {
    return INITIAL_VIEW[this.store.get().subject];
  }

  private get subjectController(): GarmentController | HandsController {
    return this.showsGarment ? this.garment : this.hands;
  }

  private get hands(): HandsController {
    if (!this.handController) {
      this.handController = new HandsController(this.models.hand, this.shading.material);
      this.scene.add(this.handController.group);
    }
    return this.handController;
  }

  private get garment(): GarmentController {
    if (!this.garmentController) {
      const s = this.store.get();
      const figure = figureWorn(s, shownCategory(s)!);
      this.garmentController = new GarmentController(figure, (name) => this.models.form(name), this.renderer.domElement, this.rig.camera, this.store, (failure) => {
        if (failure || this.store.get().garment.failure) this.store.update((s) => (s.garment.failure = failure));
      }, this.onGpuLost, (cut) => {
        if (this.showsGarment) this.reframeForm(cut);
      });
      this.scene.add(this.garmentController.model.root);
    }
    return this.garmentController;
  }

  /** 切换到预设视角（当前主体的视角预设，见 views.ts） */
  view(id: string, immediate = false): void {
    const { direction, up } = this.showsGarment
      ? TORSO_VIEWS.find((v) => v.id === id)!
      : HAND_VIEWS.find((v) => v.id === id)!.orient(this.hands.referenceFrame(), this.hands.webcamDirection() ?? FRONT);
    this.look(direction, up);
    if (immediate) this.rig.update(Infinity);
  }

  async toggleCamera(): Promise<void> {
    if (this.store.get().source === 'camera') {
      this.store.update((s) => (s.source = 'preset'));
      return;
    }
    this.onCameraError(null);
    this.store.update((s) => (s.tracking.starting = 0));
    try {
      if (import.meta.env.DEV && new URLSearchParams(location.search).has('contour')) {
        const { localOrder } = await import('../../bench/occlusion/local');
        this.hands.trackingConstraint = localOrder(this.models.hand, this.tracker.video);
      } else {
        const { createOrderTracker } = await import('../tracking/occlusion/tracker');
        this.hands.trackingConstraint = createOrderTracker(this.models.hand);
      }
      await this.tracker.start((fraction) => {
        // 按百分之一取整再写入状态：下载时每读一块数据就报告一次，不必每次都触发整个界面更新。
        // 摄像头开启失败后下载仍在继续（留给下次开启），此时不在开启中，不再显示进度
        const progress = Math.floor(fraction * 100) / 100;
        const { starting } = this.store.get().tracking;
        if (starting !== null && progress !== starting) this.store.update((s) => (s.tracking.starting = progress));
      });
      // 开启期间（下载、等待授权）切到了人台：不再需要摄像头
      if (this.showsGarment) {
        this.tracker.stop();
        this.store.update((s) => (s.tracking.starting = null));
        return;
      }
      this.store.update((s) => {
        s.source = 'camera';
        s.tracking.starting = null;
        s.tracking.frozen = false;
      });
      this.preview.visible = true;
      // 默认从摄像头的方向看，重建的手与小窗中的画面一致；之后可自由旋转。
      // 摄像头相对手的方向要等检测到手才知道：先正对前方，检测到手时再对准一次
      this.view('front');
      this.aimAtWebcam = true;
    } catch (cause) {
      const error = cause as Error;
      this.tracker.stop();
      this.store.update((s) => (s.tracking.starting = null));
      this.onCameraError({ error, text: (m) => m.errors.cameraFailed(errorText(error, m)) });
    }
  }

  /**
   * 定格当前追踪到的手（在 store.update 的草稿上调用）：关节角度、整手朝向与位置都取最近一小段时间的平均，
   * 滤掉单帧的识别噪声。之后追踪结果不再写入，可以微调。
   */
  freeze(s: AppState): void {
    freezeTracking(s, this.hands.settle(shownSides(s)));
  }

  /** 重新穿上当前的衣服（衣服在大幅动作后缠住、翻折时） */
  redress(): void {
    if (this.store.get().garment.failure) {
      this.store.update(({ garment }) => {
        garment.failure = null;
        garment.held = false;
      });
      this.garment.retry();
    } else this.garment.redress();
  }

  archiveCloth(action: ArchiveAction): void {
    if (!this.showsGarment) return;
    void this.garment.archive(action, (kind, names) => chooseClothArchive(this.store.get().locale, action, kind, names));
  }

  /** 渲染当前画面并下载为 PNG */
  capture(): void {
    this.render();
    this.renderer.domElement.toBlob((blob) => blob && download(blob, `hand-reference-${Date.now()}.png`), 'image/png');
  }

  /** 下载最近几秒的识别结果（只有关键点坐标），供 bench/replay.html 重放；只在有 recorder 时提供 */
  exportTracking(): void {
    const recording = JSON.stringify(this.recorder!.export());
    download(new Blob([recording], { type: 'application/json' }), `hand-tracking-${Date.now()}.json`);
  }

  private apply(s: Readonly<AppState>, prev: Readonly<AppState> | null): void {
    const category = shownCategory(s);
    // 衣服用各自面料的材质；块面手按体块着色（顶点色）
    if (this.handController) this.handController.group.visible = !category;
    if (this.garmentController) {
      this.garmentController.model.visible = !!category;
      this.garmentController.drag.enabled = !!category && !s.garment.failure && s.garment.pulling;
    }
    if (category) {
      this.shading.apply(s.shading, { fabric: FINISHES[s.garment[category].kind], seams: this.garment.model.seams });
      this.garment.setMaterials(this.shading.garmentMaterials);
      this.garment.sync(s);
    } else {
      this.bodies ??= new HandBodies(this.models.hand);
      const body = this.bodies.get(s.style);
      this.shading.apply(s.shading, body.geometry.hasAttribute('color') ? 'blocks' : 'skin');
      this.hands.material = this.shading.material;
      if (!prev || prev.subject !== s.subject || prev.style !== s.style) this.hands.body = body;
      this.hands.sync(s);
    }
    this.lighting.apply(s.light);

    this.rig.setFov(s.view.fov);
    this.scene.background = new Color(this.shading.usesPaper ? PAPER : s.view.background);

    if (s.source !== 'camera' && this.tracker.running) this.stopTracking();

    if (!prev) return;
    // 切换主体：主体的大小、朝向都变了，换到该主体的初始视角。
    // 手的数量、摆放变化，或换了人台的预设姿势（举手、前伸等范围差别很大）时，保持视线方向重新取景
    if (prev.subject !== s.subject) this.view(this.initialView);
    else if (prev.handsMode !== s.handsMode || prev.source !== s.source) this.reframe();
    else if (category) {
      const before = prev.garment[category], next = s.garment[category];
      const poseChanged = next.presetId !== null && next.presetId !== before.presetId;
      const sizeChanged = next.kind !== before.kind ||
        (category === 'upper' && (s.garment.upperFigure !== prev.garment.upperFigure || s.garment.fit !== prev.garment.fit || s.garment.sleeve !== prev.garment.sleeve)) ||
        (next.kind === 'pleated' && s.garment.pleatedLength !== prev.garment.pleatedLength);
      // 正在查缓存时画面还停在原来的姿势，等查完再动镜头（见 garment），提前动的话人台切过去时会抖一下
      if ((poseChanged && !this.garment.recalls) || (sizeChanged && !this.rig.manual)) this.reframeForm();
    }
  }

  private look(direction: Vector3, up: Vector3): void {
    if (this.showsGarment) this.rig.look(direction, up, this.garment.framingPoints(), this.toolbarFraction);
    else this.rig.look(direction, up, this.hands.framingRadius());
  }

  /**
   * 人台换了姿势或大小。cut：画面直接切到位，镜头跟着一步到位。
   * 蒙皮的人台重播第一帧立即回到站立，此后镜头由画面中实际的骨架驱动，也不叠加第二段镜头动画
   */
  private reframeForm(cut = false): void {
    const s = this.store.get();
    this.reframe(this.rig.framing, cut || figureWorn(s, shownCategory(s)!).mesh !== null);
  }

  /** 过渡途中再次切换时也沿用目标视角。 */
  private reframe({ position, target, up }: Framing = this.rig.framing, immediate = false): void {
    this.look(new Vector3().fromArray(position).sub(new Vector3().fromArray(target)), new Vector3().fromArray(up));
    if (immediate) this.rig.update(Infinity);
  }

  private stopTracking(): void {
    this.tracker.stop();
    this.hands.resetTracking();
    this.recorder?.clear();
    this.preview.visible = false;
    this.onCameraError(null);
  }

  private onTrackingFrame(frame: TrackingFrame): void {
    const s = this.store.get();
    this.recorder?.push(frame, performance.now());
    // 追踪结果写入关节角度状态，手的姿态与预设、微调一样只由状态生成
    const tracked = s.tracking.frozen ? null : this.hands.track(frame, performance.now());
    if (tracked) this.store.update((d) => applyTracking(d, tracked));
    if (tracked && this.aimAtWebcam) {
      this.aimAtWebcam = false;
      this.view('front');
    }
    this.preview.draw(frame, this.tracker.connections);
  }

  private resize(toolbar: HTMLElement): boolean {
    const { clientWidth: w, clientHeight: h } = this.container;
    if (!w || !h) return false;
    const bottom = Math.min(1 / 3, (this.container.getBoundingClientRect().bottom - toolbar.getBoundingClientRect().top) / h);
    const canvas = this.renderer.domElement;
    if (canvas.clientWidth === w && canvas.clientHeight === h && this.toolbarFraction === bottom) return false;
    this.toolbarFraction = bottom;
    this.renderer.setSize(w, h);
    this.rig.resize(w, h);
    return true;
  }

  private frame(): void {
    const now = performance.now();
    const dt = Math.min((now - this.lastTime) / 1000, 0.1);
    this.lastTime = now;

    this.subjectController.update(dt);
    const waiting = this.showsGarment ? this.garment.waiting : null;
    if (waiting !== this.waiting) this.onWaiting(this.waiting = waiting);
    const s = this.store.get();
    const category = shownCategory(s);
    if (category && s.garment[category].presetId && !this.rig.manual && this.garment.framingMoved) {
      this.rig.follow(this.garment.framingPoints(), this.toolbarFraction);
    }
    this.rig.update(dt);
    this.poseHandles.update();
    this.render();
  }

  private render(): void {
    const camera = this.rig.camera;
    this.lighting.update(camera, ORIGIN);
    this.shading.render(this.renderer, this.scene, camera, this.showsGarment ? this.garment.model.clothes : null);
  }
}
