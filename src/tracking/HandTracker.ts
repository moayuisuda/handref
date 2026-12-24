import { LocalizedError } from '../i18n';
import type { HandLandmarker, HandLandmarkerResult } from '@mediapipe/tasks-vision';
import { Vector3 } from 'three';
import { publicFile } from '../core/download';
import type { HandSide } from '../hand/skeleton';
import { downloadMediaPipe } from './mediapipeFiles';

/** 一只被检测到的手（坐标均未镜像，对应真实世界） */
export interface TrackedHand {
  side: HandSide;
  score: number;
  /**
   * 图像关键点，单位像素（X 右、Y 下）；z 为相对手腕的深度，名义上与 X 同尺度。姿态由它还原，见 geometry.ts。
   * 不用 MediaPipe 的世界关键点（worldLandmarks）：实测其坐标轴与镜头并不对齐（中位偏 20°），形状误差约 2cm，深度并不比这里的 z 准
   */
  image: Vector3[];
}

export interface TrackingFrame {
  hands: TrackedHand[];
  width: number;
  height: number;
}

/** 自检用的手部图（本站手模的渲染图，各设备、两种推理方式在正常时都能认出） */
const SELFTEST_IMAGE = 'models/selftest-hand.jpg';
/**
 * 依次尝试的推理方式：GPU 快得多，但在部分设备上算出的结果是错的而不报错
 * （实测安卓 Edge + Adreno 830：每帧照常返回，只是永远认不出手），所以加载后先自检，认不出就换 CPU
 */
const DELEGATES = ['GPU', 'CPU'] as const;

/**
 * 摄像头 + MediaPipe HandLandmarker。每当视频有新帧就检测一次，并把结果转换成 three.js 坐标后回调。
 * 只负责「看到了什么」，镜像、左右手分配、重定向都交给上层。
 */
export class HandTracker {
  readonly video: HTMLVideoElement;
  connections: typeof HandLandmarker.HAND_CONNECTIONS = [];
  private landmarker: HandLandmarker | null = null;
  /** 加载中（或已加载）的手势模型：摄像头开启失败时下载照常完成，下次开启直接沿用 */
  private loading: Promise<HandLandmarker> | null = null;
  private stream: MediaStream | null = null;
  private frameRequest = 0;

  /**
   * onFrame：每帧的识别结果；onError：识别或处理一帧时出错（此时已停止摄像头），
   * 不交给上层的话错误只会让逐帧循环悄悄停下，画面上看不出原因
   */
  constructor(
    private readonly onFrame: (frame: TrackingFrame) => void,
    private readonly onError: (error: Error) => void,
  ) {
    this.video = document.createElement('video');
    this.video.playsInline = true;
    this.video.muted = true;
  }

  get running(): boolean {
    return this.stream !== null;
  }

  /** 只加载并自检识别模型，不请求摄像头权限。 */
  async prepare(onProgress: (fraction: number) => void): Promise<void> {
    if (this.landmarker) onProgress(1);
    // 下载失败时清掉，下次重新下载
    this.loading ??= this.createLandmarker(onProgress).then(
      (landmarker) => (this.landmarker = landmarker),
      (error: unknown) => {
        this.loading = null;
        throw error;
      },
    );
    await this.loading;
  }

  /** 开启摄像头并开始检测。onProgress 报告手势模型的下载进度（0~1）；已加载过则直接为 1 */
  async start(onProgress: (fraction: number) => void): Promise<void> {
    if (this.running) return;
    // 模型加载（含 GPU 推理的初始化与自检）完成后才请求摄像头，两者不能并行：
    // iPhone Safari 上网站摄像头权限设为「允许」时，摄像头立即开始采集、与 GPU 初始化重叠，几秒后页面进程崩溃被重新载入；
    // 权限为「询问」时，采集要等用户点完授权弹窗才开始，不重叠就不出问题
    await this.prepare(onProgress);
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    this.stream = stream;
    this.video.srcObject = stream;
    await this.video.play();
    this.scheduleFrame();
  }

  stop(): void {
    this.video.cancelVideoFrameCallback(this.frameRequest);
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  /**
   * 运行时与模型首次开启要下载约 10MB（见 mediapipeFiles.ts），要等一会儿；之后从本地的 Cache Storage 读取，不再下载。
   * 按 DELEGATES 的顺序创建，用自检图验证能认出手才采用。
   */
  private async createLandmarker(onProgress: (fraction: number) => void): Promise<HandLandmarker> {
    const { HandLandmarker } = await import('@mediapipe/tasks-vision');
    this.connections = HandLandmarker.HAND_CONNECTIONS;
    const files = await downloadMediaPipe(onProgress, [publicFile(SELFTEST_IMAGE)]);
    const imagePath = URL.createObjectURL(new Blob([files.extra[0]], { type: 'image/jpeg' }));
    try {
      const image = new Image();
      image.src = imagePath;
      await image.decode();
      for (const delegate of DELEGATES) {
        const landmarker = await HandLandmarker.createFromOptions(files.fileset, {
          baseOptions: { modelAssetBuffer: files.model, delegate },
          runningMode: 'VIDEO',
          // 始终最多检测两只手：画面里有几只就显示几只
          numHands: 2,
          minHandDetectionConfidence: 0.6,
          minHandPresenceConfidence: 0.6,
          minTrackingConfidence: 0.5,
        });
        // 时刻 0：摄像头帧的时刻（requestVideoFrameCallback 给出）都在它之后，视频模式要求时刻递增
        if (landmarker.detectForVideo(image, 0).landmarks.length > 0) return landmarker;
        landmarker.close();
      }
      throw new LocalizedError((m) => m.errors.unsupportedDevice);
    } finally {
      files.release();
      URL.revokeObjectURL(imagePath);
    }
  }

  private scheduleFrame(): void {
    this.frameRequest = this.video.requestVideoFrameCallback((now) => {
      if (!this.running || !this.landmarker) return;
      try {
        const result = this.landmarker.detectForVideo(this.video, now);
        this.onFrame(toTrackingFrame(result, this.video.videoWidth, this.video.videoHeight));
      } catch (error) {
        this.stop();
        this.onError(error as Error);
        return;
      }
      this.scheduleFrame();
    });
  }
}

/** MediaPipe 的识别结果 → TrackingFrame（width、height 为输入画面的像素尺寸） */
export function toTrackingFrame(result: HandLandmarkerResult, width: number, height: number): TrackingFrame {
  const hands = result.landmarks.map((landmarks, i): TrackedHand => {
    const category = result.handedness[i][0];
    return {
      // 新版 MediaPipe 的左右手即被拍摄者真实的左右手（输入未镜像时）
      side: category.categoryName === 'Left' ? 'left' : 'right',
      score: category.score,
      image: landmarks.map((p) => new Vector3(p.x * width, p.y * height, p.z * width)),
    };
  });
  return { hands, width, height };
}
