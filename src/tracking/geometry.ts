import { MathUtils, Vector3 } from 'three';
import type { TrackedHand } from './HandTracker';

/**
 * 摄像头画面长边方向的典型视场角：16:9 的笔记本摄像头垂直约 48°、水平约 77°，手机前置摄像头长边也在 70°~80°。
 * 按长边定义，手机竖屏（画面竖着、长边在竖直方向）与横屏得到同样的镜头。只影响远近与透视程度的整体比例，不需要精确。
 */
const WEBCAM_FOV_LONG = 77;

/** 画面尺寸（像素）对应的针孔相机焦距（像素） */
export function webcamFocal(width: number, height: number): number {
  return Math.max(width, height) / 2 / Math.tan(MathUtils.degToRad(WEBCAM_FOV_LONG) / 2);
}

/**
 * MediaPipe 相对深度（z）的尺度：名义上与 x 同尺度，实测前后距离被放大约 1.27 倍，
 * 换算时乘以此系数。由 bench/landmarkCalibration.ts 标定（渲染已知手型，对比真实深度）。
 */
export const MEDIAPIPE_DEPTH_SCALE = 0.79;

/** 手掌上刚性的线段（关键点下标：手腕、食指根、中指根之间），用来比较画面尺寸与模型尺寸 */
const RIGID_SEGMENTS: readonly [number, number][] = [
  [0, 5],
  [0, 9],
  [5, 9],
];

/** 按关键点顺序排列的点集中，刚性手掌线段的总长 */
export function palmSpan(points: readonly Vector3[]): number {
  return RIGID_SEGMENTS.reduce((sum, [a, b]) => sum + points[a].distanceTo(points[b]), 0);
}

/**
 * 一只手在画面中的观测，供 HandFitter 拟合。相机在原点朝 -Z 看（three.js 约定）。
 * 模型保持自身尺寸：画面中的手掌换算成与模型手掌一样大，使用者手掌大小的差异折算进远近。
 */
export interface HandObservation {
  /**
   * 各关键点：x、y 为归一化像平面坐标（即相机坐标 X/−Z、Y/−Z，Y 向上）；
   * z 为相对手腕的深度（米，朝向镜头为正），由 MediaPipe 的相对深度按标定尺度与手掌尺寸换算，可靠性远低于 x、y。
   */
  points: Vector3[];
  /** 参考远近（米）：模型大小的手掌在画面中呈现这样大时离镜头的距离 */
  depth: number;
}

/** focal：镜头焦距（像素），网站按典型摄像头估计；已知内参的数据集（bench/freihandEval.ts）传入实际值。主点在画面中心 */
export function observeHand(hand: TrackedHand, width: number, height: number, modelPalmSpan: number, focal = webcamFocal(width, height)): HandObservation {
  // 深度换算到与 x、y 同尺度的像素
  const image = hand.image.map((p) => new Vector3(p.x, p.y, p.z * MEDIAPIPE_DEPTH_SCALE));
  // 每像素对应的模型长度；图像 z 参与手掌尺寸的计算，使比例不受手掌倾斜影响
  const unitsPerPixel = modelPalmSpan / palmSpan(image);
  return {
    // 图像：X 右、Y 下、Z 远离镜头 → X 右、Y 上、Z 朝向镜头
    points: image.map((p) => new Vector3((p.x - width / 2) / focal, -(p.y - height / 2) / focal, -p.z * unitsPerPixel)),
    depth: focal * unitsPerPixel,
  };
}

/** 沿 X 镜像（相机在镜像平面上）：真实左手的观测转到右手空间 */
export function mirrorObservation(o: HandObservation): HandObservation {
  return { points: o.points.map((p) => new Vector3(-p.x, p.y, p.z)), depth: o.depth };
}

