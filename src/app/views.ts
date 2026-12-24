import { Vector3 } from 'three';
import type { HandFrame } from '../hand/HandModel';

export interface ViewPreset {
  /** 工具栏上的视角名称在界面文案中按 id 取（i18n.ts） */
  id: string;
  /** 由手的解剖坐标系与摄像头所在方向（webcam，从手指向摄像头；未追踪时为 +Z）求镜头方向（从手指向镜头）与上方向 */
  orient(frame: HandFrame, webcam: Vector3): { direction: Vector3; up: Vector3 };
}

/** 从摄像头所在的方向看。预设模式下为世界正前方；摄像头模式下即摄像头看手的角度（镜像画面） */
const fromWebcam: ViewPreset = { id: 'front', orient: (_, webcam) => ({ direction: webcam.clone(), up: new Vector3(0, 1, 0) }) };

/** 手：方向 = dorsal·d + radial·r + fingers·f；上方向默认沿手指，视线与手指平行时改用手背方向 */
const anatomical = (id: string, d: number, r: number, f: number): ViewPreset => ({
  id,
  orient: ({ dorsal, radial, fingers }) => {
    const direction = new Vector3().addScaledVector(dorsal, d).addScaledVector(radial, r).addScaledVector(fingers, f).normalize();
    const alongFingers = Math.abs(direction.dot(fingers)) > 0.9;
    return { direction, up: (alongFingers ? dorsal : fingers).clone() };
  },
});

export const HAND_VIEWS: readonly ViewPreset[] = [
  fromWebcam,
  // 打开页面时的初始视角
  anatomical('back-34', 0.8, 0.55, 0.25),
  // 工具栏上的四个方向
  anatomical('back', 1, 0, 0),
  anatomical('palm', -1, 0, 0),
  anatomical('thumb', 0, 1, 0),
  anatomical('pinky', 0, -1, 0),
];

/** 人台始终直立、面朝 +Z（人的左侧在 +X），视角是固定的方向 */
const torsoView = (id: string, x: number, y: number, z: number) => ({ id, direction: new Vector3(x, y, z).normalize(), up: new Vector3(0, 1, 0) });

export const TORSO_VIEWS: readonly { id: string; direction: Vector3; up: Vector3 }[] = [
  // 切换到人台时的初始视角：前侧方略高
  torsoView('torso-34', 0.5, 0.15, 0.8),
  // 工具栏上的四个方向
  torsoView('torso-front', 0, 0, 1),
  torsoView('torso-back', 0, 0, -1),
  torsoView('torso-left', 1, 0, 0),
  torsoView('torso-right', -1, 0, 0),
];
