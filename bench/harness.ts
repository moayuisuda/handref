import { HandLandmarker } from '@mediapipe/tasks-vision';
import { Color, DirectionalLight, HemisphereLight, MathUtils, NeutralToneMapping, PerspectiveCamera, Scene, SRGBColorSpace, Vector3, WebGLRenderer } from 'three';
import { loadHandAsset } from '../src/hand/HandAsset';
import { createSkinMaterial } from '../src/render/materials';
import { webcamFocal } from '../src/tracking/geometry';
import { toTrackingFrame, type TrackingFrame } from '../src/tracking/HandTracker';
import { downloadMediaPipe } from '../src/tracking/mediapipeFiles';

/**
 * 开发用工具（追踪基准、关键点标定）共用的环境：把模型渲染成「摄像头画面」交给真实的 MediaPipe 识别。
 * 镜头视场角与网站假定的摄像头一致，识别结果按网站的格式（TrackingFrame）给出。
 */
export const W = 960;
export const H = 720;

const base = import.meta.env.BASE_URL;
// wasm 运行时与模型与网站用的同一份（见 mediapipeFiles.ts）
const mediapipe = await downloadMediaPipe(() => {});
const landmarker = await HandLandmarker.createFromOptions(mediapipe.fileset, {
  baseOptions: { modelAssetBuffer: mediapipe.model, delegate: 'GPU' },
  runningMode: 'IMAGE',
  numHands: 2,
});
export const asset = await loadHandAsset(`${base}models/hand-right.glb`);
export const material = createSkinMaterial('#e3b48f');

const renderer = new WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(W, H);
renderer.outputColorSpace = SRGBColorSpace;
renderer.toneMapping = NeutralToneMapping;
export const scene = new Scene();
scene.background = new Color('#5d6066');
scene.add(new HemisphereLight('#ffffff', '#444444', 1.6));
const key = new DirectionalLight('#ffffff', 2.2);
key.position.set(0.5, 1, 1);
scene.add(key);
// 与追踪还原所用的针孔相机一致
export const camera = new PerspectiveCamera(MathUtils.radToDeg(2 * Math.atan(H / 2 / webcamFocal(W, H))), W / H, 0.01, 10);

/** 镜头移到 position，对准原点 */
export function look(position: Vector3): void {
  camera.position.copy(position);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
}

/** 渲染当前画面并识别 */
export function detect(): TrackingFrame {
  renderer.render(scene, camera);
  return detectImage(renderer.domElement, W, H);
}

/** 识别一幅 width × height 的画面（渲染图或数据集中的照片） */
export function detectImage(image: TexImageSource, width: number, height: number): TrackingFrame {
  return toTrackingFrame(landmarker.detect(image), width, height);
}
