import { Color, DirectionalLight, MathUtils, HemisphereLight, NeutralToneMapping, PerspectiveCamera, Scene, SRGBColorSpace, Vector3, WebGLRenderer } from 'three';
import { HandsController } from '../src/app/HandsController';
import { HAND_VIEWS } from '../src/app/views';
import { measureGirth } from '../src/hand/girth';
import { loadHandAsset } from '../src/hand/HandAsset';
import type { HandModel } from '../src/hand/HandModel';
import { createSkinMaterial } from '../src/render/materials';
import { applyTracking, createInitialState } from '../src/state';
import { CapsuleAxes, handCapsules, penetration, surfaceDistance } from '../src/tracking/collision';
import type { TrackingFrame } from '../src/tracking/HandTracker';
import { parseRecording, type RecordedFrame, type TrackingRecording } from '../src/tracking/TrackingRecorder';

/**
 * 重放网站导出的追踪数据（网址带 ?record 时，摄像头模式下「导出最近 5 秒追踪数据」）：按原时序把每帧识别结果交给与网站相同的 HandsController，
 * 拖动时间轴查看任一帧：MediaPipe 关键点（摄像头画面坐标，未镜像），以及还原的手从镜头方向、正上方、侧面三个方向看
 * （两手的远近关系在后两者中一目了然），另列出两手之间的最小间隙、最深穿插与远近差。
 * 显示的是追踪求解的直接结果（不经网站显示时的平滑）。
 */
const VIEW_SIZE = 320;
/** 三个观察方向（从手指向观察者）：网站的「回正」视角（摄像头模式下与摄像头画面一致）、正上方、右侧 */
const CAMERA_VIEW = HAND_VIEWS.find((v) => v.id === 'front')!;
const VIEWS: { name: string; orient(controller: HandsController): { direction: Vector3; up: Vector3 } }[] = [
  { name: 'Camera', orient: (c) => CAMERA_VIEW.orient(c.referenceFrame(), c.webcamDirection() ?? new Vector3(0, 0, 1)) },
  { name: 'Top (camera below)', orient: () => ({ direction: new Vector3(0, 1, 0), up: new Vector3(0, 0, -1) }) },
  { name: 'Right (camera on left)', orient: () => ({ direction: new Vector3(1, 0, 0), up: new Vector3(0, 1, 0) }) },
];
/** 关键点连线：手腕到各指根，及各指的四个点 */
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
const SIDE_COLORS = { right: '#ff8a3d', left: '#4db6ff' };

const asset = await loadHandAsset(`${import.meta.env.BASE_URL}models/hand-right.glb`);
const material = createSkinMaterial('#e3b48f');
const capsules = handCapsules(measureGirth(asset));

const renderer = new WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(VIEW_SIZE * VIEWS.length, VIEW_SIZE);
renderer.outputColorSpace = SRGBColorSpace;
renderer.toneMapping = NeutralToneMapping;
renderer.setScissorTest(true);
const scene = new Scene();
scene.background = new Color('#2a2c31');
scene.add(new HemisphereLight('#ffffff', '#444444', 1.6));
const key = new DirectionalLight('#ffffff', 2.2);
key.position.set(0.5, 1, 1);
scene.add(key);
const camera = new PerspectiveCamera(30, 1, 0.01, 10);

/** 一帧重放后的结果：三个方向的渲染图与两手之间的指标 */
interface ReplayedFrame {
  time: number;
  hands: number;
  image: string;
  stats: string;
}

function replay(frames: RecordedFrame[]): ReplayedFrame[] {
  const controller = new HandsController(asset, material);
  scene.add(controller.group);
  const state = createInitialState('zh');
  state.source = 'camera';
  const result = frames.map(({ time, frame }) => {
    const tracked = controller.track(frame, time);
    if (tracked) applyTracking(state, tracked);
    controller.sync(state);
    controller.update(100);
    return { time, hands: frame.hands.length, image: render(controller), stats: tracked && frame.hands.length === 2 ? between(controller) : '' };
  });
  scene.remove(controller.group);
  return result;
}

/** 三个方向各渲染一次，按手的取景半径定观察距离（两只手都完整入画） */
function render(controller: HandsController): string {
  const distance = controller.framingRadius() / Math.sin(MathUtils.degToRad(camera.fov / 2));
  VIEWS.forEach((view, i) => {
    const { direction, up } = view.orient(controller);
    camera.position.copy(direction).multiplyScalar(distance);
    camera.up.copy(up);
    camera.lookAt(0, 0, 0);
    renderer.setViewport(i * VIEW_SIZE, 0, VIEW_SIZE, VIEW_SIZE);
    renderer.setScissor(i * VIEW_SIZE, 0, VIEW_SIZE, VIEW_SIZE);
    renderer.render(scene, camera);
  });
  return renderer.domElement.toDataURL();
}

/** 两只手之间：最小表面间隙、最深穿插（超出软组织压缩量，毫米）、两手腕的远近差（左手减右手，朝镜头为正） */
function between(controller: HandsController): string {
  const axes = (hand: HandModel) => {
    hand.root.updateWorldMatrix(true, true);
    return new CapsuleAxes(capsules).update(hand.mesh.skeleton.bones.map((b) => b.getWorldPosition(new Vector3())));
  };
  const [r, l] = [axes(controller.hands.right), axes(controller.hands.left)];
  let gap = Infinity;
  let deepest = 0;
  capsules.forEach((_, i) =>
    capsules.forEach((_, j) => {
      gap = Math.min(gap, surfaceDistance(r, i, l, j));
      deepest = Math.max(deepest, penetration(r, i, l, j));
    }),
  );
  const depth = controller.hands.left.placement.position.z - controller.hands.right.placement.position.z;
  return `Minimum hand gap ${(Math.max(0, gap) * 1000).toFixed(1)}mm | maximum penetration ${deepest.toFixed(1)}mm | wrist depth difference ${(depth * 1000).toFixed(0)}mm`;
}

/** 画出一帧的 MediaPipe 关键点（按画面宽度缩放到 VIEW_SIZE；与网站的小窗一样左右镜像） */
function drawLandmarks(canvas: HTMLCanvasElement, frame: TrackingFrame): void {
  const scale = VIEW_SIZE / frame.width;
  canvas.width = VIEW_SIZE;
  canvas.height = Math.round(frame.height * scale);
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#2a2c31';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(-1, 0, 0, 1, canvas.width, 0);
  for (const hand of frame.hands) {
    ctx.strokeStyle = ctx.fillStyle = SIDE_COLORS[hand.side];
    for (const [a, b] of BONES) {
      ctx.beginPath();
      ctx.moveTo(hand.image[a].x * scale, hand.image[a].y * scale);
      ctx.lineTo(hand.image[b].x * scale, hand.image[b].y * scale);
      ctx.stroke();
    }
    for (const p of hand.image) ctx.fillRect(p.x * scale - 1.5, p.y * scale - 1.5, 3, 3);
  }
}

const input = document.querySelector<HTMLInputElement>('#file')!;
const slider = document.querySelector<HTMLInputElement>('#time')!;
const label = document.querySelector<HTMLElement>('#label')!;
const landmarks = document.querySelector<HTMLCanvasElement>('#landmarks')!;
const views = document.querySelector<HTMLImageElement>('#views')!;
document.querySelector('#captions')!.textContent = ['MediaPipe landmarks (orange right, blue left)', ...VIEWS.map((v) => v.name)].join(' | ');

input.addEventListener('change', async () => {
  const file = input.files?.[0];
  if (!file) return;
  label.textContent = 'Replaying…';
  const recording = JSON.parse(await file.text()) as TrackingRecording;
  const frames = parseRecording(recording);
  const replayed = replay(frames);
  slider.max = String(frames.length - 1);
  const show = () => {
    const k = Number(slider.value);
    const { time, hands, image, stats } = replayed[k];
    drawLandmarks(landmarks, frames[k].frame);
    views.src = image;
    label.textContent = `Frame ${k + 1}/${frames.length} · ${(time / 1000).toFixed(2)}s · Hands ${hands} ${stats && `· ${stats}`}`;
  };
  slider.oninput = show;
  slider.value = slider.max;
  show();
});
