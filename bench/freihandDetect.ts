import { serializeFrame, type TrackingRecording } from '../src/tracking/TrackingRecorder';
import { detectImage } from './harness';

/**
 * FreiHAND 评测集的 MediaPipe 识别（freihand.html），结果供 bench/freihandEval.ts 对照三维真值评估拟合。
 * 识别必须在浏览器里跑（与网站同一份 wasm 运行时与模型），拟合与评估在 Node 中跑：改拟合器后不用重新识别。
 *
 * 数据集照片是 224×224 的手部特写，手几乎占满画面；四周补上 FREIHAND_PAD 像素的灰边再识别，给手掌检测器留出与摄像头画面相近的上下文。
 * 补边不改变焦距，画面中心仍是主点。约 84% 的照片能检测到手。
 * 输出与追踪录制同一格式（TrackingRecording，time 为照片序号），每张照片只保留置信度最高的一只手，检测不到则为空。
 */
const DATA = `${import.meta.env.BASE_URL}bench/data/freihand/`;
const IMAGE_SIZE = 224;
const FREIHAND_PAD = 112;
const SIZE = IMAGE_SIZE + 2 * FREIHAND_PAD;

const out = document.getElementById('out')!;
const count = ((await (await fetch(`${DATA}evaluation_K.json`)).json()) as unknown[]).length;
const canvas = document.createElement('canvas');
canvas.width = canvas.height = SIZE;
const context = canvas.getContext('2d')!;

const recording: TrackingRecording = { frames: [] };
for (let i = 0; i < count; i++) {
  const image = new Image();
  image.src = `${DATA}rgb/${String(i).padStart(8, '0')}.jpg`;
  await image.decode();
  context.fillStyle = '#808080';
  context.fillRect(0, 0, SIZE, SIZE);
  context.drawImage(image, FREIHAND_PAD, FREIHAND_PAD);
  const frame = detectImage(canvas, SIZE, SIZE);
  const best = frame.hands.reduce<(typeof frame.hands)[number] | undefined>((a, h) => (a && a.score >= h.score ? a : h), undefined);
  recording.frames.push(serializeFrame(i, { ...frame, hands: best ? [best] : [] }));
  if (i % 200 === 0) out.textContent = `Detecting hands ${i}/${count}`;
}

const detected = recording.frames.filter((f) => f.hands.length > 0).length;
out.textContent = `Detected hands in ${detected} of ${count} images (${((detected / count) * 100).toFixed(1)}%). Move freihand-detections.json to bench/data/freihand/.`;
const link = document.createElement('a');
link.href = URL.createObjectURL(new Blob([JSON.stringify(recording)], { type: 'application/json' }));
link.download = 'freihand-detections.json';
link.click();
