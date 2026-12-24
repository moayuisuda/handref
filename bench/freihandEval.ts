import { readFileSync } from 'node:fs';
import { Quaternion, Vector3 } from 'three';
import { createPose } from '../src/hand/pose';
import { LANDMARK_PARENT } from '../src/hand/skeleton';
import { fitRotation, centroid } from '../src/math/rigidFit';
import { observeHand, palmSpan } from '../src/tracking/geometry';
import { HandFitter } from '../src/tracking/HandFitter';
import { restLandmarks } from '../src/tracking/landmarks';
import { parseRecording, type TrackingRecording } from '../src/tracking/TrackingRecorder';
import { loadTestAsset } from '../test/assets';
import { posedLandmarks } from '../test/observe';

/**
 * 真值基准（npm run bench-freihand）：FreiHAND 评测集（Zimmermann et al., ICCV 2019）的真实照片与三维真值，
 * 走「MediaPipe → 拟合器」整条链，量还原的手势与真值的差距。录制数据没有真值，只能拿 MediaPipe 的原始关键点对照，
 * 而原始关键点本身也有误差；这里的误差是对真值的。
 *
 * 输入在 bench/data/freihand/（不入库，准备方法见 README）：evaluation_xyz.json（相机坐标系的 21 点真值，米，与 MediaPipe 同一顺序）、
 * evaluation_K.json（各照片的相机内参）、freihand-detections.json（freihand.html 的识别结果）。全部是右手。
 * 每张照片单独从零求解（刚检测到手的情形）。
 *
 * 真值是 MANO 关节，与 MediaPipe 关键点（模型上按其标定，landmarks.ts）的定义不完全相同，手的大小与比例也因人而异，
 * 所以只比与位置、大小无关的量：
 *   - 对齐误差：相似变换（旋转、缩放、平移）对齐后各关键点的偏差（毫米，真值尺度），全部与拇指分开；
 *   - 指段方向：按手掌五点（手腕与四个指根）对齐朝向后，各指段（关键点到上一个关键点）方向与真值的夹角，按手指统计；
 *   - 拇指离掌面：拇指尖到手掌平面（手腕、食指根、小指根）的有向距离，掌心方向为正，按手掌尺寸换算到真值尺度后与真值之差。
 *     「拇指浮在掌前」即此值偏正；
 *   - 拇指尖到食指根的距离与真值之差（同样按手掌尺寸换算）。
 * 「拇指贴掌」子集：真值拇指尖到食指根不到 THUMB_TUCKED（敬礼、并拢、握拳一类，单目下拇指远近最含糊的情形）。
 * MediaPipe 原始关键点（深度按标定尺度换算）一并统计，对照拟合是减少还是增加了误差。
 */
const DATA = new URL('./data/freihand/', import.meta.url);
const THUMB_TUCKED = 0.04;
const PALM = [0, 5, 9, 13, 17];
const FINGERS = { thumb: [2, 3, 4], index: [6, 7, 8], middle: [10, 11, 12], ring: [14, 15, 16], little: [18, 19, 20] };
const SEGMENT_WRONG = 30;

const read = <T>(name: string): T => JSON.parse(readFileSync(new URL(name, DATA), 'utf8')) as T;
const truth = read<number[][][]>('evaluation_xyz.json').map((hand) => hand.map(([x, y, z]) => new Vector3(x, -y, -z)));
const intrinsics = read<number[][][]>('evaluation_K.json');
const detections = parseRecording(read<TrackingRecording>('freihand-detections.json'));

/** 一只手（21 点）对真值的各项误差 */
interface Errors {
  aligned: number[];
  segments: number[];
  thumbHeight: number;
  thumbIndex: number;
}

/** 相似变换对齐 points → target 后各点的偏差 */
function alignedErrors(points: Vector3[], target: Vector3[]): number[] {
  const rotation = fitRotation(points, target, new Quaternion());
  const a = centroid(points), b = centroid(target);
  const rotated = points.map((p) => p.clone().sub(a).applyQuaternion(rotation));
  const centered = target.map((p) => p.clone().sub(b));
  const scale = rotated.reduce((s, p, i) => s + p.dot(centered[i]), 0) / rotated.reduce((s, p) => s + p.lengthSq(), 0);
  return rotated.map((p, i) => p.multiplyScalar(scale).distanceTo(centered[i]));
}

/** 拇指尖到掌面的有向距离（掌心方向为正）与到食指根的距离，均以手掌尺寸为单位 */
function thumbMeasures(p: Vector3[]): { height: number; index: number } {
  const normal = p[5].clone().sub(p[0]).cross(p[17].clone().sub(p[0])).normalize();
  const span = palmSpan(p);
  return { height: p[4].clone().sub(p[0]).dot(normal) / span, index: p[4].distanceTo(p[5]) / span };
}

function measure(points: Vector3[], target: Vector3[]): Errors {
  const palm = fitRotation(PALM.map((i) => points[i]), PALM.map((i) => target[i]), new Quaternion());
  const direction = (p: Vector3[], i: number) => p[i].clone().sub(p[LANDMARK_PARENT[i]]).normalize();
  const segments = points.map((_, i) => (i === 0 ? 0 : (direction(points, i).applyQuaternion(palm).angleTo(direction(target, i)) * 180) / Math.PI));
  const m = thumbMeasures(points), t = thumbMeasures(target);
  const span = palmSpan(target);
  return { aligned: alignedErrors(points, target), segments, thumbHeight: (m.height - t.height) * span, thumbIndex: (m.index - t.index) * span };
}

const asset = await loadTestAsset();
const modelSpan = palmSpan(restLandmarks(asset.rig));
const results: { raw: Errors; fit: Errors; tucked: boolean }[] = [];
const started = performance.now();
for (const { time: index, frame } of detections) {
  const hand = frame.hands[0];
  if (!hand) continue;
  const observation = observeHand(hand, frame.width, frame.height, modelSpan, intrinsics[index][0][0]);
  const fitter = new HandFitter(asset);
  fitter.solve(observation, 0);
  const fitted = posedLandmarks(asset.rig, fitter.pose(createPose(asset.rig)));
  const raw = observation.points.map((p) => new Vector3(p.x * observation.depth, p.y * observation.depth, p.z));
  const target = truth[index];
  results.push({ raw: measure(raw, target), fit: measure(fitted, target), tucked: target[4].distanceTo(target[5]) < THUMB_TUCKED });
}

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const median = (v: number[]) => v.slice().sort((a, b) => a - b)[Math.floor(v.length / 2)];
const mm = (v: number) => (v * 1000).toFixed(1).padStart(5);
const deg = (v: number) => v.toFixed(1).padStart(5);

function report(title: string, rows: typeof results): string[] {
  const lines = [`${title} (${rows.length} images)`];
  for (const method of ['raw', 'fit'] as const) {
    const e = rows.map((r) => r[method]);
    const all = e.flatMap((x) => x.aligned), thumb = e.flatMap((x) => x.aligned.slice(1, 5));
    const fingers = Object.entries(FINGERS).map(([name, ids]) => {
      const angles = e.flatMap((x) => ids.map((i) => x.segments[i]));
      return `${name} ${deg(median(angles))}°/${(angles.filter((a) => a > SEGMENT_WRONG).length / angles.length * 100).toFixed(0).padStart(2)}%`;
    });
    const height = e.map((x) => x.thumbHeight), index = e.map((x) => x.thumbIndex);
    lines.push(
      `  ${method === 'raw' ? 'MediaPipe' : 'Fitted   '}  aligned error, all ${mm(mean(all))} thumb ${mm(mean(thumb))} mm | ` +
        `segment angle, median / above ${SEGMENT_WRONG}° ${fingers.join('  ')} | ` +
        `thumb height, mean bias ${mm(mean(height))} median absolute error ${mm(median(height.map(Math.abs)))} | thumb to index, mean bias ${mm(mean(index))} median absolute error ${mm(median(index.map(Math.abs)))} mm`,
    );
  }
  return lines;
}

const detected = results.length;
console.log(
  [
    `FreiHAND | ${truth.length} images, detections ${detected} | fitting time ${((performance.now() - started) / 1000).toFixed(0)} s`,
    ...report('All detections', results),
    ...report(`Tucked thumb (reference tip to index base < ${THUMB_TUCKED * 1000} mm)`, results.filter((r) => r.tucked)),
  ].join('\n'),
);
