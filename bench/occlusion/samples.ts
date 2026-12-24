import { DEPTH_REFERENCE, LANDMARK_NOISE } from '../../src/tracking/landmarks';
import { Vector3 } from 'three';
import { palmSpan, type HandObservation } from '../../src/tracking/geometry';
import { at, overlaps, span, type Pair } from './fit';

// 数据集相机的 +z 指向远方。只评估真值下也明显重叠且有明确前后差的样本。
export function label(p: Vector3[], { b, t, s, width }: Pair, focal: number) {
  const a = at(p, 3, t), other = at(p, b, s);
  const project = (v: Vector3) => v.multiplyScalar(focal / v.z);
  const scale = span / palmSpan(p);
  const dz = (other.z - a.z) * scale;
  const gap = project(a.clone()).distanceTo(project(other.clone())) * (a.z + other.z) / (2 * focal) * scale;
  if (gap > width / 2 || Math.abs(dz) < width / 2) return null;
  return dz;
}

// 局部模型和整手模型共用像素坐标。深度只用于生成标签和评估。
export function patch(o: HandObservation, pair: Pair, camera: number[][]) {
  const focal = camera[0][0];
  const pixel = (x: number, y: number) => [camera[0][2] + x * focal, camera[1][2] - y * focal];
  const [x, y] = pixel(pair.center.x / o.depth, pair.center.y / o.depth);
  const points = o.points.map(p => pixel(p.x, p.y));
  const segments = [3, 4, pair.b, pair.b + 1].map(i => points[i]);
  return { x, y, width: pair.width * focal / o.depth, segments, points, b: pair.b };
}

export function trainingPairs(p: Vector3[], camera: number[][]) {
  const points = p.map(v => new Vector3(v.x / v.z, -v.y / v.z, 0));
  const o = { points, depth: p[0].z * span / palmSpan(p) };
  const samples = [];
  for (const pair of overlaps(o)) {
    if (pair.ratio > 0.5) continue;
    const dz = label(p, pair, camera[0][0]);
    if (dz !== null) samples.push({ ...patch(o, pair, camera), finger: pair.finger, dz });
  }
  return samples;
}

// 两根手指沿各自的深度参照链累加误差，共用的上游观测在做差时抵消。
// 独立高斯噪声是本轮对照的近似，不能把这个尺度当成实测的遮挡置信度。
export function depthEvidence(o: HandObservation, { t, b, s }: Pair) {
  const raw = at(o.points, 3, t).z - at(o.points, b, s).z;
  const weights = new Float64Array(DEPTH_REFERENCE.length);
  weights[3] = 1 - t;
  weights[4] = t;
  weights[b] = s - 1;
  weights[b + 1] = -s;
  let variance = 0;
  for (let i = weights.length - 1; i > 0; i--) {
    variance += (weights[i] * LANDMARK_NOISE[i].depth) ** 2;
    weights[DEPTH_REFERENCE[i]] += weights[i];
  }
  return { raw, sigma: Math.sqrt(variance) };
}

type Score = { dz: number; cost: number };

export function orderSummary(front: Score, back: Score) {
  const margin = front.dz > 0 && back.dz < 0 ? back.cost - front.cost : null;
  return { front: front.dz, back: back.dz, margin };
}
