import { MeshBasicMaterial, Vector3 } from 'three';
import type { HandAsset } from '../../src/hand/HandAsset';
import { HandModel } from '../../src/hand/HandModel';
import { buildRealisticAsset } from '../../src/hand/realisticBody';
import { FINGERS, FINGER_CHAINS, jointIndex } from '../../src/hand/skeleton';

export interface Candidate {
  dz: number;
  cost: number;
  pose: number[][];
  position: number[];
}

export interface Sample {
  index: number;
  focal: number;
  x: number;
  y: number;
  width: number;
  finger: number;
  dz: number;
  baseline: number;
  front: Candidate;
  back: Candidate;
}

// FreiHAND 原图的主点在正中。以相机深度的倒数插值，只保留可见三角形的手指标号。
export const SIZE = 224;

const THUMB = 1;
function rasterizer(asset: HandAsset, width: number, height: number, boniness: number) {
  const pixels = width * height;
  const hand = new HandModel(buildRealisticAsset(asset), new MeshBasicMaterial(), 'right');
  hand.boniness = boniness;
  const { mesh } = hand;
  const { skinIndex, position } = asset.geometry.attributes;
  const triangles = asset.geometry.index!.array;
  const vertices = Array.from({ length: position.count }, () => new Vector3());
  const parts = new Map<number, number>();
  FINGERS.forEach((finger, i) => {
    for (const name of FINGER_CHAINS[finger].slice(1)) parts.set(jointIndex(name), i + 1);
  });
  const ids = vertices.map((_, i) => parts.get(skinIndex.getX(i)) ?? 0);
  const depth = new Float32Array(pixels);
  const visible = new Uint8Array(pixels);
  const covered = new Uint8Array(pixels);

  function draw(a: Vector3, b: Vector3, c: Vector3, id: number) {
    const ax = b.x - a.x, ay = b.y - a.y, bx = c.x - a.x, by = c.y - a.y;
    const det = ax * by - ay * bx;
    if (!det) return;
    const left = Math.max(0, Math.ceil(Math.min(a.x, b.x, c.x)));
    const right = Math.min(width - 1, Math.floor(Math.max(a.x, b.x, c.x)));
    const top = Math.max(0, Math.ceil(Math.min(a.y, b.y, c.y)));
    const bottom = Math.min(height - 1, Math.floor(Math.max(a.y, b.y, c.y)));
    for (let y = top; y <= bottom; y++) for (let x = left; x <= right; x++) {
      const u = ((x - a.x) * by - (y - a.y) * bx) / det;
      const v = ((y - a.y) * ax - (x - a.x) * ay) / det;
      if (u < 0 || v < 0 || u + v > 1) continue;
      const i = y * width + x;
      covered[i] |= 1 << id;
      const z = a.z + u * (b.z - a.z) + v * (c.z - a.z);
      if (z > depth[i]) {
        depth[i] = z;
        visible[i] = id;
      }
    }
  }

  return (focal: number, candidate: Pick<Candidate, 'pose' | 'position'>) => {
    depth.fill(0);
    visible.fill(0);
    covered.fill(0);
    hand.pose.forEach((q, i) => q.fromArray(candidate.pose[i]));
    hand.applyPose(hand.pose);
    hand.placement.position.fromArray(candidate.position);
    hand.root.updateMatrixWorld(true);
    for (let i = 0; i < vertices.length; i++) {
      const p = mesh.getVertexPosition(i, vertices[i]).applyMatrix4(mesh.matrixWorld);
      const z = -1 / p.z;
      p.set(width / 2 + focal * p.x * z, height / 2 - focal * p.y * z, z);
    }
    for (let i = 0; i < triangles.length; i += 3) {
      const a = triangles[i], b = triangles[i + 1], c = triangles[i + 2];
      draw(vertices[a], vertices[b], vertices[c], ids[b] === ids[c] ? ids[b] : ids[a]);
    }
    return { visible, covered };
  };
}

export function renderer(asset: HandAsset) {
  const render = rasterizer(asset, SIZE, SIZE, 0);
  return (sample: Sample, candidate: Candidate) => boundary(render(sample.focal, candidate).visible, sample);
}

// 同时记录覆盖和最前层。移开指尖、两指都被遮住、票数相同均不算纠正成功。
export function visibility(asset: HandAsset, width: number, height: number, boniness: number) {
  const render = rasterizer(asset, width, height, boniness);
  return (candidate: Pick<Candidate, 'pose' | 'position'>, focal: number, finger: number) => {
    const { visible, covered } = render(focal, candidate);
    const other = finger + 1;
    const mask = (1 << THUMB) | (1 << other);
    let front = 0, back = 0, hidden = 0;
    for (let i = 0; i < covered.length; i++) {
      if ((covered[i] & mask) !== mask) continue;
      if (visible[i] === THUMB) front++;
      else if (visible[i] === other) back++;
      else hidden++;
    }
    return { front, back, hidden, order: Math.sign(front - back) };
  };
}

interface Edge { x: number; y: number; nx: number; ny: number }

// 只看交叠位置两指相邻的可见内轮廓，排除手掌、背景与第三根手指。
// 在小邻域对两侧的标号求一阶矩，估计边缘法向，避免直接拿像素阶梯方向作比较。
function boundary(ids: Uint8Array, sample: Sample): Edge[] {
  const lines: Edge[] = [];
  const other = sample.finger + 1;
  const around = sample.width;
  for (let y = 2; y < SIZE - 2; y++) for (let x = 2; x < SIZE - 2; x++) {
    const i = y * SIZE + x;
    if (ids[i] !== THUMB || (x - sample.x) ** 2 + (y - sample.y) ** 2 > around ** 2) continue;
    if (ids[i - 1] !== other && ids[i + 1] !== other && ids[i - SIZE] !== other && ids[i + SIZE] !== other) continue;
    let nx = 0, ny = 0;
    for (let v = -2; v <= 2; v++) for (let u = -2; u <= 2; u++) {
      const id = ids[i + u + v * SIZE];
      const sign = Number(id === other) - Number(id === THUMB);
      nx += sign * u;
      ny += sign * v;
    }
    const length = Math.hypot(nx, ny);
    if (length > 0) lines.push({ x, y, nx: nx / length, ny: ny / length });
  }
  return lines;
}

// 沿候选轮廓法向寻找照片的同向 Sobel 梯度。以两指半径之和的 1/4（约 4 mm）
// 作为投影误差尺度，越远衰减越大。按轮廓长度取平均，不让更长的轮廓天然得高分。
export function score(lines: Edge[], photo: Uint8Array, width: number) {
  if (!lines.length) return null;
  const sigma = width / 4;
  const range = Math.ceil(2 * sigma);
  let sum = 0;
  for (const { x, y, nx, ny } of lines) {
    let best = 0;
    for (let k = -range; k <= range; k++) {
      const u = Math.round(x + k * nx), v = Math.round(y + k * ny);
      if (u <= 0 || u >= SIZE - 1 || v <= 0 || v >= SIZE - 1) continue;
      const i = v * SIZE + u;
      const a = i - SIZE, b = i + SIZE;
      const gx = photo[a + 1] - photo[a - 1] + 2 * (photo[i + 1] - photo[i - 1]) + photo[b + 1] - photo[b - 1];
      const gy = photo[b + 1] - photo[a + 1] + 2 * (photo[b] - photo[a]) + photo[b - 1] - photo[a - 1];
      best = Math.max(best, Math.abs(nx * gx + ny * gy) * Math.exp(-0.5 * (k / sigma) ** 2));
    }
    sum += best;
  }
  return sum / lines.length;
}
