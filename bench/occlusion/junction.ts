import type { Vector3 } from 'three';
import type { Girth } from '../../src/hand/girth';
import { radius, type Pair } from '../../src/tracking/occlusion/segments';

type Point = Pick<Vector3, 'x' | 'y'>;
type PixelSource = (x: number, y: number, size: number) => Uint8ClampedArray;
interface Boundary { nx: number; ny: number; distance: number }
interface Crossing { x: number; y: number; score: number }

// 把平均指半径归一到 12 个采样点。两条轮廓的内外分支各看一个半径。
const R = 12, SIZE = 8 * R;

// 到折线各段中最近一点的方向是指节轮廓法线，指尖也保留圆弧。
function boundary(points: Point[], start: number, end: number, r: number, x: number, y: number): Boundary {
  let dx = 0, dy = 0, best = Infinity;
  for (let i = start; i < end; i++) {
    const a = points[i], b = points[i + 1];
    const u = b.x - a.x, v = b.y - a.y, length2 = u * u + v * v;
    const t = length2 ? Math.min(1, Math.max(0, ((x - a.x) * u + (y - a.y) * v) / length2)) : 0;
    const ex = x - a.x - u * t, ey = y - a.y - v * t;
    const d = ex * ex + ey * ey;
    if (d < best) {
      best = d;
      dx = ex;
      dy = ey;
    }
  }
  const length = Math.sqrt(best);
  return { nx: dx / (length || 1), ny: dy / (length || 1), distance: length - r };
}

// 双线性重采样后用可分离二项式核平滑，避免把像素阶梯当成交界。
function luminance(read: PixelSource, left: number, top: number, scale: number) {
  const x0 = Math.floor(left) - 1, y0 = Math.floor(top) - 1;
  const stride = Math.ceil(SIZE * scale) + 4;
  const rgba = read(x0, y0, stride);
  const gray = (i: number) => 0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2];
  const data = new Float32Array(SIZE * SIZE);
  for (let y = 0; y < SIZE; y++) {
    const sy = top - y0 + (y + 0.5) * scale - 0.5, iy = Math.floor(sy), fy = sy - iy;
    for (let x = 0; x < SIZE; x++) {
      const sx = left - x0 + (x + 0.5) * scale - 0.5, ix = Math.floor(sx), fx = sx - ix;
      const i = iy * stride + ix;
      data[y * SIZE + x] = (1 - fy) * ((1 - fx) * gray(i) + fx * gray(i + 1))
        + fy * ((1 - fx) * gray(i + stride) + fx * gray(i + stride + 1));
    }
  }
  const tmp = new Float32Array(data.length);
  for (let d = 1; d <= SIZE; d *= SIZE) {
    const src = d === 1 ? data : tmp, dst = d === 1 ? tmp : data;
    for (let y = 2; y < SIZE - 2; y++) {
      for (let x = 2; x < SIZE - 2; x++) {
        const i = y * SIZE + x;
        dst[i] = (src[i - 2*d] + 4*src[i - d] + 6*src[i] + 4*src[i + d] + src[i + 2*d]) / 16;
      }
    }
  }
  return data;
}

// 沿轮廓切线采样，先累加有符号梯度，再取强度，抑制局部纹理。
function branch(data: Float32Array, x: number, y: number, n: Boundary, dir: number) {
  let sum = 0;
  for (let step = R / 4; step <= R; step++) {
    const i = Math.round(y + dir * n.nx * step) * SIZE + Math.round(x - dir * n.ny * step);
    sum += (data[i + 1] - data[i - 1]) * n.nx + (data[i + SIZE] - data[i - SIZE]) * n.ny;
  }
  return Math.abs(sum);
}

export function junctionVote(read: PixelSource, points: Point[], pair: Pair, widths: Girth[], pixelsPerMeter: number) {
  const { b, finger } = pair;
  const scale = pair.width * pixelsPerMeter / (2 * R);
  const center = [points[3], points[4], points[b], points[b + 1]];
  const left = center.reduce((v, p) => v + p.x, 0) / 4 - SIZE * scale / 2;
  const top = center.reduce((v, p) => v + p.y, 0) / 4 - SIZE * scale / 2;
  const xy = points.map(p => ({ x: (p.x - left) / scale, y: (p.y - top) / scale }));
  const r = radius(widths, 3) * pixelsPerMeter / scale;
  const data = luminance(read, left, top, scale);
  const root = 4 * finger + 1;
  const crossings: Crossing[] = [];
  let first = 0;
  for (let y = R + 3; y < SIZE - R - 3; y++) {
    for (let x = R + 3; x < SIZE - R - 3; x++) {
      const a = boundary(xy, 2, 4, r, x, y);
      if (Math.abs(a.distance) >= R) continue;
      const c = boundary(xy, root, root + 3, 2 * R - r, x, y);
      const cross = a.nx * c.ny - a.ny * c.nx;
      const d2 = a.distance ** 2 + c.distance ** 2;
      if (Math.abs(cross) < Math.SQRT1_2 || d2 >= R * R) continue;
      // 两条外侧分支均须可见，哪条轮廓向内延续，哪根手指就在前。
      const dir = Math.sign(cross);
      const outer = Math.min(branch(data, x, y, a, dir), branch(data, x, y, c, -dir));
      const diff = Math.min(outer, branch(data, x, y, a, -dir)) - Math.min(outer, branch(data, x, y, c, dir));
      const score = diff * Math.abs(cross) * Math.exp(-2 * d2 / (R * R));
      if (!score) continue;
      if (!crossings.length || Math.abs(score) > Math.abs(crossings[first].score)) first = crossings.length;
      crossings.push({ x, y, score });
    }
  }
  if (!crossings.length) return 0;
  const best = crossings[first];
  let second = 0;
  for (const p of crossings) {
    if ((p.x - best.x) ** 2 + (p.y - best.y) ** 2 < (2 * R) ** 2) continue;
    if (Math.abs(p.score) > Math.abs(second)) second = p.score;
  }
  return best.score * second > 0 ? Math.sign(best.score) : 0;
}
