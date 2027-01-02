import { MathUtils, Vector3 } from 'three';
import type { Weave } from './garments';
import type { Fastener } from './placket';
import type { Cut } from './cut';
import type { Fold } from './panelMesh';

/** 布料网格上的力学单元：三角形、铰链、边与各点的质量（ClothSolver.ts） */

/** 缝线处的抗弯刚度倍数：缝份叠了几层布，还压着明线 */
const SEAM_STIFFNESS = 4;
/** 熨出的折痕处的抗弯刚度、屈服角的倍数：折痕定了型，被撑开后会弹回来 */
const FOLD_STIFFNESS = 8;
const FOLD_YIELD = 20;
/** 单颗纽扣的质量（kg），通过钉扣线传给布面 */
const BUTTON_MASS = 0.00016;
/** 布的边缘只有一侧有三角形，另一侧的对角顶点 */
export const NO_VERTEX = 0xffffffff;

/** 布料的网格与裁剪：约束由它们得到 */
export interface ClothPattern {
  index: Uint32Array;
  /** 展平的裁片：布料的静止形状，边长、面积都取自它 */
  cut: Cut;
  /** 各裁片顶点处的布横向收拢成裁片宽度的多少倍 */
  gather: Float32Array;
  /** 衬布对各三角形抗弯、抗压刚度的倍率 */
  stiffness: Float32Array;
  /** 熨出的折痕 */
  folds: readonly Fold[];
  /** 袖头上的顶点：能顺着小臂往上滑，滑不过手 */
  cuff: Uint8Array;
  /** 固定点：跟随锚点 */
  pinned: Uint8Array;
  /** 已穿过扣眼的纽扣，顶点编号取自缝好的布面。 */
  fasteners: Fastener[];
  /** 打版时就重叠的布料顶点，始终参与自碰撞检测。 */
  overlap: Uint32Array;
  /** 第一块里片在 index 中的起点。缝到已有接缝时，共用顶点但不与外层组成弯曲铰链。 */
  liningStart?: number;
}

/** 网格的边：端点对、静止长度、两侧三角形的对角顶点 */
export interface Edges {
  pairs: Uint32Array;
  length: Float32Array;
  opposite: Uint32Array;
}

/**
 * 铰链：每条内部边一个 [e0, e1, w0, w1]（公共边的两端、两侧的对角顶点），刚度与面料抗弯刚度之比 3|e|² × 倍数 / A
 * （A 为两个三角形的面积和；倍数：版片衬了衬布、缝线处叠了几层布的地方更硬），
 * 屈服角的倍数：衬布是有弹性的，弯得更厉害才留下折痕；不受力时的角度（bend.wgsl 中向外凸为负）：熨出的折痕处不是 0
 */
export interface Hinges {
  vertices: Uint32Array;
  /** 刚度、屈服角倍数、静止角、对齐填充 */
  weight: Float32Array;
}

/** 一条边第一次出现时的信息：起点、终点、对角顶点，裁片上的起点（裁片顶点），所在的三角形 */
interface FirstEdge {
  a: number;
  b: number;
  opposite: number;
  cutA: number;
  triangle: number;
  /** 在 edges 中的序号 */
  edge: number;
}

/**
 * 网格的边（静止长度取自裁片，被皮带勒住的地方横向缩短）与每条内部边的铰链（公共边按第一个三角形的方向，两侧的对角顶点）。
 * 两侧三角形在裁片上不共用顶点，就是一条缝线：两片的边长取平均（差的那一点是吃势），抗弯刚度乘 SEAM_STIFFNESS
 */
export function clothTopology({ index, cut, gather, stiffness, folds, liningStart }: ClothPattern, positions: Float32Array, collarStart: number): { edges: Edges; hinges: Hinges } {
  const first = new Map<number, FirstEdge>();
  const pairs: number[] = [];
  const lengths: number[] = [];
  const opposites: number[] = [];
  const hinges: number[] = [];
  const weight: number[] = [];
  // 边的键：两端编号（小的在前）合成一个数，顶点数远小于 2²⁶
  const key = (a: number, b: number) => (a < b ? a * 67108864 + b : b * 67108864 + a);
  const pressed = new Map(folds.map(({ a, b, angle }) => [key(a, b), angle]));
  for (let t = 0; t < index.length; t += 3) {
    if (t === liningStart) first.clear();
    for (let k = 0; k < 3; k++) {
      const i = t + k, j = t + ((k + 1) % 3);
      const a = index[i], b = index[j], opposite = index[t + ((k + 2) % 3)];
      const cutA = cut.index[i], cutB = cut.index[j];
      const du = (cut.uv[cutA * 2] - cut.uv[cutB * 2]) * ((gather[cutA] + gather[cutB]) / 2);
      const dv = cut.uv[cutA * 2 + 1] - cut.uv[cutB * 2 + 1];
      const length = Math.hypot(du, dv);
      const e = key(a, b);
      const seen = first.get(e);
      if (seen === undefined) {
        first.set(e, { a, b, opposite, cutA, triangle: t, edge: lengths.length });
        pairs.push(a, b);
        lengths.push(length);
        opposites.push(opposite, NO_VERTEX);
        continue;
      }
      // 相邻三角形的公共边方向相反：这里的终点即第一个三角形里的起点
      const seam = seen.cutA !== cutB;
      const rest = (lengths[seen.edge] + length) / 2;
      lengths[seen.edge] = rest;
      opposites[seen.edge * 2 + 1] = opposite;
      // 铰链两侧承担同一弯矩，转角相加。按三角形在公共边上的高度加权柔度，
      // 袖布接到硬衬时仍能弯折，接缝也不会变成可以任意翻转的自由轴。
      const left = stiffness[seen.triangle / 3], right = stiffness[t / 3];
      const areaL = cutArea(cut, seen.triangle), areaR = cutArea(cut, t);
      const lined = (areaL + areaR) / (areaL / left + areaR / right);
      // 衬过的领面保留熨烫时的曲率。翻折线沿用领衬刚度，不再叠加普通缝份的硬度。
      const shaped = Math.max(seen.a, seen.b, seen.opposite, opposite) >= collarStart;
      const fold = pressed.get(e);
      // 挺缝上方的分片边只负责对齐网格，角度为零时按普通布面解算。
      // 有衬和无衬的机织裁片相接时，硬衬止于缝线，不能再给两侧同时叠一层缝份刚度。
      const sewn = seam && left === right && !shaped && fold === undefined;
      const factor = lined * (fold ? FOLD_STIFFNESS : sewn ? SEAM_STIFFNESS : 1);
      hinges.push(seen.a, seen.b, seen.opposite, opposite);
      weight.push((3 * rest * rest * factor) / (areaL + areaR), lined * (fold ? FOLD_YIELD : 1),
        shaped ? foldAngle(positions, seen.a, seen.b, seen.opposite, opposite) : -(fold ?? 0), 0);
    }
  }
  return {
    edges: { pairs: Uint32Array.from(pairs), length: Float32Array.from(lengths), opposite: Uint32Array.from(opposites) },
    hinges: { vertices: Uint32Array.from(hinges), weight: Float32Array.from(weight) },
  };
}

/** 三角形（首个角的序号 t）在裁片上的面积 */
function cutArea({ index, uv }: Cut, t: number): number {
  const a = index[t] * 2, b = index[t + 1] * 2, c = index[t + 2] * 2;
  return 0.5 * Math.abs((uv[b] - uv[a]) * (uv[c + 1] - uv[a + 1]) - (uv[b + 1] - uv[a + 1]) * (uv[c] - uv[a]));
}

/** 与 bend.wgsl 相同的有向二面角。 */
export function foldAngle(x: Float32Array, a: number, b: number, p: number, r: number): number {
  const point = (i: number) => new Vector3().fromArray(x, i * 3);
  const edge = point(b).sub(point(a)).normalize();
  const first = edge.clone().cross(point(p).sub(point(a))).normalize();
  const second = point(r).sub(point(a)).cross(edge).normalize();
  return Math.atan2(second.clone().cross(first).dot(edge), first.dot(second));
}

/** 各点的质量倒数：相邻三角形各分摊三分之一的布重，扣点再加纽扣质量；固定点为 0 */
export function vertexInverseMass({ cut, index, pinned, fasteners }: ClothPattern, density: number, collarStart: number): Float32Array {
  const mass = new Float32Array(pinned.length);
  for (let t = 0; t < index.length; t += 3) {
    // 翻领的两层面料共用中面，质量也按两层计。
    const layers = Math.max(index[t], index[t + 1], index[t + 2]) >= collarStart ? 2 : 1;
    const share = (cutArea(cut, t) * density * layers) / 3;
    for (let k = 0; k < 3; k++) mass[index[t + k]] += share;
  }
  for (const { button } of fasteners) mass[button] += BUTTON_MASS;
  return mass.map((m, i) => (pinned[i] ? 0 : 1 / m));
}

/** 离固定点沿布面这么远（米）以内的布，随固定点一起走，见 motion.wgsl 的 ride */
const RIDE_RANGE = 0.1;

/** 每点最近的固定点（序号），与随它走的比例：固定点自己为 1，到 RIDE_RANGE 处平滑降为 0 */
export function pinRiders({ pairs, length }: Edges, inverseMass: Float32Array): Uint32Array<ArrayBuffer> {
  const count = inverseMass.length;
  const near: { to: number; length: number }[][] = Array.from({ length: count }, () => []);
  length.forEach((l, e) => {
    const a = pairs[2 * e], b = pairs[2 * e + 1];
    near[a].push({ to: b, length: l });
    near[b].push({ to: a, length: l });
  });
  const distance = new Float64Array(count).fill(RIDE_RANGE), pin = new Uint32Array(count);
  const front: number[] = [];
  inverseMass.forEach((w, v) => {
    if (w > 0) return;
    distance[v] = 0;
    pin[v] = v;
    front.push(v);
  });
  // 范围只有几格，逐圈向外更新即可，距离变短的点重新排队
  for (let k = 0; k < front.length; k++) {
    const from = front[k];
    for (const { to, length } of near[from]) {
      const d = distance[from] + length;
      if (d >= distance[to]) continue;
      distance[to] = d;
      pin[to] = pin[from];
      front.push(to);
    }
  }
  const ids = new Uint32Array(count * 2), share = new Float32Array(ids.buffer);
  for (let v = 0; v < count; v++) {
    ids[2 * v] = pin[v];
    share[2 * v + 1] = 1 - MathUtils.smoothstep(distance[v], 0, RIDE_RANGE);
  }
  return ids;
}

/** 面料在布面内的刚度（牛 / 米）；受压时按经、纬向 */
export interface MembraneStiffness extends Weave {
  press: Record<'weft' | 'warp', number>;
}

/**
 * 各三角形的弹性单元（membrane.wgsl 的 Element）：由每片的局部纸样求形函数梯度，即使缝线共用空间顶点，两边的布纹也彼此独立。
 * 被皮带勒住的地方按收拢之前的宽度算
 */
export function membraneElements({ index, cut, gather, stiffness }: ClothPattern, { weft, warp, shear, press }: MembraneStiffness): Uint32Array<ArrayBuffer> {
  const elements = new Uint32Array((index.length / 3) * 16);
  const floats = new Float32Array(elements.buffer);
  const { uv } = cut;
  for (let t = 0, offset = 0; t < index.length; t += 3, offset += 16) {
    const corners = [cut.index[t], cut.index[t + 1], cut.index[t + 2]];
    const [a, b, c] = corners.map((v) => 2 * v);
    const width = corners.reduce((sum, v) => sum + gather[v], 0) / 3;
    const u1 = (uv[b] - uv[a]) * width, v1 = uv[b + 1] - uv[a + 1];
    const u2 = (uv[c] - uv[a]) * width, v2 = uv[c + 1] - uv[a + 1];
    const det = u1 * v2 - u2 * v1;
    if (Math.abs(det) < 1e-12) throw new Error(`纸样三角形 ${t / 3} 面积为零`);
    elements.set(index.subarray(t, t + 3), offset);
    floats[offset + 3] = Math.abs(det) / 2;
    floats.set([(v1 - v2) / det, v2 / det, -v1 / det, weft], offset + 4);
    floats.set([(u2 - u1) / det, -u2 / det, u1 / det, warp], offset + 8);
    floats.set([shear, 0, press.weft * stiffness[t / 3], press.warp * stiffness[t / 3]], offset + 12);
  }
  return elements;
}
