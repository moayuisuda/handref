import { Vector3 } from 'three';
import type { Cut } from './cut';
import { INFLUENCES, type SkinWeights } from '../torso/skinning';
import type { GarmentMesh } from './pattern';

/** 加密后的求解网格，布点在两张网格之间的换算 */
export interface Refinement {
  mesh: GarmentMesh;
  /** 领面的第一个布点，领面总排在最后 */
  collarStart: number;
  /** 粗网格的布形铺到细网格上，新的点在边的中点 */
  lift(x: Float32Array): Float32Array<ArrayBuffer>;
  /** 细网格的布形里取出粗网格原有的点 */
  lower(x: Float32Array): Float32Array<ArrayBuffer>;
}

/** 细网格的一个布点：原有的一点（两端相同），或一条边的中点 */
type Ends = [number, number];

/**
 * 每个三角形从各边中点一分为四。新网格正好铺在原来的布面上：原来没有穿插的布形，换到新网格上也没有。
 * mesh 为完整的求解网格（含里片、领面），outer 为其中衣身的版片，只有它们的轮廓要修圆；collarStart 起的布点属于领面。
 * 三角形的次序与 math/subdivide.ts 相同，显示曲面按它对上号
 */
export function refineGarment(mesh: GarmentMesh, outer: ReadonlySet<number>, collarStart: number): Refinement {
  const { cut, index, positions } = mesh;
  const count = positions.length / 3;
  const points: Ends[] = Array.from({ length: count }, (_, v) => [v, v]);
  const corners: Ends[] = Array.from(cut.vertex, (_, v) => [v, v]);
  const clothMid = midpoints(points), cutMid = midpoints(corners);
  const cutVertex = [...cut.vertex], fine: number[] = [];
  for (let t = 0; t < index.length; t += 3) {
    const [a, b, c] = cut.index.subarray(t, t + 3);
    const [ab, bc, ca] = ([[a, b], [b, c], [c, a]] as Ends[]).map(([p, q]) => {
      const m = cutMid(p, q);
      cutVertex[m] = clothMid(cut.vertex[p], cut.vertex[q]);
      return m;
    });
    fine.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
  }

  // 求解器按编号区分领面，新点要插到它前面：order 为新的排列，place 为各点排到哪里
  const leaf = (v: number) => Math.max(...points[v]) >= collarStart;
  const all = points.map((_, v) => v);
  const order = [...all.filter((v) => !leaf(v)), ...all.filter(leaf)];
  const place = new Uint32Array(order.length);
  order.forEach((v, k) => { place[v] = k; });
  const ends = order.map((v) => points[v]);

  const average = (data: Float32Array, dim: number, pairs: Ends[]) => {
    const out = new Float32Array(pairs.length * dim);
    pairs.forEach(([a, b], i) => { for (let d = 0; d < dim; d++) out[i * dim + d] = (data[a * dim + d] + data[b * dim + d]) / 2; });
    return out;
  };
  const both = (flag: Uint8Array) => Uint8Array.from(ends, ([a, b]) => flag[a] & flag[b]);
  const lift = (x: Float32Array) => average(x, 3, ends);
  const uv = average(cut.uv, 2, corners);
  for (const rim of rims(mesh, outer)) roundRim(rim, cut.uv, uv, cutMid);
  const overlapped = new Set(mesh.overlap);
  const faces = index.length / 3;
  return {
    collarStart: order.length - all.filter(leaf).length,
    lift,
    lower: (x) => {
      const out = new Float32Array(positions.length);
      for (let v = 0; v < count; v++) for (let d = 0; d < 3; d++) out[3 * v + d] = x[3 * place[v] + d];
      return out;
    },
    mesh: {
      ...mesh,
      ...skins(mesh, ends),
      cell: mesh.cell / 2,
      liningStart: mesh.liningStart && 4 * mesh.liningStart,
      index: Uint32Array.from(fine, (c) => place[cutVertex[c]]),
      cut: { vertex: Uint32Array.from(cutVertex, (v) => place[v]), index: Uint32Array.from(fine), uv },
      gather: average(mesh.gather, 1, corners),
      stiffness: Float32Array.from({ length: 4 * faces }, (_, t) => mesh.stiffness[t >> 2]),
      panel: Uint8Array.from({ length: 4 * faces }, (_, t) => mesh.panel[t >> 2]),
      folds: mesh.folds.flatMap(({ a, b, angle }) => {
        const m = place[clothMid(a, b)];
        return [{ a: place[a], b: m, angle }, { a: m, b: place[b], angle }];
      }),
      positions: lift(positions),
      anchors: roundAnchors(mesh, ends, lift(mesh.anchors)),
      // 负值为不限位，只有两端都限位时中点才限位
      leash: Float32Array.from(ends, ([a, b]) => (Math.min(mesh.leash[a], mesh.leash[b]) < 0 ? -1 : Math.max(mesh.leash[a], mesh.leash[b]))),
      clearance: average(mesh.clearance, 1, ends),
      pinned: both(mesh.pinned),
      cuff: both(mesh.cuff),
      overlap: Uint32Array.from(ends.flatMap(([a, b], v) => (overlapped.has(a) && overlapped.has(b) ? [v] : []))),
    },
  };
}

/** 每条边的中点编一个号，接在原有的点后面 */
function midpoints(points: Ends[]) {
  const count = points.length, ids = new Map<number, number>();
  return (a: number, b: number) => {
    const key = Math.min(a, b) * count + Math.max(a, b);
    let id = ids.get(key);
    if (id === undefined) {
      id = points.push([a, b]) - 1;
      ids.set(key, id);
    }
    return id;
  };
}

/** 一片裁片的轮廓：依次经过的裁片顶点，其中是尖角的 */
interface Rim {
  ring: number[];
  corners: ReadonlySet<number>;
}

/** 转角超过它的是裁片的尖角，不是弧线 */
const CORNER = Math.cos(Math.PI / 3);

/** 各片的轮廓。每片的裁片顶点排在一起，先是轮廓一圈（panelMesh.ts、flatCut.ts） */
function rims({ panel, cut, sheet }: GarmentMesh, outer: ReadonlySet<number>): Rim[] {
  const first: number[] = [];
  panel.forEach((p, t) => { for (let k = 3 * t; k < 3 * t + 3; k++) first[p] = Math.min(first[p] ?? Infinity, cut.index[k]); });
  return [...outer].map((p) => {
    const { points, runs } = sheet.outlines[p], n = points.length / 2;
    const ring = Array.from({ length: n }, (_, i) => first[p] + i);
    const corners = new Set(runs.map(({ start }) => start % n));
    const at = (i: number, d: number) => cut.uv[2 * ring[(i + n) % n] + d];
    for (let i = 0; i < n; i++) {
      const ax = at(i, 0) - at(i - 1, 0), ay = at(i, 1) - at(i - 1, 1), bx = at(i + 1, 0) - at(i, 0), by = at(i + 1, 1) - at(i, 1);
      if (ax * bx + ay * by < CORNER * Math.hypot(ax, ay) * Math.hypot(bx, by)) corners.add(i);
    }
    return { ring, corners };
  });
}

/** 轮廓上的新点落在裁片的弧线上，不落在弦的中点：沿每条线四点插值，靠近两端用三点 */
function roundRim({ ring, corners }: Rim, from: Cut['uv'], to: Cut['uv'], mid: (a: number, b: number) => number): void {
  const n = ring.length, at = (i: number, d: number) => from[2 * ring[(i + n) % n] + d];
  ring.forEach((v, i) => {
    const j = (i + 1) % n, m = mid(v, ring[j]), head = corners.has(i), tail = corners.has(j);
    for (let d = 0; d < 2; d++) {
      const [p, a, b, q] = [at(i - 1, d), at(i, d), at(i + 1, d), at(i + 2, d)];
      to[2 * m + d] = head && tail ? (a + b) / 2 : head ? (3 * a + 6 * b - q) / 8 : tail ? (6 * a + 3 * b - p) / 8 : (9 * (a + b) - p - q) / 16;
    }
  });
}

/** 固定在人台上的新点贴着人台的弧面：两端各按自己的切面弯过来，取曲线的中点 */
function roundAnchors({ positions, index, anchors, pinned }: GarmentMesh, ends: Ends[], out: Float32Array): Float32Array {
  const normal = Array.from({ length: positions.length / 3 }, () => new Vector3());
  const at = (data: Float32Array, v: number) => new Vector3().fromArray(data, 3 * v);
  for (let t = 0; t < index.length; t += 3) {
    const a = at(positions, index[t]), n = at(positions, index[t + 1]).sub(a).cross(at(positions, index[t + 2]).sub(a));
    for (let k = 0; k < 3; k++) normal[index[t + k]].add(n);
  }
  for (const n of normal) n.normalize();
  ends.forEach(([a, b], v) => {
    if (a === b || !pinned[a] || !pinned[b]) return;
    const edge = at(anchors, b).sub(at(anchors, a));
    at(out, v)
      .addScaledVector(normal[b], edge.dot(normal[b]) / 8)
      .addScaledVector(normal[a], -edge.dot(normal[a]) / 8)
      .toArray(out, 3 * v);
  });
  return out;
}

/** 中点的蒙皮取两端的平均，保留最大的几个 */
function skins({ joints, weights }: GarmentMesh, ends: Ends[]): SkinWeights {
  const out = { joints: new Uint16Array(ends.length * INFLUENCES), weights: new Float32Array(ends.length * INFLUENCES) };
  ends.forEach((pair, v) => {
    const total = new Map<number, number>();
    for (const end of pair) for (let k = end * INFLUENCES; k < (end + 1) * INFLUENCES; k++) {
      if (weights[k]) total.set(joints[k], (total.get(joints[k]) ?? 0) + weights[k]);
    }
    const kept = [...total].sort((p, q) => q[1] - p[1]).slice(0, INFLUENCES);
    const sum = kept.reduce((s, [, w]) => s + w, 0);
    kept.forEach(([joint, w], k) => {
      out.joints[v * INFLUENCES + k] = joint;
      out.weights[v * INFLUENCES + k] = w / sum;
    });
  });
  return out;
}
