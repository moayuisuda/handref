import type { Placket } from './placket';
import { Vector3 } from 'three';
import { constrainEdges, delaunay } from '../math/delaunay';
import type { CutOutline } from './cut';
import type { Draft, DraftCurve, DraftPanel, Paper } from './draft';

/** 版片的网格：轮廓线按边长取点，内部均匀铺满三角形，展平成裁片 */

/** 版片展平的迭代次数 */
const FLATTEN_ITERATIONS = 400;
const FLATTEN_STEP = 0.5;
/** 粗剖（参数平面）的格点间距与网格边长之比：参数平面在肩上压缩得多，格点要密一些才能跟上曲面 */
const COARSE = 0.6;

/** 一条熨出的折痕上的一段边（布料顶点 a、b），不受力时两侧的夹角离展平有多远（弧度）：正的向衣服外面凸出，负的向里凹 */
export interface Fold {
  a: number;
  b: number;
  angle: number;
}

/** 缝在一起的各片：布料顶点的位置、各片的网格、折痕，与固定在人台上的、袖头上的顶点 */
export interface Sewn {
  points: Vector3[];
  /** 各条线上的顶点，首尾为节点 */
  curves: ReadonlyMap<string, readonly number[]>;
  panels: PanelMesh[];
  folds: Fold[];
  pinned: Set<number>;
  cuff: Set<number>;
}

/** 按打版画出的线与版片裁片、缝合：每条线按边长 h 等距取点，相邻两片共用 */
export function sew({ nodes, curves, panels, paper }: Pick<Draft, 'nodes' | 'curves' | 'panels' | 'paper'>, h: number): Sewn {
  const points: Vector3[] = [];
  const nodeIds = new Map<string, number>();
  for (const [name, p] of nodes) {
    nodeIds.set(name, points.length);
    points.push(p.clone());
  }
  const ids = new Map<string, number[]>();
  const folds: Fold[] = [];
  for (const [name, curve] of curves) {
    const line = sampleCurve(curve, nodeIds, points, h);
    ids.set(name, line);
    const { fold, chart } = curve;
    const at = (v: number) => chart.coords(points[v])[1];
    if (fold) for (let k = 1; k < line.length; k++) folds.push({ a: line[k - 1], b: line[k], angle: fold((at(line[k - 1]) + at(line[k])) / 2) });
  }
  const lengths = new Map<string, number[]>();
  const distance = (name: string) => {
    if (!lengths.has(name)) {
      const line = ids.get(name)!;
      const arc = [0];
      for (let i = 1; i < line.length; i++) arc.push(arc[i - 1] + points[line[i]].distanceTo(points[line[i - 1]]));
      lengths.set(name, arc);
    }
    return lengths.get(name)!;
  };
  const pieces = paper?.((name) => distance(name).at(-1)!);
  const meshes = panels.map((panel) => {
    const piece = pieces?.get(panel.name);
    const boundary = piece && paperOutline(piece, panel, distance);
    return meshPanel(panel, curves, ids, points, h, boundary);
  });
  const marked = (key: 'pinned' | 'cuff') => new Set(meshes.flatMap(({ vertices }, i) => (panels[i][key] ? vertices : [])));
  return { points, curves: ids, panels: meshes, folds, pinned: marked('pinned'), cuff: marked('cuff') };
}

/**
 * 一条线按边长 h 等距取点（沿曲面的长度），返回各点的编号（首尾为节点）。
 * 先把参数点映射到曲面上量出长度，再在参数上插值、映射回曲面，点都在曲面上
 */
function sampleCurve(curve: DraftCurve, nodeIds: Map<string, number>, points: Vector3[], h: number): number[] {
  const { chart, path } = curve;
  const dense = path.map(([a, b]) => chart.point(a, b, new Vector3()));
  dense[0].copy(points[nodeIds.get(curve.from)!]);
  dense[dense.length - 1].copy(points[nodeIds.get(curve.to)!]);
  const cumulative = [0];
  for (let k = 1; k < dense.length; k++) cumulative.push(cumulative[k - 1] + dense[k].distanceTo(dense[k - 1]));
  const length = cumulative[cumulative.length - 1];
  const closed = curve.from === curve.to;
  const segments = Math.max(closed ? 3 : 1, Math.round(length / h));
  const ids = [nodeIds.get(curve.from)!];
  let j = 0;
  for (let k = 1; k < segments; k++) {
    const target = (length * k) / segments;
    while (cumulative[j + 1] < target) j++;
    const w = (target - cumulative[j]) / (cumulative[j + 1] - cumulative[j]);
    const a = path[j][0] + (path[j + 1][0] - path[j][0]) * w;
    const b = path[j][1] + (path[j + 1][1] - path[j][1]) * w;
    ids.push(points.length);
    points.push(chart.point(a, b, new Vector3()));
  }
  ids.push(nodeIds.get(curve.to)!);
  return ids;
}

/** 一片版片的网格：顶点（布料顶点的编号，先是轮廓一圈）、三角形（这一片内的编号，每三个一组）、各顶点在裁片上的坐标与裁片的轮廓 */
export interface PanelMesh extends Placket {
  triangles: number[];
  uv: Float32Array;
  /** 各顶点处的布横向收拢的倍数 */
  gather: number[];
  /** 各顶点处的抗弯刚度倍数 */
  stiffness: number[];
  outline: CutOutline;
}

/** 面布和里片参与求解的共同数据。里片不绘制轮廓和明线。 */
export type ClothPanel = Pick<PanelMesh, 'vertices' | 'triangles' | 'uv' | 'gather' | 'stiffness'>;

/** 一条缝的两边采用相同的弧长分数，省道和袖底缝在纸上有两条边，在空间里只有一条。 */
function paperOutline(piece: Paper, panel: DraftPanel, distance: (name: string) => number[]) {
  const boundary: number[] = [];
  for (const { curve, reverse } of panel.outline) {
    const arc = distance(curve);
    const last = arc.length - 1;
    for (let i = 0; i < last; i++) boundary.push(...piece[curve](arc[reverse ? last - i : i] / arc[last], reverse));
  }
  return boundary;
}

/** 平裁直接在纸样上剖分，立裁先按穿衣曲面粗剖展平。两者共用边界、排料和缝合。 */
function meshPanel(panel: DraftPanel, curves: Map<string, DraftCurve>, curveIds: Map<string, number[]>, points: Vector3[], h: number, paper?: number[]): PanelMesh {
  const { chart, name } = panel;
  const { ring, runs } = outlineRing(panel, curves, curveIds);
  const m = ring.length;
  const outline = ring.map((v) => points[v]);
  const params: number[] = [];
  for (const p of outline) {
    let [a, b] = chart.coords(p);
    if (params.length) a = unwrap(a, params[params.length - 2]);
    params.push(a, b);
  }
  let min = Infinity, max = -Infinity;
  for (let i = 0; i < params.length; i += 2) [min, max] = [Math.min(min, params[i]), Math.max(max, params[i])];
  const center = (min + max) / 2;

  const drape = paper ? null : flattenSurface(panel, outline, center, params, h);
  const boundary = drape ? Array.from(drape.cut.subarray(0, m * 2)) : paper!;
  const inside: Vector3[] = [];
  const buttonRows: Placket['buttonRows'] = [];
  let fine: Triangulation;
  if (name === 'placket-L' || name === 'placket-R') {
    const minus = curveIds.get(name === 'placket-R' ? 'front-edge-R' : 'free-L')!;
    const plus = curveIds.get(name === 'placket-L' ? 'front-edge-L' : 'free-R')!;
    const row = (i: number, center: number) => buttonRows.push({ center, minus: minus[i], plus: plus[i] });
    row(0, curveIds.get(`hem-${name}`)![1]);
    for (let i = 1; i < minus.length - 1; i++) {
      const l = ring.indexOf(minus[i]), r = ring.indexOf(plus[i]);
      boundary.push((boundary[2 * l] + boundary[2 * r]) / 2, (boundary[2 * l + 1] + boundary[2 * r + 1]) / 2);
      row(i, points.length + inside.length);
      inside.push(chart.point(0, params[2 * l + 1], new Vector3()));
    }
    row(minus.length - 1, curveIds.get(name === 'placket-L' ? 'tab-L' : 'tab-R')![0]);
    fine = triangulatePoints(boundary, m, name);
  } else {
    fine = triangulate(boundary, h, name, runs.find((run) => run.fold));
    if (!drape) placePattern(fine, params);
    for (let i = m * 2; i < fine.uv.length; i += 2) {
      const [a, b] = drape
        ? interpolate(drape.triangles, drape.cut, params, fine.uv[i], fine.uv[i + 1])
        : [params[i], params[i + 1]];
      inside.push(chart.point(a, b, new Vector3()));
    }
  }
  const vertices = [...ring, ...inside.map((_, i) => points.length + i)];
  points.push(...inside);
  const plane = Float32Array.from(paper ? fine.uv : flatten(fine, [...outline, ...inside]));
  const { shift, gather, stiffness } = panel;
  const at = vertices.map((v) => chart.coords(points[v]));
  // 裁片的 u、v 轴与坐标图的 a、b 轴同向（展平从参数平面出发，不整体旋转）
  if (shift) at.forEach(([a, b], i) => {
    const [du, dv] = shift(a, b, points[vertices[i]]);
    plane[i * 2] += du;
    plane[i * 2 + 1] += dv;
  });
  // 布面上的线：参数平面里的位置按重心坐标换算到裁片上
  // 绕腰一整圈时，后中缝两侧共用空间顶点，却分别位于 −π 与 π。
  // 保留沿轮廓连续展开的角度，避免插值三角形跨过整幅裁片。
  const chartPlane = Float64Array.from(at.flatMap(([a, b], i) => [i < m ? params[2 * i] : unwrap(a, center), b]));
  const marks = panel.marks.map(({ path, ...mark }) => ({ ...mark, points: Float32Array.from(path.flatMap(([a, b]) => interpolate(fine.triangles, chartPlane, plane, unwrap(a, center), b))) }));
  return { vertices, buttonRows, triangles: fine.triangles, uv: plane, gather: at.map(([, b]) => gather?.(b) ?? 1), stiffness: at.map(([a, b], i) => stiffness?.(a, b, points[vertices[i]]) ?? 1), outline: { points: plane.slice(0, m * 2), runs, quilt: panel.quilted ? 0 : null, holes: null, marks } };
}

/** 版片轮廓一圈的顶点（布料顶点的编号）：各条线首尾相接，记下每条线占哪一段 */
function outlineRing(panel: DraftPanel, curves: Map<string, DraftCurve>, curveIds: Map<string, number[]>): { ring: number[]; runs: CutOutline['runs'] } {
  const ring: number[] = [];
  const runs: CutOutline['runs'] = [];
  for (const { curve, reverse } of panel.outline) {
    const ids = reverse ? [...curveIds.get(curve)!].reverse() : curveIds.get(curve)!;
    const last = ring.pop();
    if (last !== undefined && last !== ids[0]) throw new Error(`版片 ${panel.name}：${curve} 与前一条线不相接`);
    const { stitch, lapped, fold, dart } = curves.get(curve)!;
    runs.push({ start: ring.length, segments: ids.length - 1, stitched: stitch === panel.name, lapped, fold: fold !== null, dart });
    ring.push(...ids);
  }
  if (ring.pop() !== ring[0]) throw new Error(`版片 ${panel.name}：轮廓不闭合`);
  return { ring, runs };
}

/** 平面三角剖分：各点的平面坐标（先是轮廓一圈）与三角形 */
export interface Triangulation {
  uv: number[];
  triangles: number[];
}

/** 平面里的轮廓（逆时针或顺时针的闭合折线）铺满边长约 h 的三角形：内部按裁片布点，做约束 Delaunay 剖分，去掉轮廓外的三角形 */
export function triangulate(outline: number[], h: number, name: string, crease?: CutOutline['runs'][number]): Triangulation {
  const m = outline.length / 2;
  const uv = [...outline];
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < m; i++) {
    minU = Math.min(minU, uv[i * 2]);
    maxU = Math.max(maxU, uv[i * 2]);
    minV = Math.min(minV, uv[i * 2 + 1]);
    maxV = Math.max(maxV, uv[i * 2 + 1]);
  }
  const add = (u: number, v: number) => {
    if (insidePolygon(uv, m, u, v) && !nearOutline(uv, m, u, v, h)) uv.push(u, v);
  };
  const spacing = (h * Math.sqrt(3)) / 2;
  if (crease) {
    // 直丝折痕本身占一列，两侧按这列的采样间距错开半格。
    // 用近等边三角形，避免方格剖分的长对角边牵着布面来回转折。
    const u = uv[2 * crease.start], v = uv[2 * crease.start + 1];
    const end = (crease.start + crease.segments) % m;
    const step = Math.abs(uv[2 * end + 1] - v) / crease.segments;
    if (uv[2 * end] !== u || !step) throw new Error(`版片 ${name}：折痕须沿直丝`);
    for (let col = Math.ceil((minU - u) / spacing); u + col * spacing < maxU; col++) {
      const offset = v + (Math.abs(col) % 2) * step / 2;
      const first = Math.ceil((minV - offset) / step);
      for (let j = first; offset + j * step < maxV; j++) add(u + col * spacing, offset + j * step);
    }
  } else {
    for (let k = 0, v = minV + spacing / 2; v < maxV; k++, v += spacing) {
      for (let u = minU + ((k % 2) * h) / 2; u < maxU; u += h) add(u, v);
    }
  }
  return triangulatePoints(uv, m, name);
}

/** 前 m 个点为外边界，最后 hole 个点为凸孔的边界，中间为内部采样点。 */
export function triangulatePoints(uv: number[], m: number, name: string, hole = 0): Triangulation {
  const edges = Array.from({ length: m }, (_, i): [number, number] => [i, (i + 1) % m]);
  const rim = uv.length / 2 - hole;
  for (let i = 0; i < hole; i++) edges.push([rim + i, rim + (i + 1) % hole]);
  const all = constrainEdges(uv, delaunay(uv), edges);
  const triangles: number[] = [];
  for (let t = 0; t < all.length; t += 3) {
    const [i, j, k] = [all[t], all[t + 1], all[t + 2]];
    if (i >= rim && j >= rim && k >= rim) continue;
    const u = (uv[i * 2] + uv[j * 2] + uv[k * 2]) / 3, v = (uv[i * 2 + 1] + uv[j * 2 + 1] + uv[k * 2 + 1]) / 3;
    if (insidePolygon(uv, m, u, v)) triangles.push(i, j, k);
  }
  if (new Set(triangles).size !== uv.length / 2) throw new Error(`版片 ${name}：有顶点不在任何三角形里`);
  return { uv, triangles };
}

/** 平面上的点绑定到所在三角形，返回三个顶点和对应的重心权重。边界外的点沿最近的面外推。 */
export function bindPoint(triangles: number[], plane: ArrayLike<number>, u: number, v: number) {
  let best = -Infinity;
  let hit: { a: number; b: number; c: number; wa: number; wb: number; wc: number } | undefined;
  for (let t = 0; t < triangles.length; t += 3) {
    const [i, j, k] = [triangles[t] * 2, triangles[t + 1] * 2, triangles[t + 2] * 2];
    const x1 = plane[j] - plane[i], y1 = plane[j + 1] - plane[i + 1];
    const x2 = plane[k] - plane[i], y2 = plane[k + 1] - plane[i + 1];
    const det = x1 * y2 - y1 * x2;
    const wj = ((u - plane[i]) * y2 - (v - plane[i + 1]) * x2) / det;
    const wk = (x1 * (v - plane[i + 1]) - y1 * (u - plane[i])) / det;
    const wi = 1 - wj - wk;
    const inside = Math.min(wi, wj, wk);
    if (inside <= best) continue;
    best = inside;
    hit = { a: i / 2, b: j / 2, c: k / 2, wa: wi, wb: wj, wc: wk };
    if (inside >= 0) break;
  }
  if (!hit) throw new Error('无法在空裁片上定位');
  return hit;
}

function interpolate(triangles: number[], plane: Float64Array, params: ArrayLike<number>, u: number, v: number): [number, number] {
  const { a, b, c, wa, wb, wc } = bindPoint(triangles, plane, u, v);
  const at = (k: number) => wa * params[2 * a + k] + wb * params[2 * b + k] + wc * params[2 * c + k];
  return [at(0), at(1)];
}

/** 轮廓（uv 的前 m 个点，闭合折线）是否包含点 (u, v)：奇偶规则 */
function insidePolygon(uv: number[], m: number, u: number, v: number): boolean {
  let inside = false;
  for (let i = 0, j = m - 1; i < m; j = i++) {
    const ui = uv[i * 2], vi = uv[i * 2 + 1], uj = uv[j * 2], vj = uv[j * 2 + 1];
    if (vi > v !== vj > v && u < ((uj - ui) * (v - vi)) / (vj - vi) + ui) inside = !inside;
  }
  return inside;
}

/**
 * 格点是否离轮廓太近：落在某一段的直径圆（放大 1.2 倍）里，或离轮廓不到 0.55 个边长。
 * 直径圆里没有别的点，这一段就一定是 Delaunay 剖分的边
 */
function nearOutline(uv: number[], m: number, u: number, v: number, h: number): boolean {
  for (let i = 0; i < m; i++) {
    const j = (i + 1) % m;
    const ax = uv[i * 2], ay = uv[i * 2 + 1], bx = uv[j * 2], by = uv[j * 2 + 1];
    const ex = bx - ax, ey = by - ay;
    const length2 = ex * ex + ey * ey;
    const mx = (ax + bx) / 2 - u, my = (ay + by) / 2 - v;
    if (mx * mx + my * my < 0.36 * length2) return true;
    const t = Math.min(Math.max(((u - ax) * ex + (v - ay) * ey) / length2, 0), 1);
    const dx = ax + ex * t - u, dy = ay + ey * t - v;
    if (dx * dx + dy * dy < 0.3 * h * h) return true;
  }
  return false;
}

/** 角度 a 展开到离 reference 最近的同余值 */
function unwrap(a: number, reference: number): number {
  return a + 2 * Math.PI * Math.round((reference - a) / (2 * Math.PI));
}

/**
 * 版片展平（尽可能刚性，ARAP）：每个三角形在平面上的目标是它在曲面上的原样（三边长度不变），只允许旋转。
 * 逐个三角形求最合适的旋转，把三个顶点移过去，反复迭代；旋转不会把三角形翻面，从拉伸很多的参数平面出发也不会折叠。
 * 曲面弯成双曲（胸、肩）处平面上不可能处处等长，展平后的裁片在那里略松或略紧，缝起来自然有吃势与余量
 */
export function flatten({ uv, triangles }: Triangulation, surface: Vector3[]): Float64Array {
  const plane = Float64Array.from(uv);
  // 各三角形的原样：以重心为原点的平面坐标（第一条边沿 x 轴，逆时针）
  const shape = new Float64Array(triangles.length * 2);
  const ab = new Vector3(), ac = new Vector3();
  for (let t = 0; t < triangles.length; t += 3) {
    ab.subVectors(surface[triangles[t + 1]], surface[triangles[t]]);
    ac.subVectors(surface[triangles[t + 2]], surface[triangles[t]]);
    const length = ab.length();
    const x = ab.dot(ac) / length;
    const y = ab.cross(ac).length() / length;
    const cx = (length + x) / 3, cy = y / 3;
    shape.set([-cx, -cy, length - cx, -cy, x - cx, y - cy], t * 2);
  }
  // 几百万次的热循环：不分配临时数组
  const corners = Uint32Array.from(triangles, (v) => v * 2);
  for (let iteration = 0; iteration < FLATTEN_ITERATIONS; iteration++) {
    for (let t = 0; t < corners.length; t += 3) {
      const i = corners[t], j = corners[t + 1], k = corners[t + 2];
      const cx = (plane[i] + plane[j] + plane[k]) / 3, cy = (plane[i + 1] + plane[j + 1] + plane[k + 1]) / 3;
      // 最合适的旋转：Σ 原样 × 现状 的点积与叉积
      let dot = 0, cross = 0;
      for (let c = t; c < t + 3; c++) {
        const sx = shape[c * 2], sy = shape[c * 2 + 1];
        const px = plane[corners[c]] - cx, py = plane[corners[c] + 1] - cy;
        dot += sx * px + sy * py;
        cross += sx * py - sy * px;
      }
      const length = Math.sqrt(dot * dot + cross * cross);
      const cos = dot / length, sin = cross / length;
      for (let c = t; c < t + 3; c++) {
        const sx = shape[c * 2], sy = shape[c * 2 + 1], v = corners[c];
        plane[v] += (cx + cos * sx - sin * sy - plane[v]) * FLATTEN_STEP;
        plane[v + 1] += (cy + sin * sx + cos * sy - plane[v + 1]) * FLATTEN_STEP;
      }
    }
  }
  return plane;
}

function flattenSurface({ chart, name }: DraftPanel, outline: Vector3[], center: number, params: number[], h: number) {
  const m = outline.length;
  // 第一遍：参数平面
  const uv: number[] = [];
  for (let i = 0; i < params.length; i += 2) uv.push((params[i] - center) * chart.radius(params[i + 1]), params[i + 1]);
  const coarse = triangulate(uv, h * COARSE, name);
  const surface = [...outline];
  for (let i = m * 2; i < coarse.uv.length; i += 2) {
    const a = center + coarse.uv[i] / chart.radius(coarse.uv[i + 1]), b = coarse.uv[i + 1];
    params.push(a, b);
    surface.push(chart.point(a, b, new Vector3()));
  }
  const cut = flatten(coarse, surface);

  return { triangles: coarse.triangles, cut };
}

/**
 * 给平裁片安排穿衣初态。固定缝线，用余切权重调和插值出内部点的人台坐标。
 * 只改变空间位置，纸样坐标始终保留原值，胸部的曲面不会烘进布料静止形状。
 */
function placePattern({ triangles, uv }: Triangulation, params: number[]) {
  const first = params.length / 2;
  const neighbors = Array.from({ length: uv.length / 2 - first }, () => new Map<number, number>());
  for (let t = 0; t < triangles.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = triangles[t + k], b = triangles[t + (k + 1) % 3], c = triangles[t + (k + 2) % 3];
      const ux = uv[2 * a] - uv[2 * c], uy = uv[2 * a + 1] - uv[2 * c + 1];
      const vx = uv[2 * b] - uv[2 * c], vy = uv[2 * b + 1] - uv[2 * c + 1];
      const cot = (ux * vx + uy * vy) / Math.abs(ux * vy - uy * vx);
      if (a >= first) neighbors[a - first].set(b, (neighbors[a - first].get(b) ?? 0) + cot);
      if (b >= first) neighbors[b - first].set(a, (neighbors[b - first].get(a) ?? 0) + cot);
    }
  }
  const weights = neighbors.map((row) => {
    const sum = [...row.values()].reduce((a, b) => a + b, 0);
    return [...row].map(([i, w]) => ({ offset: i * 2, weight: w / sum }));
  });
  for (let i = 0; i < weights.length; i++) params.push(params[0], params[1]);
  for (let pass = 0; pass < 200; pass++) {
    let error = 0;
    for (let j = 0; j < weights.length; j++) {
      let a = 0, b = 0;
      for (const { offset, weight } of weights[j]) {
        a += params[offset] * weight;
        b += params[offset + 1] * weight;
      }
      const i = 2 * (first + j);
      const da = a - params[i], db = b - params[i + 1];
      params[i] += 1.65 * da;
      params[i + 1] += 1.65 * db;
      error = Math.max(error, Math.abs(da), Math.abs(db));
    }
    if (error < 1e-7) break;
  }
}
