import { Vector3 } from 'three';
import type { BodyShape } from '../torso/bodyShape';
import { PELVIS, limbName, torsoJoint } from '../torso/skeleton';
import { INFLUENCES } from '../torso/skinning';
import type { CutOutline } from './cut';
import { ramp } from './draft';
import type { BottomSpec, FlaredSpec, PleatedSpec } from './garments';
import { sew, triangulate, type PanelMesh, type Sewn } from './panelMesh';
import { SKIRT_STRETCH, SkirtDrape } from './skirtDrape';
import type { Hang } from './pattern';
import { draftWaistband, waistChart } from './waist';

/** 裙腰在人的左侧开口 */
export const OPENING = Math.PI / 2;

/**
 * 裙子：腰头扣在腰上，裙身只连着腰头，其余全靠自己垂下来。
 * 不像上衣、裤子那样贴着人台打版再展平：裙身的布比身体宽得多，直接在平面上裁好，再卷成绕腰一圈的锥面作为初始形状
 * （平面卷成锥面不拉伸布料），落下来之后褶子由模拟自己形成。
 */
export function buildSkirt(spec: Exclude<BottomSpec, { style: 'trousers' }>, body: BodyShape): Sewn & { hang: Hang; skirt: SkirtDrape } {
  const chart = waistChart(spec.waist, body);
  const { panel, ...band } = draftWaistband(spec.waist, chart, [-Math.PI, Math.PI].map((angle) => ({ node: 'B', angle })), { opening: OPENING, topstitch: true });
  const sewn = sew({ ...band, panels: [panel] }, spec.cell);
  const ring = new WaistRing(sewn.curves.get('waist-0')!.map((v) => sewn.points[v]));
  const skirt = spec.style === 'pleated'
    ? addPleats(spec, ring, sewn, body.pose.figure.rest[torsoJoint(limbName('knee', 'right'))].y)
    : addFlare(spec, ring, sewn);
  return { ...sewn, hang: hanging(sewn, ring), skirt };
}

/** 腰头下沿一圈：从后中起经人的右侧绕一圈，按弧长取点 */
class WaistRing {
  readonly length: number;
  private readonly along: number[] = [0];

  constructor(private readonly points: readonly Vector3[]) {
    for (let k = 1; k < points.length; k++) this.along.push(this.along[k - 1] + points[k].distanceTo(points[k - 1]));
    this.length = this.along[points.length - 1];
  }

  /** 绕一圈走了 share（0–1，可以超出）处的点 */
  at(share: number, out: Vector3): Vector3 {
    const target = (share - Math.floor(share)) * this.length;
    const k = Math.max(this.along.findIndex((s) => s > target), 1);
    return out.lerpVectors(this.points[k - 1], this.points[k], (target - this.along[k - 1]) / (this.along[k] - this.along[k - 1]));
  }

  /** 那里裙身朝外的水平方向：绕一圈均匀转过，裙身展开后处处是同一种锥面 */
  outward(share: number, out: Vector3): Vector3 {
    const angle = 2 * Math.PI * share - Math.PI;
    return out.set(Math.sin(angle), 0, Math.cos(angle));
  }
}

/** 锥面的剖面：沿布面往下 down（米）处，离腰头下沿往外、往下各多远 */
type Profile = (down: number) => { out: number; drop: number };
const cone = (flare: number): Profile => (down) => ({ out: down * Math.sin(flare), drop: down * Math.cos(flare) });

/** 左右侧缝把圆裙分成前后两片 */
const GORES = 2;

/**
 * 圆裙：平面上是内半径 r、夹角 sweep 的扇形，内弧正好绕腰一圈；卷起来是一个锥面，张角由 sin(flare) = sweep / 2π 得到。
 * 上沿直接缝在腰头下沿的顶点上
 */
function addFlare({ length, sweep, cell }: FlaredSpec, ring: WaistRing, sewn: Sewn): SkirtDrape {
  const skirt = new SkirtDrape(ring, length);
  const inner = skirt.waistLength / sweep, profile = cone(Math.asin(sweep / (2 * Math.PI)));
  const top = sewn.curves.get('waist-0')!;
  const { points } = sewn;
  const place = (share: number, down: number) => points.push(skirt.point(points.length, share, profile(down), 0)) - 1;
  const rows = Math.round(length / cell);
  const seam = (share: number, from: number) => [from, ...Array.from({ length: rows }, (_, k) => place(share, (length * (k + 1)) / rows))];
  // 侧缝在腰头下沿的 1/4、3/4 处（从后中起）
  const starts = Array.from({ length: GORES }, (_, g) => Math.round((top.length - 1) * ((g + 0.5) / GORES)));
  const shareOf = (k: number) => k / (top.length - 1);
  const seams = starts.map((k) => seam(shareOf(k), top[k]));
  for (let g = 0; g < GORES; g++) {
    const from = starts[g], to = starts[(g + 1) % GORES] + (g + 1 === GORES ? top.length - 1 : 0);
    const [s0, s1] = [shareOf(from), shareOf(to)];
    const middle = (s0 + s1) / 2;
    /** 扇形的平面坐标：中线竖直，裙摆在下；share 增加的方向为 +u */
    const flat = (share: number, down: number): [number, number] => {
      const angle = (share - middle) * sweep, r = inner + down;
      return [Math.sin(angle) * r, -Math.cos(angle) * r];
    };
    const upper = Array.from({ length: to - from + 1 }, (_, i) => top[(from + i) % (top.length - 1)]);
    const hemCount = Math.round(((inner + length) * sweep * (s1 - s0)) / cell);
    const hemShare = (k: number) => s0 + ((s1 - s0) * k) / hemCount;
    const outline: { v: number; at: [number, number] }[] = [];
    const runs: CutOutline['runs'] = [];
    const side = (stitched: boolean, line: { v: number; at: [number, number] }[]) => {
      runs.push({ start: outline.length, segments: line.length - 1, stitched, lapped: false, fold: false });
      outline.push(...line.slice(0, -1));
    };
    const onSeam = (share: number, line: number[]) => line.map((v, k) => ({ v, at: flat(share, (length * k) / rows) }));
    // 逆时针：左侧缝往下，裙摆往右，右侧缝往上，腰线往左
    side(false, onSeam(s0, seams[g]));
    side(true, Array.from({ length: hemCount + 1 }, (_, k) => ({ v: k === 0 ? seams[g][rows] : k === hemCount ? seams[(g + 1) % GORES][rows] : place(hemShare(k), length), at: flat(hemShare(k), length) })));
    side(false, onSeam(s1, seams[(g + 1) % GORES]).reverse());
    side(false, upper.map((v, i) => ({ v, at: flat(shareOf(from + i), 0) })).reverse());
    const fine = triangulate(outline.flatMap(({ at }) => at), cell, `skirt-${g}`);
    const vertices = outline.map(({ v }) => v);
    for (let i = vertices.length * 2; i < fine.uv.length; i += 2) {
      const r = Math.hypot(fine.uv[i], fine.uv[i + 1]);
      vertices.push(place(middle + Math.atan2(fine.uv[i], -fine.uv[i + 1]) / sweep, r - inner));
    }
    sewn.panels.push(plainPanel(vertices, fine.triangles, Float32Array.from(fine.uv), { points: Float32Array.from(outline.flatMap(({ at }) => at)), runs, quilt: null, holes: null, marks: [] }));
  }
  return skirt;
}

/** 每个褶的网格：露在外面连同压在下面的一层（顺着走）、折回来的一层各分几格 */
const DENSE_CELLS = { forward: 5, back: 3 };
const SKIRT_CELLS = { forward: 4, back: 2 };
/** 叠在一起的几层布，从最里到最外的距离（米）：上沿缝在腰头里压得薄，往下 STACK_DEPTH 以内松开 */
const PLEAT_STACK = [0.005, 0.014];
const STACK_DEPTH = 0.05;
/** 裙身的上沿紧接在腰头下面，留这么宽的一条缝（米）：各层布都不碰到腰头 */
const WAIST_GAP = 0.0015;

/**
 * 百褶裙：一整幅长方形的布，每个褶是两道折痕：顺着走一段，折回来压在自己下面，再折向前接着走下一个褶。
 * 裙身往下撑开，露在外面的一段越来越宽、压在下面的越来越窄，折痕因此略微倾斜，布仍是平的
 */
function addPleats({ waist, length, pleats, pitch, yoke, flare, crease, cell }: PleatedSpec, ring: WaistRing, sewn: Sewn, knee: number): SkirtDrape {
  const { points, panels, folds, pinned } = sewn;
  // 腰头压住的几层布间距很小，保留密网格。散开后沿折痕方向的格长取横向平均格宽。
  const top = Math.ceil(STACK_DEPTH / cell), depth = top * cell;
  const rows = top + Math.ceil((length - depth) * (SKIRT_CELLS.forward + SKIRT_CELLS.back) / pitch);
  /** 腰到胯撑开得快，胯以下慢 */
  const profile: Profile = (down) => {
    const upper = cone(yoke.flare)(Math.min(down, yoke.depth)), lower = cone(flare)(Math.max(down - yoke.depth, 0));
    return { out: upper.out + lower.out, drop: WAIST_GAP + upper.drop + lower.drop };
  };
  const skirt = new SkirtDrape(ring, length, { hip: profile(yoke.depth), hem: profile(length), stack: PLEAT_STACK[1] });
  const kneeDrop = waist.top - waist.width - knee;
  const vertices: number[] = [], uv: number[] = [], triangles: number[] = [];
  const lines: { start: number; cells: number; forward: number }[] = [];
  for (let row = 0; row <= rows; row++) {
    const d = row <= top ? row * cell : depth + (length - depth) * (row - top) / (rows - top);
    const at = profile(d);
    // 过膝的部分坐跪时会堆在脚边，横向恢复密网格，减少脚穿过褶底。
    const { forward, back } = row <= top || at.drop >= kneeDrop ? DENSE_CELLS : SKIRT_CELLS;
    const cells = forward + back, columns = cells * pleats;
    const start = vertices.length;
    lines.push({ start, cells, forward });
    const girth = skirt.waistLength + 2 * Math.PI * at.out;
    const stack = PLEAT_STACK[0] + (PLEAT_STACK[1] - PLEAT_STACK[0]) * ramp(d, 0, STACK_DEPTH);
    const shown = girth / pleats, hidden = (pitch - shown) / 2;
    for (let column = 0; column <= columns; column++) {
      const k = Math.floor(column / cells), c = column - k * cells;
      const onward = c <= forward;
      // 布上走了多远，与此时在一圈上的位置、离里层多远
      const walked = onward ? ((shown + hidden) * c) / forward : shown + hidden + (hidden * (c - forward)) / back;
      const along = onward ? walked : 2 * (shown + hidden) - walked;
      const lift = stack * (onward ? c / forward : (cells - c) / back);
      uv.push(k * pitch + walked, -d);
      // 最后一列就是第一列：后中的缝
      if (column === columns) vertices.push(vertices[start]);
      else vertices.push(points.push(skirt.point(points.length, (k * shown + along) / girth, at, lift)) - 1);
      if (row === 0) pinned.add(vertices[vertices.length - 1]);
    }
  }
  // 折面和褶底分别连接，疏密过渡处只在面内收掉一列，折痕始终从腰头连到裙摆。
  for (let row = 0; row < rows; row++) {
    const upper = lines[row], lower = lines[row + 1];
    for (let k = 0; k < pleats; k++) {
      const a = upper.start + k * upper.cells, b = lower.start + k * lower.cells;
      const outerA = a + upper.forward, outerB = b + lower.forward;
      folds.push({ a: vertices[outerA], b: vertices[outerB], angle: crease }, { a: vertices[a], b: vertices[b], angle: -crease });
      if (upper.cells === lower.cells) {
        for (let j = 0; j < upper.cells; j++) {
          const u = a + j, v = b + j;
          // 相邻列的对角线反向，同一列沿褶线保持一致。逐行翻转会使折痕顶点交替连接 4、8 条边，受力后形成等距凸点。
          if (j % 2) triangles.push(u, v, v + 1, u, v + 1, u + 1);
          else triangles.push(u, v, u + 1, u + 1, v, v + 1);
        }
      } else {
        bridge(a, outerA, b, outerB);
        bridge(outerA, a + upper.cells, outerB, b + lower.cells);
      }
    }
  }
  // 两行的采样密度不同时，按各段中点在折面内的相对位置依次推进。
  function bridge(a: number, endA: number, b: number, endB: number): void {
    let i = a, j = b;
    while (i < endA || j < endB) {
      const nextA = (i - a + 0.5) / (endA - a);
      const nextB = (j - b + 0.5) / (endB - b);
      if (nextA < nextB) {
        triangles.push(i, j, i + 1);
        i++;
      } else {
        triangles.push(i, j, j + 1);
        j++;
      }
    }
  }
  const edge = (count: number, at: (k: number) => number) => Array.from({ length: count }, (_, k) => at(k));
  const sides = [
    edge(rows, (r) => lines[r].start),
    edge(lines[rows].cells * pleats, (c) => lines[rows].start + c),
    edge(rows, (r) => lines[rows - r].start + lines[rows - r].cells * pleats),
    edge(lines[0].cells * pleats, (c) => lines[0].cells * pleats - c),
  ];
  const outline: CutOutline = { points: Float32Array.from(sides.flat().flatMap((v) => [uv[v * 2], uv[v * 2 + 1]])), runs: [], quilt: null, holes: null, marks: [] };
  let start = 0;
  sides.forEach((side, i) => {
    outline.runs.push({ start, segments: side.length, stitched: i === 1, lapped: false, fold: i % 2 === 0 });
    start += side.length;
  });
  panels.push(plainPanel(vertices, triangles, Float32Array.from(uv), outline));
  return skirt;
}

const plainPanel = (vertices: number[], triangles: number[], uv: Float32Array, outline: CutOutline): PanelMesh => ({
  buttonRows: [],
  vertices,
  triangles,
  uv,
  gather: vertices.map(() => 1),
  stiffness: vertices.map(() => 1),
  outline,
});

/** 裙身各点吊在腰上离它最近的一点：离那里不会比沿布量的距离更远；没有后挡，两条腿之间、外面都可以去 */
function hanging({ points, panels, pinned }: Sewn, ring: WaistRing): Hang {
  const n = points.length;
  const anchors = new Float32Array(n * 3), leash = new Float32Array(n);
  const joints = new Uint16Array(n * INFLUENCES).fill(PELVIS), weights = new Float32Array(n * INFLUENCES);
  const p = new Vector3();
  const [, ...body] = panels;
  points.forEach((at, v) => {
    weights[v * INFLUENCES] = 1;
    at.toArray(anchors, v * 3);
  });
  for (const { vertices } of body) {
    for (const v of vertices) {
      if (pinned.has(v)) continue;
      const share = (Math.atan2(points[v].x, points[v].z) + Math.PI) / (2 * Math.PI);
      ring.at(share, p).toArray(anchors, v * 3);
      leash[v] = p.distanceTo(points[v]) * (1 + SKIRT_STRETCH);
    }
  }
  return { joints, weights, anchors, leash, clearance: new Float32Array(n).fill(Infinity) };
}
