import type { CutOutline } from '../garment/cut';
import { bindPoint } from '../garment/panelMesh';
import { buildGarment, patternId, type GarmentMesh } from '../garment/pattern';
import { garmentSpec, sizedGarment } from '../garment/garments';
import type { ClothRecord } from '../garment/clothArchive';
import { lowerFigure, type LegData } from '../torso/figures';
import releasedLegs from './releasedLegs.json';

type Point = [number, number];

/** 轮廓上的一条线：从第 start 个点起的各点（含终点），与各点沿线走过的比例 */
function runLine({ points, runs }: CutOutline, run: number) {
  const { start, segments } = runs[run], count = points.length / 2;
  const line = Array.from({ length: segments + 1 }, (_, i): Point => {
    const v = (start + i) % count;
    return [points[2 * v], points[2 * v + 1]];
  });
  const along = [0];
  for (let i = 1; i <= segments; i++) along.push(along[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
  return { line, along: along.map((d) => d / along[segments]) };
}

/** 新轮廓的各点对应旧轮廓上的哪里：两版的线一一对应，同一条线上走过的比例相同就是同一点 */
function matchOutline(from: CutOutline, to: CutOutline): Point[] {
  return to.runs.flatMap((_, run) => {
    const old = runLine(from, run);
    let i = 0;
    return runLine(to, run).along.slice(0, -1).map((t): Point => {
      while (old.along[i + 1] < t) i++;
      const w = (t - old.along[i]) / (old.along[i + 1] - old.along[i]);
      const [a, b] = [old.line[i], old.line[i + 1]];
      return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w];
    });
  });
}

/** 轮廓从 outline 变成 target 时，片内一点跟着到哪里：均值坐标（Floater 2003），离轮廓越近越跟着附近的边走 */
function carry(outline: Float32Array, target: Point[], u: number, v: number): Point {
  const n = target.length;
  const x = (i: number) => outline[2 * (i % n)] - u, y = (i: number) => outline[2 * (i % n) + 1] - v;
  // 从这一点看，轮廓第 i 段所张角度的一半的正切
  const half = target.map((_, i) => {
    const [ax, ay, bx, by] = [x(i), y(i), x(i + 1), y(i + 1)];
    return (Math.hypot(ax, ay) * Math.hypot(bx, by) - ax * bx - ay * by) / (ax * by - ay * bx);
  });
  let sum = 0, pu = 0, pv = 0;
  target.forEach(([tu, tv], i) => {
    const w = (half[i] + half[(i + n - 1) % n]) / Math.hypot(x(i), y(i));
    sum += w;
    pu += w * tu;
    pv += w * tv;
  });
  return [pu / sum, pv / sum];
}

/** 各片版片的三角形（裁片顶点的下标） */
function panelTriangles({ cut, panel }: GarmentMesh): number[][] {
  const pieces: number[][] = [];
  panel.forEach((p, t) => (pieces[p] ??= []).push(...cut.index.subarray(3 * t, 3 * t + 3)));
  return pieces;
}

/**
 * 同一件衣服换了网格：新网格的每个点找到旧裁片上的同一处，取那里的位置。
 * 曲面上的版片展平后，形状随疏密、人台略有不同（腰头差两厘米多），不能直接拿纸样坐标去对
 */
function resampleCloth(from: GarmentMesh, to: GarmentMesh, particles: Float32Array): Float32Array {
  const old = panelTriangles(from), out = new Float32Array(to.positions.length);
  const x = (corner: number, k: number) => particles[3 * from.cut.vertex[corner] + k];
  panelTriangles(to).forEach((triangles, p) => {
    const vertices = [...new Set(triangles)].sort((a, b) => a - b);
    // 布点和连法都没变的一片（百褶裙的裙身）一一对应
    const shift = Math.min(...new Set(old[p])) - vertices[0];
    if (triangles.length === old[p].length && triangles.every((c, i) => c + shift === old[p][i])) {
      for (const c of vertices) for (let k = 0; k < 3; k++) out[3 * to.cut.vertex[c] + k] = x(c + shift, k);
      return;
    }
    const outline = to.sheet.outlines[p], rim = matchOutline(from.sheet.outlines[p], outline);
    vertices.forEach((c, i) => {
      // 每片的顶点先是轮廓一圈
      const [u, v] = rim[i] ?? carry(outline.points, rim, to.cut.uv[2 * c], to.cut.uv[2 * c + 1]);
      const at = bindPoint(old[p], from.cut.uv, u, v);
      for (let k = 0; k < 3; k++) out[3 * to.cut.vertex[c] + k] = at.wa * x(at.a, k) + at.wb * x(at.b, k) + at.wc * x(at.c, k);
    });
  });
  return out;
}

/** 那时长裙网格的点数。转换过的存档凭它跳过，不必每次打开网页都重做一遍网格；百褶裙的点数随裙长变，做得也快，不设 */
const RELEASED_SKIRT_VERTICES = 5613;

type OldBottom = Pick<ClothRecord, 'options' | 'shape'>;
type Sized = Pick<OldBottom['options'], 'kind' | 'pleatedLength'>;

const specOf = ({ kind, pleatedLength }: Sized) => sizedGarment(garmentSpec(kind, 'regular', 'female'), pleatedLength);

/** 1.3.2 及以前的裙子：裁在大腿根鼓出一圈的旧人台上（releasedLegs.json） */
export function releasedBottom(options: Sized): GarmentMesh {
  return buildGarment(specOf(options), lowerFigure(releasedLegs as LegData, releasedLegs.support));
}

/** 裙子改裁在现在的人台上：旧布形换到新网格，褶子的位置不变。西裤的裁片重做过，旧存档不再转换。返回是否有改动 */
export function recutBottom({ options, shape }: OldBottom): boolean {
  if (options.kind !== 'pleated' && options.kind !== 'skirt') return false;
  if (options.kind === 'skirt' && shape.particles.length !== 3 * RELEASED_SKIRT_VERTICES) return false;
  const from = releasedBottom(options);
  if (shape.pattern !== patternId(from)) return false;
  const to = buildGarment(specOf(options));
  shape.particles = resampleCloth(from, to, shape.particles);
  shape.pattern = patternId(to);
  return true;
}
