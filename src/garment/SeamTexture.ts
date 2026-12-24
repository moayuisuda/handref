import { CanvasTexture } from 'three';
import type { CutOutline, CutSheet, Quilting } from './cut';

/** 贴图的宽（像素）：2 米宽的裁片图每毫米 2 个像素，明线的针脚看得清 */
const WIDTH = 4096;
/** 缝线凹痕：由宽到窄叠几道，中间最深。宽（米，缝线两侧合计）与不透明度 */
const GROOVE: readonly [number, number][] = [
  [0.005, 0.1],
  [0.0026, 0.22],
  [0.0012, 0.45],
];
/** 盖在上面的一片在下面一片上投下的影子：同样由宽到窄叠几道 */
const LAP_SHADE: readonly [number, number][] = [
  [0.026, 0.05],
  [0.018, 0.08],
  [0.012, 0.14],
];
/** 明线：离缝线的距离、线的粗细、针脚的长与间隔（米），线压进布里的凹痕与针脚的不透明度 */
const STITCH = { offset: 0.005, width: 0.0009, dash: [0.003, 0.0012], trough: 0.1, thread: 0.42 };

/** 皮带扣眼的不透明度 */
const HOLE_SHADE = 0.8;

/**
 * 衣服的缝线贴图：在裁片图（cut.ts）上画出各条缝线的凹痕与明线的针脚，灰度（白为平整的布面，越暗越凹）。
 * 同时作衣服颜色的乘数与凹凸贴图。换衣服时重画，贴图对象不变，用到它的材质不必更新。
 */
export class SeamTexture extends CanvasTexture {
  constructor() {
    super(document.createElement('canvas'));
    this.flipY = false;
    this.anisotropy = 8;
  }

  draw({ size: [width, height], outlines, quilting }: CutSheet): void {
    const canvas = this.image as HTMLCanvasElement;
    const scale = WIDTH / width;
    canvas.width = WIDTH;
    canvas.height = Math.ceil(height * scale);
    const context = canvas.getContext('2d')!;
    context.fillStyle = '#fff';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.scale(scale, scale);
    context.lineJoin = 'round';
    context.strokeStyle = '#000';
    for (const outline of outlines) drawPiece(context, outline, quilting);
    // UV 以米为单位（裁片图的坐标），换算到贴图的 0–1
    this.repeat.set(1 / width, scale / canvas.height);
    // 大小变了，显存里的贴图要重新分配
    this.dispose();
    this.needsUpdate = true;
  }
}

function drawPiece(context: CanvasRenderingContext2D, { points, runs, quilt, holes, marks }: CutOutline, quilting: Quilting | null): void {
  const n = points.length / 2;
  const at = (i: number): [number, number] => [points[(i % n) * 2], points[(i % n) * 2 + 1]];
  context.save();
  // 只画在这一片里：缝线的凹痕两片各占一半
  context.beginPath();
  for (let i = 0; i < n; i++) context.lineTo(...at(i));
  context.closePath();
  context.clip();
  // 左右对称的裁片轮廓走向相反：内侧在前进方向的左边（逆时针）还是右边
  const inward = Math.sign(points.reduce((area, x, i) => (i % 2 ? area : area + x * at(i / 2 + 1)[1] - at(i / 2 + 1)[0] * points[i + 1]), 0));
  for (const { start, segments, stitched, lapped, fold, dart } of runs) {
    // 熨褶和内收的省道只靠布面起伏显形，外侧不画凹槽或明线。
    if (fold || dart) continue;
    const line = Array.from({ length: segments + 1 }, (_, k) => at(start + k));
    // 盖着的边：上层有明线、边是翻圆的，没有凹痕；下层只有影子
    if (!lapped) layered(context, line, GROOVE);
    else if (!stitched) layered(context, line, LAP_SHADE);
    if (stitched) stitch(context, offset(line, inward * STITCH.offset));
  }
  for (const mark of marks) {
    const line = Array.from({ length: mark.points.length / 2 }, (_, i): [number, number] => [mark.points[i * 2], mark.points[i * 2 + 1]]);
    if (mark.groove) layered(context, line, GROOVE);
    if (mark.stitched) stitch(context, line);
  }
  // 绗线：横贯整片，线就缝在凹痕里
  if (quilting && quilt !== null) {
    const box = [0, 1].map((axis) => {
      const values = Array.from({ length: n }, (_, i) => points[i * 2 + axis]);
      return [Math.min(...values), Math.max(...values)];
    });
    const [[left, right], [bottom, top]] = box;
    const { spacing } = quilting;
    for (let k = Math.ceil((bottom - quilt) / spacing); quilt + k * spacing < top; k++) {
      const line: [number, number][] = [left, right].map((x) => [x, quilt + k * spacing]);
      layered(context, line, GROOVE);
      stitch(context, line);
    }
  }
  if (holes) {
    const { centers, radius } = holes;
    context.globalAlpha = HOLE_SHADE;
    context.fillStyle = '#000';
    for (let i = 0; i < centers.length; i += 2) {
      context.beginPath();
      context.arc(centers[i], centers[i + 1], radius, 0, 2 * Math.PI);
      context.fill();
    }
  }
  context.restore();
}

/** 由宽到窄叠几道，中间最深 */
function layered(context: CanvasRenderingContext2D, line: [number, number][], layers: readonly [number, number][]): void {
  for (const [width, alpha] of layers) stroke(context, line, width, alpha);
}

/** 一道针脚 */
function stitch(context: CanvasRenderingContext2D, line: [number, number][]): void {
  stroke(context, line, STITCH.width * 2.5, STITCH.trough);
  context.setLineDash(STITCH.dash);
  stroke(context, line, STITCH.width, STITCH.thread);
  context.setLineDash([]);
}

function stroke(context: CanvasRenderingContext2D, line: [number, number][], width: number, alpha: number): void {
  context.globalAlpha = alpha;
  context.lineWidth = width;
  context.beginPath();
  for (const p of line) context.lineTo(...p);
  context.stroke();
}

/** 折线向左侧平移 distance */
function offset(line: [number, number][], distance: number): [number, number][] {
  return line.map(([x, y], i) => {
    const [ax, ay] = line[Math.max(i - 1, 0)];
    const [bx, by] = line[Math.min(i + 1, line.length - 1)];
    const length = Math.hypot(bx - ax, by - ay);
    return [x - ((by - ay) / length) * distance, y + ((bx - ax) / length) * distance];
  });
}
