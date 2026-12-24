import { Vector3 } from 'three';
import type { BodyShape } from '../torso/bodyShape';
import { INFLUENCES } from '../torso/skinning';
import type { Field } from './charts';
import type { CutOutline } from './cut';
import { COLLAR_OPENING, type TopSpec } from './garments';

/**
 * 衣服的附属部件（版型姿态下生成）：
 *   - 翻领：衬衫沿领座缝上独立的领面裁片（CollarFit），大衣翻领跟随固定的领座；
 *   - 纽扣：衬衫由扣点向布面传力（clothTopology），扣脚从内层钉扣点穿过外层扣眼。
 */

/** 交给主线程显示的部件：翻领（没有为 null）、钉纽扣的裁片顶点（cut.ts） */
export interface Trims {
  collar: SkinnedTrim | null;
  buttons: Uint32Array;
  /** 双层门襟内片的钉扣点，和外片的 buttons 一一对应 */
  anchors: Uint32Array;
}

/** 按蒙皮跟随人台的网格（版型姿态） */
export interface SkinnedTrim {
  positions: Float32Array;
  index: Uint32Array;
  joints: Uint16Array;
  weights: Float32Array;
  /** 在裁片图上的坐标（米）与轮廓 */
  uv: Float32Array;
  outline: CutOutline;
  /** 内层、外层和侧壁对应的领面中层采样点。 */
  middle: Uint16Array;
}

/** 翻领网格的分段数：绕脖子一圈，翻折处的卷边，从卷边到领边 */
export const COLLAR_AROUND = 96;
export const COLLAR_ROLL = 6;
const COLLAR_LEAF = 10;
export const COLLAR_ROW = COLLAR_ROLL + COLLAR_LEAF + 1;
/** 领尖处领边的走向偏离正前方的角度（弧度）：领边越往下离前中线越远 */
const COLLAR_SPREAD = 0.75;
/** 领面微微鼓起：上下两端的走向与平均走向的夹角（弧度） */
const COLLAR_BELLY = 0.14;
/** 领面外撇角（与竖直向下的夹角，弧度）的搜索步长与上限 */
const FLARE_STEP = 0.02;
const FLARE_MAX = 1.9;
/** 相邻各处外撇角的平滑次数：领子挺，绕脖子一圈是一个连续的曲面 */
const FLARE_SMOOTHING = 12;

/**
 * 翻领：从领座上沿（fold 给出绕脖子各角度处的点）向上卷过一道小圆弧翻到外面，斜着撑开垂下来，领边落在肩、胸上；
 * 前端两片领尖再加长 point 并向外撇开。
 * 衬了衬布的领面很挺，不顺着脖子与肩之间的凹处弯：每处取「整条领面都不碰到衣身」的最小外撇角，中间悬空，只有领边搭着衣服。
 * 领面有厚度（取布料的厚度）：内外两面加一圈侧边
 */
export function buildCollar(spec: TopSpec, shell: Field, body: BodyShape, fold: ((a: number, out: Vector3) => Vector3) | null): SkinnedTrim | null {
  const fall = spec.collar.fall;
  if (!fall || !fold) return null;
  const thickness = spec.fabric.thickness;
  const profiles = Array.from({ length: COLLAR_AROUND + 1 }, (_, i): CollarProfile => {
    const u = i / COLLAR_AROUND;
    // 离前端的远近：0 在两个领尖，1 在后中
    const tip = smoothFall(Math.min(u, 1 - u) * 2);
    // 绕脖子的角度（0 为正前方）；领尖处往下走时向两侧偏
    const angle = COLLAR_OPENING + (2 * Math.PI - 2 * COLLAR_OPENING) * u;
    const heading = angle + (u < 0.5 ? 1 : -1) * COLLAR_SPREAD * tip;
    return {
      fold: fold(angle, new Vector3()),
      outward: new Vector3(Math.sin(heading), 0, Math.cos(heading)),
      width: fall.width + fall.point * tip,
      roll: thickness,
    };
  });
  const flare = flareAngles(profiles, shell, thickness);
  const middle: number[] = [], outer: number[] = [], inner: number[] = [];
  profiles.forEach((profile, i) => {
    walkProfile(profile, flare[i], (p, normal) => {
      middle.push(p.x, p.y, p.z);
      for (const [face, side] of [[outer, 0.5], [inner, -0.5]] as const) {
        face.push(p.x + normal.x * thickness * side, p.y + normal.y * thickness * side, p.z + normal.z * thickness * side);
      }
    });
  });
  const { uv, ring, outline } = collarCut(middle);
  const solid = thicken(outer, inner, uv, ring);
  const count = middle.length / 3;
  const source = Uint16Array.from({ length: solid.positions.length / 3 }, (_, v) =>
    v < count * 2 ? v % count : ring[(v - count * 2) % ring.length]);
  return { ...solid, outline, middle: source, ...skinWeights(solid.positions, body) };
}

/** 翻领在绕脖子某一处的剖面：翻折线上的点、领面朝外的水平方向、从翻折线到领边的宽度、卷边（领面中层）的半径 */
interface CollarProfile {
  fold: Vector3;
  outward: Vector3;
  width: number;
  roll: number;
}

/**
 * 沿剖面从领座上沿走到领边，逐点给出领面中层的位置与朝外一面的法线。
 * 走向从竖直向上开始，沿半径 roll 的圆弧转到向下偏外 flare，之后是微微鼓起的领面
 */
function walkProfile({ fold, outward, width, roll }: CollarProfile, flare: number, visit: (p: Vector3, normal: Vector3) => void): void {
  const p = fold.clone(), normal = new Vector3();
  // 走向与竖直向上的夹角：0 为向上，π 为向下
  const turned = Math.PI - flare - COLLAR_BELLY;
  // 翻折线是卷边的最高点，宽度从那里量起
  const leaf = width - roll * (turned - Math.PI / 2);
  const advance = (angle: number, length: number) => {
    p.addScaledVector(outward, Math.sin(angle) * length);
    p.y += Math.cos(angle) * length;
  };
  const emit = (angle: number) => visit(p, normal.copy(outward).multiplyScalar(-Math.cos(angle)).setY(Math.sin(angle)));
  emit(0);
  for (let j = 1; j <= COLLAR_ROLL; j++) {
    advance((turned * (j - 0.5)) / COLLAR_ROLL, (roll * turned) / COLLAR_ROLL);
    emit((turned * j) / COLLAR_ROLL);
  }
  for (let j = 1; j <= COLLAR_LEAF; j++) {
    advance(turned + (2 * COLLAR_BELLY * (j - 0.5)) / COLLAR_LEAF, leaf / COLLAR_LEAF);
    emit(turned + (2 * COLLAR_BELLY * j) / COLLAR_LEAF);
  }
}

/** 各处领面的外撇角：领面中层处处离衣身的外形至少 gap 的最小角度，再绕脖子平滑（只增不减，平滑后也不碰到衣身） */
function flareAngles(profiles: CollarProfile[], shell: Field, gap: number): number[] {
  const clears = (profile: CollarProfile, flare: number) => {
    let step = 0, clear = true;
    walkProfile(profile, flare, (p) => {
      // 卷边从领座上沿起步，本来就贴着衣身
      if (step++ > COLLAR_ROLL && shell(p.x, p.y, p.z) < gap) clear = false;
    });
    return clear;
  };
  const needed = profiles.map((profile) => {
    let flare = 0;
    while (flare < FLARE_MAX && !clears(profile, flare)) flare += FLARE_STEP;
    return flare;
  });
  let flare = needed;
  for (let k = 0; k < FLARE_SMOOTHING; k++) {
    flare = flare.map((f, i) => Math.max(needed[i], ((flare[i - 1] ?? f) + 2 * f + (flare[i + 1] ?? f)) / 4));
  }
  return flare;
}

/** 内外两面加一圈侧边，合成有厚度的网格（三角形正面朝外）：侧边的顶点与两面各自独立，边缘是利落的棱 */
function thicken(outer: number[], inner: number[], uv: Float32Array, ring: number[]): Pick<SkinnedTrim, 'positions' | 'index' | 'uv'> {
  const n = outer.length / 3;
  const index: number[] = [];
  for (let i = 0; i < COLLAR_AROUND; i++) {
    for (let j = 0; j < COLLAR_ROW - 1; j++) {
      const a = i * COLLAR_ROW + j, b = a + COLLAR_ROW;
      index.push(a, a + 1, b, a + 1, b + 1, b);
      index.push(n + a, n + b, n + a + 1, n + a + 1, n + b, n + b + 1);
    }
  }
  const at = (values: ArrayLike<number>, v: number, size: number) => Array.from({ length: size }, (_, k) => values[v * size + k]);
  const rim = 2 * n, count = ring.length;
  for (let k = 0; k < count; k++) {
    const a = rim + k, b = rim + ((k + 1) % count);
    index.push(a, a + count, b, b, a + count, b + count);
  }
  return {
    positions: Float32Array.from([...outer, ...inner, ...ring.flatMap((v) => at(outer, v, 3)), ...ring.flatMap((v) => at(inner, v, 3))]),
    index: Uint32Array.from(index),
    uv: Float32Array.from([...uv, ...uv, ...ring.flatMap((v) => at(uv, v, 2)), ...ring.flatMap((v) => at(uv, v, 2))]),
  };
}

/**
 * 翻领在裁片图上的形状：横向取翻折线的长度，纵向取各条从领座上沿到领边的长度；ring 为绕边缘一圈的格点。
 * 领尖与领边压明线；接领座的一边不压线
 */
function collarCut(positions: number[]): { uv: Float32Array; ring: number[]; outline: CutOutline } {
  const row = COLLAR_ROW, last = COLLAR_ROW - 1;
  const uv = new Float32Array((COLLAR_AROUND + 1) * row * 2);
  const distance = (a: number, b: number) =>
    Math.hypot(positions[a * 3] - positions[b * 3], positions[a * 3 + 1] - positions[b * 3 + 1], positions[a * 3 + 2] - positions[b * 3 + 2]);
  let along = 0;
  for (let i = 0; i <= COLLAR_AROUND; i++) {
    if (i > 0) along += distance(i * row, (i - 1) * row);
    let down = 0;
    for (let j = 0; j <= last; j++) {
      const v = i * row + j;
      if (j > 0) down += distance(v, v - 1);
      uv[v * 2] = along;
      uv[v * 2 + 1] = -down;
    }
  }
  const edge = (count: number, at: (k: number) => number) => Array.from({ length: count }, (_, k) => at(k));
  const sides = [
    { ring: edge(last, (j) => j), stitched: true },
    { ring: edge(COLLAR_AROUND, (i) => i * row + last), stitched: true },
    { ring: edge(last, (j) => COLLAR_AROUND * row + last - j), stitched: true },
    { ring: edge(COLLAR_AROUND, (i) => (COLLAR_AROUND - i) * row), stitched: false },
  ];
  const ring: number[] = [];
  const runs = sides.map((side) => {
    const start = ring.length;
    ring.push(...side.ring);
    return { start, segments: side.ring.length, stitched: side.stitched, lapped: false, fold: false };
  });
  return { uv, ring, outline: { points: Float32Array.from(ring.flatMap((v) => [uv[v * 2], uv[v * 2 + 1]])), runs, quilt: null, holes: null, marks: [] } };
}

/**
 * 纽扣钉在哪些布料顶点上：前中线（x = 0，前侧）上从领口（高度 neckline）往下到下摆上方等距的 spec.buttons 个点，各取离它最近的顶点；被皮带遮住的一个不钉
 */
export function buttonHeights(spec: TopSpec, neckline: number): number[] {
  const count = spec.buttons;
  const top = neckline - 0.015;
  const bottom = spec.hem + 0.09;
  const { belt } = spec;
  return Array.from({ length: count }, (_, b) => top + ((bottom - top) * b) / Math.max(count - 1, 1)).filter((y) => !belt || Math.abs(y - belt.height) > belt.width);
}

/** 大衣的扣子在交叠前片上，取各高度最靠近中线的点。 */
export function placeButtons(heights: number[], positions: Float32Array): Uint32Array {
  return Uint32Array.from(heights, (y) => {
    let best = -1, bestDistance = Infinity;
    for (let i = 0; i < positions.length / 3; i++) {
      if (positions[i * 3 + 2] < 0) continue;
      const d = Math.abs(positions[i * 3]) + Math.abs(positions[i * 3 + 1] - y);
      if (d < bestDistance) [best, bestDistance] = [i, d];
    }
    return best;
  });
}

/** 离 target 最近的顶点 */
export function nearestVertex(positions: Float32Array, target: Vector3): number {
  let best = -1, bestDistance = Infinity;
  const p = new Vector3();
  for (let v = 0; v < positions.length / 3; v++) {
    const d = p.fromArray(positions, v * 3).distanceToSquared(target);
    if (d < bestDistance) [best, bestDistance] = [v, d];
  }
  return best;
}

/** 领尖处的加长与撇开：从端点（end = 0）起逐渐减到 0，领边是一条没有起伏的弧线 */
function smoothFall(end: number): number {
  return (1 - end) ** 4;
}

/** 各顶点的蒙皮权重（与衣服、人台相同的求法） */
export function skinWeights(positions: Float32Array, body: BodyShape): Pick<SkinnedTrim, 'joints' | 'weights'> {
  const n = positions.length / 3;
  const joints = new Uint16Array(n * INFLUENCES);
  const weights = new Float32Array(n * INFLUENCES);
  for (let i = 0; i < n; i++) {
    body.skin(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]).forEach(([joint, w], k) => {
      joints[i * INFLUENCES + k] = joint;
      weights[i * INFLUENCES + k] = w;
    });
  }
  return { joints, weights };
}
