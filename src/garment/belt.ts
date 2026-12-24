import { Vector3 } from 'three';
import type { BodyShape } from '../torso/bodyShape';
import { INFLUENCES } from '../torso/skinning';
import type { TorsoChart } from './charts';
import type { GarmentPart } from './clothProtocol';
import type { CutOutline } from './cut';
import type { BeltSpec } from './garments';

/**
 * 大衣的皮带：带身绕腰一圈，穿过方扣后带尾搭在外面、压在带环下，衣身上的带襻把它托在腰线上。
 * 皮带不参与布料模拟：它勒住的布按皮带的围度收拢（draft.ts 的 beltGather），皮带贴着算出来的布走（BeltFit.ts）。
 *
 * 这里做出它拉直放平时的样子。每个顶点记在皮带自己的坐标里：
 *   at     在腰上哪一处（绕腰一圈为 1，0 为正前方，往人的左侧增加）；
 *   along  从那一处沿切线方向再偏多少（米）：方扣、带环这些硬的部件整体跟着一处走，不随腰弯曲；
 *   across 离皮带中线多高；up 离衣服多远（米）。
 */
export interface BeltMesh {
  spec: BeltSpec;
  /** 版型姿态下皮带所在的衣身表面：BELT_STATIONS 处，每处从下沿到上沿 BELT_ROWS 个点 */
  seat: Float32Array;
  /** 各顶点的 at、along、across、up */
  place: Float32Array;
  index: Uint32Array;
  /** 各部件占 index 的哪一段 */
  parts: GarmentPart[];
  /** 在裁片图上的坐标（米）与带身的轮廓；带身以外的部件取带身上一处没有图案的地方 */
  uv: Float32Array;
  outline: CutOutline;
  /** 各顶点的蒙皮（版型姿态绑定），同一处的顶点相同 */
  joints: Uint16Array;
  weights: Float32Array;
}

/** 沿衣身一圈量长度时取几个点 */
const RING_SAMPLES = 360;
/** 衣身表面上每处取几个点、绕腰一圈取几处 */
export const BELT_ROWS = 5;
export const BELT_STATIONS = 128;

/** 皮带的厚度；两层叠在一起时中间的缝 */
const THICKNESS = 0.0032;
const PLY_GAP = 0.0004;
/** 带尾穿过方扣后的长度，其中收尖的一段 */
const TAIL = 0.15;
const TIP = 0.022;
/** 带身进方扣前从贴着衣服抬到另一端上面的一段：离方扣中心多远开始、多远抬完 */
const CLIMB = [0.075, 0.032];
/** 带身网格每段的长度，尖端分几段 */
const STRAP_STEP = 0.006;
const TIP_STEPS = 8;
/** 方扣：框中线的半长、比带身宽出的量，框条的宽与厚，转角的半径 */
const BUCKLE = { half: 0.026, margin: 0.006, bar: 0.008, thickness: 0.005, corner: 0.007 };
/** 扣针的宽与厚 */
const PRONG = { width: 0.005, thickness: 0.003 };
/** 带尾上的扣眼：最靠近方扣的一个离它多远、间距、个数、半径 */
const HOLES = { from: 0.063, spacing: 0.025, count: 3, radius: 0.0021 };
/** 带环：离方扣中心多远，宽与厚 */
const KEEPER = { at: 0.045, width: 0.012, thickness: 0.0022 };
/** 带襻：宽与厚，上下比皮带宽出的量 */
const LOOPS = { width: 0.012, thickness: 0.0016, margin: 0.005 };

/** 皮带坐标里的一个点 [at, along, across, up] */
type Place = [number, number, number, number];
/** 部件截面上的点 */
type Point = [number, number];

/** 按规格做一条皮带。seat：皮带所在的衣身表面（版型姿态，见 BeltMesh） */
export function buildBelt(spec: BeltSpec, seat: Float32Array, body: BodyShape): BeltMesh {
  const half = spec.width / 2;
  const sweep = new Sweep();

  // 带身：从方扣下面起绕腰一圈，抬起来穿过方扣，再往前 TAIL
  const length = spec.girth + TAIL;
  const steps = Math.ceil((length - TIP) / STRAP_STEP);
  const along = [
    ...Array.from({ length: steps }, (_, k) => ((length - TIP) * k) / steps),
    ...Array.from({ length: TIP_STEPS + 1 }, (_, k) => length - TIP + TIP * Math.sin((Math.PI * k) / 2 / TIP_STEPS)),
  ];
  // 尖端：两侧按圆弧收拢
  const taper = (s: number) => Math.sqrt(1 - Math.max((s - length + TIP) / TIP, 0) ** 2 * 0.96);
  const lift = (s: number) => (THICKNESS + PLY_GAP) * smooth((s - spec.girth + CLIMB[0]) / (CLIMB[0] - CLIMB[1]));
  sweep.part('leather');
  sweep.along(
    along.map((s) => ([p, q]: Point) => [s / spec.girth, 0, p * taper(s), lift(s) + q]),
    bar(half, 0, THICKNESS),
    (k, [p]) => [along[k], p * taper(along[k])],
  );
  const plain: Point = [spec.girth / 2, 0];
  const blank = () => plain;
  /** 两层皮带的外表面 */
  const top = 2 * THICKNESS + PLY_GAP;
  // 带环：箍住两层
  sweep.part('leather');
  const loop = roundedRect(half + KEEPER.thickness / 2, top / 2 + KEEPER.thickness / 2, KEEPER.thickness, 2);
  const keeper = loop.map(({ at: [across, up], out }) => ([p, q]: Point): Place => [KEEPER.at / spec.girth, p, across + out[0] * q, top / 2 + up + out[1] * q]);
  sweep.ring(keeper, bar(KEEPER.width / 2, -KEEPER.thickness / 2, KEEPER.thickness / 2), blank);

  sweep.part('horn');
  // 方扣：框压在带身外面
  const { corner, thickness } = BUCKLE;
  const frame = roundedRect(BUCKLE.half, half + BUCKLE.margin, corner, 6);
  sweep.ring(
    frame.map(({ at: [x, y], out }) => ([p, q]: Point) => [0, x - out[0] * p, y - out[1] * p, top + q]),
    bar(BUCKLE.bar / 2, 0, thickness),
    blank,
  );
  // 扣针：从方扣中间穿出扣眼，尖端搭在框上
  const reach = BUCKLE.half + BUCKLE.bar / 2;
  sweep.along(
    [-0.004, 0.002, BUCKLE.half - BUCKLE.bar, reach].map((x, k) => ([p, q]: Point) => [0, x, p * (k === 3 ? 0.6 : 1), top + [-0.001, 0.001, thickness, thickness][k] + q]),
    bar(PRONG.width / 2, 0, PRONG.thickness),
    blank,
  );

  // 带襻：一条布，两头缝在衣身上，中间跨过皮带
  sweep.part('cloth');
  const end = half + LOOPS.margin;
  for (const at of spec.loops) {
    // 带尾经过的地方要跨过两层
    const over = (at * spec.girth < TAIL + LOOPS.width ? top : THICKNESS) + PLY_GAP;
    sweep.along(
      ([[-end, -0.004], [-half - 0.0015, over - 0.0015], [-half, over], [half, over], [half + 0.0015, over - 0.0015], [end, -0.004]] as Point[]).map(
        ([across, up]) => ([p, q]: Point) => [at, -p, across, up + q],
      ),
      bar(LOOPS.width / 2, 0, LOOPS.thickness),
      blank,
    );
  }

  const { places, index, uv, parts } = sweep;
  return { spec, seat, place: Float32Array.from(places.flat()), index: Uint32Array.from(index), parts, uv: Float32Array.from(uv.flat()), outline: strapOutline(along, half, taper), ...seatSkin(places, seat, body) };
}

/** 皮带所在的衣身表面：从正前方起绕腰一圈等距的 BELT_STATIONS 处，每处从下沿到上沿 BELT_ROWS 个点 */
export function beltSeat({ height, width }: Pick<BeltSpec, 'height' | 'width'>, torso: TorsoChart): Float32Array {
  const ring = Array.from({ length: RING_SAMPLES + 1 }, (_, k) => torso.point((2 * Math.PI * k) / RING_SAMPLES, height, new Vector3()));
  const along = [0];
  for (let k = 1; k <= RING_SAMPLES; k++) along.push(along[k - 1] + ring[k].distanceTo(ring[k - 1]));
  const seat: number[] = [];
  for (let station = 0, k = 0; station < BELT_STATIONS; station++) {
    const target = (along[RING_SAMPLES] * station) / BELT_STATIONS;
    while (along[k + 1] <= target) k++;
    const a = (2 * Math.PI * (k + (target - along[k]) / (along[k + 1] - along[k]))) / RING_SAMPLES;
    for (let row = 0; row < BELT_ROWS; row++) seat.push(...torso.point(a, height + width * (row / (BELT_ROWS - 1) - 0.5), new Vector3()));
  }
  return Float32Array.from(seat);
}

/** 皮带所在的衣身表面，中线一圈多长（米） */
export function seatGirth(seat: Float32Array): number {
  const ring = Array.from({ length: BELT_STATIONS }, (_, k) => new Vector3().fromArray(seat, (k * BELT_ROWS + (BELT_ROWS >> 1)) * 3));
  return ring.reduce((sum, p, k) => sum + p.distanceTo(ring[(k + 1) % BELT_STATIONS]), 0);
}

/** 带身在裁片图上的轮廓：两边与尖端压明线，带尾打一排扣眼 */
function strapOutline(along: number[], half: number, taper: (s: number) => number): CutOutline {
  const n = along.length;
  const edge = (side: number) => along.map((s): Point => [s, side * half * taper(s)]);
  const ring = [...edge(-1), ...edge(1).reverse()];
  const hole = along[n - 1] - TAIL + HOLES.from;
  return {
    points: Float32Array.from(ring.flat()),
    runs: [
      { start: 0, segments: 2 * n - 1, stitched: true, lapped: false, fold: false },
      { start: 2 * n - 1, segments: 1, stitched: false, lapped: false, fold: false },
    ],
    quilt: null,
    holes: { radius: HOLES.radius, centers: Float32Array.from({ length: HOLES.count * 2 }, (_, k) => (k % 2 ? 0 : hole + (k / 2) * HOLES.spacing)) },
    marks: [],
  };
}

/** 各顶点的蒙皮：取皮带中线上那一处的权重，整条带身一起弯，不会被上下两根骨头扯开 */
function seatSkin(places: Place[], seat: Float32Array, body: BodyShape): Pick<BeltMesh, 'joints' | 'weights'> {
  const stations = Array.from({ length: BELT_STATIONS }, (_, k) => {
    const [x, y, z] = seat.subarray((k * BELT_ROWS + (BELT_ROWS >> 1)) * 3);
    return body.skin(x, y, z);
  });
  const joints = new Uint16Array(places.length * INFLUENCES), weights = new Float32Array(places.length * INFLUENCES);
  places.forEach(([at], v) =>
    stations[Math.round(at * BELT_STATIONS) % BELT_STATIONS].forEach(([joint, w], k) => {
      joints[v * INFLUENCES + k] = joint;
      weights[v * INFLUENCES + k] = w;
    }),
  );
  return { joints, weights };
}

/** 矩形截面，四角倒棱（逆时针）：p 从 −half 到 half，q 从 bottom 到 top */
function bar(half: number, bottom: number, top: number): Point[] {
  const c = Math.min(half, (top - bottom) / 2) * 0.35;
  return [[-half + c, bottom], [half - c, bottom], [half, bottom + c], [half, top - c], [half - c, top], [-half + c, top], [-half, top - c], [-half, bottom + c]];
}

/** 圆角矩形的一圈（逆时针）：各点与朝外的方向。corner 为转角半径，每个转角 arc 段 */
function roundedRect(a: number, b: number, corner: number, arc: number): { at: Point; out: Point }[] {
  return [0, 1, 2, 3].flatMap((quarter) => {
    const x = (quarter === 0 || quarter === 3 ? 1 : -1) * (a - corner), y = (quarter < 2 ? 1 : -1) * (b - corner);
    return Array.from({ length: arc + 1 }, (_, k) => {
      const angle = ((quarter + k / arc) * Math.PI) / 2;
      const out: Point = [Math.cos(angle), Math.sin(angle)];
      return { at: [x + out[0] * corner, y + out[1] * corner] as Point, out };
    });
  });
}

/** 0 到 1 之间平滑过渡，两端之外不变 */
function smooth(t: number): number {
  const s = Math.min(Math.max(t, 0), 1);
  return s * s * (3 - 2 * s);
}

/**
 * 沿路线扫掠截面，拼出各个部件。路线上的每一站把截面上的点 (p, q) 放到皮带坐标里，
 * p、q 与前进方向成右手系。截面的每条边各用一组顶点，棱是利落的
 */
class Sweep {
  readonly places: Place[] = [];
  readonly uv: Point[] = [];
  readonly index: number[] = [];
  readonly parts: GarmentPart[] = [];

  /** 之后扫掠的部件用这种材料 */
  part(material: GarmentPart['material']): void {
    this.parts.push({ material, start: this.index.length, count: 0 });
  }

  /** 首尾不相接的一条，两头封口 */
  along(path: ((point: Point) => Place)[], profile: Point[], uv: (station: number, point: Point) => Point): void {
    this.walls(path, profile, uv);
    for (const [station, flip] of [[0, true], [path.length - 1, false]] as const) {
      const base = this.places.length;
      for (const point of profile) this.vertex(path[station](point), uv(station, point));
      for (let i = 1; i < profile.length - 1; i++) this.triangle(base, base + (flip ? i + 1 : i), base + (flip ? i : i + 1));
    }
  }

  /** 首尾相接的一圈 */
  ring(path: ((point: Point) => Place)[], profile: Point[], uv: (station: number, point: Point) => Point): void {
    this.walls([...path, path[0]], profile, uv);
  }

  private walls(path: ((point: Point) => Place)[], profile: Point[], uv: (station: number, point: Point) => Point): void {
    profile.forEach((from, i) => {
      const to = profile[(i + 1) % profile.length];
      const base = this.places.length;
      path.forEach((station, k) => {
        for (const point of [from, to]) this.vertex(station(point), uv(k, point));
        if (k === 0) return;
        const a = base + (k - 1) * 2;
        this.triangle(a, a + 1, a + 2);
        this.triangle(a + 1, a + 3, a + 2);
      });
    });
  }

  private vertex(place: Place, uv: Point): void {
    this.places.push(place);
    this.uv.push(uv);
  }

  private triangle(a: number, b: number, c: number): void {
    this.index.push(a, b, c);
    this.parts[this.parts.length - 1].count += 3;
  }
}
