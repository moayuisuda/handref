import { MathUtils, Vector3 } from 'three';
import { bisect } from '../math/bisect';
import type { LegChart } from './charts';
import type { Measure, Paper } from './draft';
import { bezier, straight, trace, type XY } from './paperCurve';

/** 腰口相对侧缝的前中落腰、后中起翘（米）。 */
const FRONT_DROP = 0.014;
const BACK_LIFT = 0.012;
/** 每片后腰开一个 2 cm 的省口。缝合后腰口净长仍等于腰头下沿。 */
const DART_INTAKE = 0.02;

export interface LegBlock {
  s: string;
  chart: LegChart;
  out: number;
  thighAt: number;
  kneeAt: number;
  length: number;
  crotchA: number;
  crotchB: number;
  /** 从挺缝到中缝、到侧缝的腰头分段。 */
  front: [string, string];
  back: [string, string, string];
  seatA: number;
}

/** 量取穿着面上的截面弧长，包含椭圆的前后深度。 */
function span(chart: LegChart, b: number, from: number, to: number) {
  const p = chart.point(from, b, new Vector3()), q = new Vector3();
  let length = 0;
  const steps = 32;
  for (let i = 1; i <= steps; i++) {
    chart.point(MathUtils.lerp(from, to, i / steps), b, q);
    length += p.distanceTo(q);
    p.copy(q);
  }
  return length;
}

/** 从侧腰和交裆点分别顺到裤脚。膝下两边等宽，膝上用二次曲线把裆宽收回大腿的斜率。 */
function legEdges(block: LegBlock, front: boolean, waist: number, side: number) {
  const { chart, out, length, kneeAt, thighAt, crotchA, crotchB } = block;
  const sign = Math.sign(out) * (front ? 1 : -1);
  const center = front ? 0 : Math.PI * Math.sign(out);
  const width = (b: number) => span(chart, b, center, out);
  const seat = front ? 0 : span(chart, 0, -center, block.seatA);
  const hem = width(length), knee = width(kneeAt), thigh = width(thighAt);
  // 后挺缝横跨 ±π。量内侧宽度时从靠近内缝的那一侧起算。
  const fork = span(chart, crotchB, -center, crotchA);
  const slope = (thigh - knee) / (kneeAt - thighAt);
  const edge = (outer: boolean, height: number) => {
    const start = length - height;
    // 将大腿到膝盖的直线延伸至腰口或交裆点，按实测宽度求收放量。
    // 从接点起以距离的平方分配，保证内外缝都沿原斜率顺接裤管。
    const join = outer ? thighAt : kneeAt;
    const straightWidth = (b: number) => knee + (kneeAt - b) * slope;
    const extension = (outer ? waist : fork) - straightWidth(start);
    const halfWidth = (b: number) => {
      if (b >= kneeAt) return MathUtils.lerp(knee, hem, MathUtils.inverseLerp(kneeAt, length, b));
      if (b >= join) return straightWidth(b);
      return straightWidth(b) + extension * ((join - b) / (join - start)) ** 2;
    };
    return trace((t) => {
      const b = length - (1 - t) * height;
      return [(outer ? sign : -sign) * halfWidth(b), b - length];
    });
  };
  // 前后片在腰臀间的收量不同，按共同侧缝的弧长反求各自的腰高。
  const height = bisect((h) => edge(true, h).length - side, length - thighAt, side);
  return { sign, fork, seat, outside: edge(true, height), inseam: (h: number) => edge(false, h) };
}

/** 纸样以裤脚为基准、挺缝为直丝。每片在同一平面里完成后才沿挺缝分网格。 */
export function trouserPattern(blocks: LegBlock[], measure: Measure) {
  const pieces = new Map<string, Paper>();
  for (const block of blocks) {
    const { s, length } = block;
    const side = measure(`side-${s}`);
    for (const face of ['front', 'back'] as const) {
      const front = face === 'front';
      const [inner, outer] = block[face];
      const dartToSide = block.back[2];
      const middle = measure(inner);
      const waist = front ? measure(outer) : measure(outer) + DART_INTAKE + measure(dartToSide);
      const drop = front ? FRONT_DROP : -BACK_LIFT;
      const tilt = drop / (waist + middle);
      const horizontal = Math.sqrt(1 - tilt ** 2);
      const { sign, fork, seat, outside, inseam } = legEdges(block, front, waist * horizontal, side);
      const [x, y] = outside.point(0);
      const top: XY = [0, y + tilt * waist];
      const mid: XY = [-sign * middle * horizontal, y + drop];

      // 后中沿腰口至臀围的实测增宽量倾斜。固定整条裆弧的长度，反求交裆点高度。
      const seatX = front ? mid[0] : -sign * seat;
      const arc = (h: number) => bezier(mid, [seatX, -length], [seatX, -h], [-sign * fork, -h]);
      const riseLength = measure(`rise-${face}`);
      const forkHeight = bisect((h) => arc(h).length - riseLength, 0, length);
      const inside = inseam(forkHeight);
      const crease = `crease-${face}-${s}`;
      const grain = straight(top, [0, 0]);
      // 腰头的下沿从后中绕一圈，同一片上两段的走向一致。
      const waistline = (a: XY, b: XY) => sign > 0 ? straight(a, b) : straight(b, a);
      pieces.set(`${face}-in-${s}`, {
        [inner]: waistline(top, mid),
        [`rise-${face}`]: arc(forkHeight).point,
        [`inseam-${s}`]: inside.point,
        [`hem-${face}-in-${s}`]: straight([0, 0], inside.point(1)),
        [crease]: grain,
      });
      const band: Paper = {};
      if (front) {
        band[outer] = waistline([x, y], top);
      } else {
        // 省尖在省口的中垂线上，两条省边等长，按缝长配对后不拉长任一侧。
        const name = `dart-${s}`;
        const onBand = (d: number): XY => [sign * d * horizontal, top[1] - d * tilt];
        const left = onBand(measure(outer)), right = onBand(measure(outer) + DART_INTAKE);
        const center = onBand(measure(outer) + DART_INTAKE / 2);
        const depth = Math.sqrt(measure(name) ** 2 - (DART_INTAKE / 2) ** 2);
        const tip: XY = [center[0] + sign * tilt * depth, center[1] + horizontal * depth];
        const near = straight(left, tip), far = straight(right, tip);
        band[outer] = waistline(left, top);
        band[name] = (t, reverse) => (reverse ? far : near)(t, reverse);
        band[dartToSide] = waistline([x, y], right);
      }
      pieces.set(`${face}-out-${s}`, {
        ...band,
        [`side-${s}`]: outside.point,
        [`hem-${face}-out-${s}`]: straight([0, 0], outside.point(1)),
        [crease]: grain,
      });
    }
  }
  return pieces;
}
