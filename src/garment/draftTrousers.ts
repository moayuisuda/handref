import { MathUtils, Vector3 } from 'three';
import { smoothUnion } from '../math/sdf';
import type { BodyShape } from '../torso/bodyShape';
import { SIDES, limbName, torsoJoint, type TorsoFrames } from '../torso/skeleton';
import { LegChart, TORSO_AXIS_Z, type Field } from './charts';
import { bisect } from '../math/bisect';
import { ramp, type Draft, type DraftCurve, type DraftPanel } from './draft';
import { trouserPattern, type LegBlock } from './trouserPattern';
import type { Facing } from './lining';
import type { TrousersSpec } from './garments';
import { draftWaistband, waistChart } from './waist';

/**
 * 平裁西裤的初始穿着面，纸样另见 trouserPattern。外形：骨盆外加松量，合并两条从大腿根到裤脚收细的椭圆裤管；两条裤腿在人的中线处切开，切口就是前后裆弧线。
 * 每条裤腿沿侧缝、内缝分成前后片，前后片各沿裤线再分成两半：裤线是熨出的折痕，不是缝线，分开裁只是为了让网格的边正好落在折痕上。
 * 版型姿态下两腿略分开，各点的左右、上下按每条腿自己的坐标图（LegChart）画
 */

const PATH_SAMPLES = 48;
/** 前后裆弧按缝长分配，后片包住臀部。侧缝、内缝都向前片移，前后挺缝仍在各自裤片中间。 */
const FRONT_RISE_SHARE = 0.45;
const FRONT_ANGLE_SHARE = 0.46;
/** 裤管与骨盆平滑合并的圆角范围（米） */
const HIP_BLEND = 0.045;
/** 裤管上端收成扁圆的顶：高是半径的几成 */
const THIGH_CAP = 1.5;
/** 横裆以下过渡到完整裤管的距离，沿腿轴从髋关节量起（米） */
const THIGH_LINE = 0.14;
/** 裤线从大腿根向下渐强，沿腿轴从髋关节量起（米） */
const CREASE_FROM = 0.075;
const CREASE_FULL = 0.21;
/** 裆弧线：从骨盆中间这一点放射着找 */
const CROTCH_CENTER = new Vector3(0, 0.9, TORSO_AXIS_Z);
/** 门襟：明线离前中多远，往下多长，最下面多长一段弯回前中（米） */
const FLY = { width: 0.034, depth: 0.175, turn: 0.05 };
/** 斜插袋：袋口上端在腰线上离侧缝多远，下端在侧缝上离腰线多远（米） */
const SLANT = { inset: 0.04, depth: 0.175 };
/** 袋口的明线离袋口多远（米） */
const SLANT_STITCH = 0.006;
/** 从体轴往前找布面，最远找到这里（米） */
const FRONT_REACH = 0.3;
/** 后袋：双嵌线的袋口，在腰线下多深、宽与高，中间比后裤线往外侧移多少（米）；上面一道省收到腰线 */
const WELT = { depth: 0.075, width: 0.115, height: 0.011, shift: 0.022 };

export function draftTrousers(spec: TrousersSpec, body: BodyShape, frames: TorsoFrames): Pick<Draft, 'nodes' | 'curves' | 'panels' | 'paper'> & { facings: Facing[]; weltDarts: string[] } {
  const { waist } = spec;
  const waistline = waist.top - waist.width;
  const band = waistChart(waist, body);
  const p = new Vector3();

  // 各侧的裤腿：外形与坐标图
  const legs = SIDES.map((side) => {
    const sign = side === 'right' ? -1 : 1;
    const [hip, knee, ankle] = (['hip', 'knee', 'ankle'] as const).map((joint) => frames.p[torsoJoint(limbName(joint, side))]);
    const field = legField(spec, body, hip, knee, ankle, waistline);
    const chart = new LegChart((x, y, z) => Math.max(field(x, y, z), -sign * x), hip, ankle);
    return { s: side === 'right' ? 'R' : 'L', sign, chart, field, kneeAt: chart.coords(knee)[1], length: hip.distanceTo(ankle) + spec.hem };
  });
  // 用角度标出分缝位置，椭圆截面上实际的前片宽度按截面弧长量取。
  const outside = (sign: number) => -sign * Math.PI * FRONT_ANGLE_SHARE;

  // 腰线上的节点：前后中、侧缝、裤线。裤线从裤腿正前、正后一直往上
  const onWaist = (chart: LegChart, a: number) => {
    const b = bisect((t) => chart.point(a, t, p).y - waistline, -0.22, 0.05);
    return { b, angle: band.coords(chart.point(a, b, p))[0] };
  };
  const tops = legs.map(({ s, sign, chart }) => ({
    front: { node: `F${s}`, ...onWaist(chart, 0) },
    side: { node: `S${s}`, ...onWaist(chart, outside(sign)) },
    dart: { node: `D${s}`, ...onWaist(chart, Math.sign(outside(sign)) * (Math.PI - WELT.shift / chart.radius(0))) },
    back: { node: `B${s}`, ...onWaist(chart, Math.PI) },
  }));
  const [R, L] = tops;
  const stops = [
    { node: 'B', angle: -Math.PI },
    ...[R.back, R.dart, R.side, R.front, { node: 'F', angle: 0 }, L.front, L.side, L.dart, L.back].map(({ node, angle }) => ({ node, angle })),
    { node: 'B', angle: Math.PI },
  ];
  const { nodes, curves, panel: waistband } = draftWaistband(waist, band, stops, { opening: 0, topstitch: false });
  // 从后中沿腰头走到前中，后外片在省口两侧分别接到腰头。
  const names = waistband.outline.slice(0, stops.length - 1).map(({ curve }) => curve);
  const waistOf = (s: string) => {
    return s === 'R' ? names.slice(0, names.length / 2) : names.slice(names.length / 2).reverse();
  };

  const line = (name: string, chart: LegChart, path: [number, number][], from: string, to: string, fold: DraftCurve['fold'] = null) =>
    curves.set(name, { chart, path, from, to, stitch: null, lapped: false, fold });
  const straight = (a0: number, b0: number, a1: number, b1: number) =>
    Array.from({ length: PATH_SAMPLES + 1 }, (_, k): [number, number] => [a0 + ((a1 - a0) * k) / PATH_SAMPLES, b0 + ((b1 - b0) * k) / PATH_SAMPLES]);

  // 裆弧线：中线的平面与外形的交线，从前中绕过裆底到后中。两条裤腿共用，画在右腿的坐标图上
  const [right] = legs;
  const front = nodes.get('F')!, back = nodes.get('B')!;
  const around = (q: Vector3) => Math.atan2(q.z - CROTCH_CENTER.z, -(q.y - CROTCH_CENTER.y));
  const crotchAt = (gamma: number) => {
    const at = (r: number) => p.set(0, CROTCH_CENTER.y - Math.cos(gamma) * r, CROTCH_CENTER.z + Math.sin(gamma) * r);
    const r = bisect((t) => right.field(at(t).x, p.y, p.z), 0, 0.5);
    return at(r).clone();
  };
  const crotch = (from: number, to: number) => Array.from({ length: PATH_SAMPLES + 1 }, (_, k) => right.chart.coords(crotchAt(from + ((to - from) * k) / PATH_SAMPLES)));
  // 测量前腰口到后腰口的整条裆弧。交裆点由缝长确定，人体坐标的原点不在裆底。
  const start = around(front), end = around(back);
  const fork = forkAngle(crotchAt, start, end);
  nodes.set('K', crotchAt(fork));
  line('rise-front', right.chart, crotch(start, fork), 'F', 'K');
  line('rise-back', right.chart, crotch(end, fork), 'B', 'K');

  const seat = crotchAt(bisect((g) => right.chart.coords(crotchAt(g))[1], fork, end));
  const crease = (b: number) => spec.crease * ramp(b, CREASE_FROM, CREASE_FULL);
  const facings: Facing[] = [];
  const weltDarts: string[] = [];
  const blocks: LegBlock[] = [];
  const panels: DraftPanel[] = [waistband];
  legs.forEach(({ s, sign, chart, kneeAt, length }, i) => {
    const [out, inner] = [outside(sign), -outside(sign)];
    const { front, side, back, dart } = tops[i];
    const corners = { front: 0, out, back: Math.PI * Math.sign(out), in: inner };
    const hem = (from: number, to: number) => straight(from, length, to, length);
    const node = (name: string, a: number) => nodes.set(name, chart.point(a, length, new Vector3()));
    node(`HF${s}`, corners.front);
    node(`HS${s}`, corners.out);
    node(`HB${s}`, corners.back);
    node(`HI${s}`, corners.in);
    const [crotchA, crotchB] = chart.coords(nodes.get('K')!);
    line(`crease-front-${s}`, chart, straight(0, front.b, 0, length), front.node, `HF${s}`, crease);
    line(`crease-back-${s}`, chart, straight(corners.back, back.b, corners.back, length), back.node, `HB${s}`, crease);
    line(`side-${s}`, chart, straight(out, side.b, out, length), side.node, `HS${s}`);
    // 内缝从交裆点顺到膝围线，膝下与挺缝平行。
    const inseam = straight(crotchA, crotchB, inner, length).map(([, b]): [number, number] =>
      [MathUtils.lerp(crotchA, inner, MathUtils.smoothstep(b, crotchB, kneeAt)), b]);
    line(`inseam-${s}`, chart, inseam, 'K', `HI${s}`);
    line(`hem-front-in-${s}`, chart, hem(0, inner), `HF${s}`, `HI${s}`);
    line(`hem-front-out-${s}`, chart, hem(0, out), `HF${s}`, `HS${s}`);
    line(`hem-back-out-${s}`, chart, hem(corners.back, out), `HB${s}`, `HS${s}`);
    line(`hem-back-in-${s}`, chart, hem(-corners.back, inner), `HB${s}`, `HI${s}`);

    const [backIn, backToDart, dartToSide, frontOut, frontIn] = waistOf(s);
    // 后腰省缝到双嵌线袋的上沿。纸样上的两个省口共用腰头节点，两条省边共用布面顶点。
    const dartName = `dart-${s}`, tip = `tip-${s}`;
    const [a, b] = chart.coords(nodes.get(dart.node)!);
    const weltAt = back.b + WELT.depth;
    const apex = corners.back - Math.sign(out) * WELT.shift / chart.radius(weltAt);
    const depth = weltAt - WELT.height / 2;
    nodes.set(tip, chart.point(apex, depth, new Vector3()));
    weltDarts.push(dartName);
    curves.set(dartName, {
      chart, path: straight(a, b, apex, depth), from: dart.node, to: tip,
      dart: true, stitch: null, lapped: false, fold: null,
    });
    // 腰线各段从后中（右）、前中（左）走向另一头：左腿上正好反过来
    const mirrored = s === 'L';
    const o = (curve: string, reverse = false) => ({ curve, reverse });
    const marks = pocketMarks(chart, { front: 0, side: out, back: corners.back, inner }, { front: front.b, side: side.b, back: back.b });
    const fly = sign === spec.fly ? [{ path: flyPath(chart, sign, waistline), groove: false, stitched: true }] : [];
    facings.push({ panel: `front-out-${s}`, seam: `side-${s}`, width: 2 * SLANT.inset, depth: SLANT.depth, turn: SLANT.inset, topstitched: false });
    if (sign === spec.fly) facings.push({ panel: `front-in-${s}`, seam: 'rise-front', topstitched: true, ...FLY });
    const pieces: [string, DraftPanel['outline'], DraftPanel['marks']][] = [
      ['front-in', [o(frontIn, mirrored), o('rise-front'), o(`inseam-${s}`), o(`hem-front-in-${s}`, true), o(`crease-front-${s}`, true)], fly],
      ['front-out', [o(frontOut, mirrored), o(`crease-front-${s}`), o(`hem-front-out-${s}`), o(`side-${s}`, true)], marks.slant],
      ['back-out', [o(backToDart, mirrored), o(dartName), o(dartName, true), o(dartToSide, mirrored), o(`side-${s}`), o(`hem-back-out-${s}`, true), o(`crease-back-${s}`, true)], marks.backOut],
      ['back-in', [o(backIn, mirrored), o(`crease-back-${s}`), o(`hem-back-in-${s}`), o(`inseam-${s}`, true), o('rise-back', true)], marks.backIn],
    ];
    blocks.push({
      s, out, chart, kneeAt, length, crotchA, crotchB, thighAt: THIGH_LINE,
      front: [frontIn, frontOut], back: [backIn, backToDart, dartToSide], seatA: chart.coords(seat)[0],
    });
    for (const [name, outline, marks] of pieces) {
      panels.push({
        name: `${name}-${s}`,
        chart,
        outline,
        pinned: false,
        cuff: false,
        stiffness: null,
        shift: null,
        gather: null,
        marks,
        quilted: false,
      });
    }
  });
  return { nodes, curves, panels, facings, weltDarts, paper: (measure) => trouserPattern(blocks, measure) };
}

/** 在前后腰口之间按实测弧长分裆，返回交裆点对应的射线角度。 */
function forkAngle(at: (angle: number) => Vector3, start: number, end: number): number {
  const arc = Array.from({ length: PATH_SAMPLES + 1 }, (_, i) => at(MathUtils.lerp(start, end, i / PATH_SAMPLES)));
  const lengths = [0];
  for (let i = 1; i < arc.length; i++) lengths.push(lengths[i - 1] + arc[i].distanceTo(arc[i - 1]));
  const target = lengths[PATH_SAMPLES] * FRONT_RISE_SHARE;
  const j = lengths.findIndex((d) => d >= target);
  return MathUtils.lerp(start, end, (j - 1 + MathUtils.inverseLerp(lengths[j - 1], lengths[j], target)) / PATH_SAMPLES);
}

/** 门襟的明线：在前片上与前中平行地往下，最下面弯回前中 */
function flyPath(chart: LegChart, sign: number, waistline: number): [number, number][] {
  const bottom = waistline - FLY.depth;
  const path = Array.from({ length: PATH_SAMPLES + 1 }, (_, k): [number, number] => {
    const y = waistline - (FLY.depth * k) / PATH_SAMPLES;
    // 四分之一个椭圆弯回去
    const turn = ramp(bottom + FLY.turn - y, 0, FLY.turn);
    return [sign * FLY.width * Math.sqrt(1 - turn * turn), y];
  });
  const p = new Vector3();
  return path.map(([x, y]) => chart.coords(p.set(x, y, bisect((z) => chart.field(x, y, z), 0, FRONT_REACH))));
}

type Around<K extends string> = Record<K, number>;

/** 口袋。angle 为前后裤线、侧缝、内缝绕腿轴的角度，top 为腰线在那里的位置（坐标图的参数 b） */
function pocketMarks(chart: LegChart, angle: Around<'front' | 'side' | 'back' | 'inner'>, top: Around<'front' | 'side' | 'back'>): Record<'slant' | 'backOut' | 'backIn', DraftPanel['marks']> {
  const groove = { groove: true, stitched: false };
  /** 绕腿走 distance 米转过的角度 */
  const turn = (distance: number, b: number) => distance / chart.radius(b);
  const outward = Math.sign(angle.side);
  const slant: [number, number][] = [
    [angle.side - outward * turn(SLANT.inset, top.side), top.side + ((top.front - top.side) * turn(SLANT.inset, top.side)) / Math.abs(angle.side)],
    [angle.side, top.side + SLANT.depth],
  ];
  const b = top.back + WELT.depth;
  // 袋口跨在裤线两边的两片上，各画一半：上下两条嵌线与中间的开口
  const welt = (towards: number): DraftPanel['marks'] => {
    const end = angle.back + towards * turn(WELT.width / 2 - towards * outward * WELT.shift, b), [upper, lower] = [b - WELT.height / 2, b + WELT.height / 2];
    return [
      { ...groove, path: [[angle.back, upper], [end, upper], [end, lower], [angle.back, lower]] },
      { ...groove, path: [[angle.back, b], [end, b]] },
    ];
  };
  // 绕过 ±π：外侧的一片在 |a| < π 一边
  return {
    slant: [{ ...groove, path: slant }, { path: slant.map(([a, t]) => [a - outward * turn(SLANT_STITCH, t), t]), groove: false, stitched: true }],
    backOut: welt(-outward),
    backIn: welt(outward),
  };
}

/** 一条裤腿的外形：骨盆外加松量（从腰头的松量过渡到臀部的），合并从大腿根经膝到裤脚的椭圆裤管 */
function legField(spec: TrousersSpec, body: BodyShape, hip: Vector3, knee: Vector3, ankle: Vector3, waistline: number): Field {
  const { ease, waist, leg, rise } = spec;
  const axis = ankle.clone().sub(hip).normalize();
  const kneeAt = knee.clone().sub(hip).dot(axis), end = ankle.distanceTo(hip);
  // 侧缝从骨盆过渡到大腿。上端外侧半宽取自各自的骨盆，前后和内侧保留屈髋需要的余量。
  const sign = Math.sign(hip.x);
  const outward = new Vector3(-axis.y * sign, axis.x * sign, 0).normalize();
  const hipWidth = Math.min(leg.thigh[0], bisect((width) => body.distance(hip.x + sign * width, hip.y, hip.z, body.parts.trunk), 0, FRONT_REACH));
  const q = new Vector3();
  return (x, y, z) => {
    // 臀围线以下逐渐放出裆深。上面只取臀围线的截面，避免把人台的局部凹凸裁进裤片。
    const drop = Math.max(0, hip.y - y);
    const trunk = body.distance(x, hip.y - drop + rise * MathUtils.smoothstep(drop, 0, THIGH_LINE), z, body.parts.trunk) - ease;
    q.set(x, y, z).sub(hip);
    const t = q.dot(axis);
    const lower = t >= kneeAt;
    const from = lower ? leg.knee : leg.thigh, to = lower ? leg.hem : leg.knee;
    const share = lower ? ramp(t, kneeAt, end) : ramp(t, THIGH_LINE, kneeAt);
    const depth = MathUtils.lerp(from[1], to[1], share);
    q.addScaledVector(axis, -t);
    const side = q.dot(outward);
    const width = side > 0 && t < THIGH_LINE
      ? MathUtils.lerp(hipWidth, leg.thigh[0], MathUtils.smoothstep(t, 0, THIGH_LINE))
      : MathUtils.lerp(from[0], to[0], share);
    // 截面的短轴在左右方向。把前后距离折算到短轴，射线步进时不越过椭圆表面。
    const deep = q.addScaledVector(outward, -side).length();
    const tube = Math.hypot(side, (deep * width) / depth, Math.max(-t, 0) / THIGH_CAP) - width;
    // 腰头下沿到臀围线按直线放量，腰线上裤片与腰头落在同一张曲面上。
    const hipShape = smoothUnion(trunk, tube, HIP_BLEND);
    if (y <= hip.y) return hipShape;
    const top = body.distance(x, waistline, z, body.parts.trunk) - waist.ease;
    return MathUtils.lerp(top, hipShape, ramp(waistline - y, 0, waistline - hip.y));
  };
}
