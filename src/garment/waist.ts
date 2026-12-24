import { Vector3 } from 'three';
import type { BodyShape } from '../torso/bodyShape';
import { TorsoChart, type Field } from './charts';
import { BAND_STIFFNESS, type DraftCurve, type DraftPanel } from './draft';
import type { WaistSpec } from './garments';

/** 腰头（裤腰、裙腰）：绕腰一圈的带子，衬了衬布，固定在人台上；后中一道缝，另有一处开口 */

const TAU = 2 * Math.PI;
const SAMPLES = 192;
const BAND = 'waistband';

/** 腰头所在的曲面：腰外加松量 */
export const waistChart = ({ ease }: WaistSpec, body: BodyShape): TorsoChart => {
  const field: Field = (x, y, z) => body.distance(x, y, z, body.parts.trunk) - ease;
  return new TorsoChart(field);
};

/**
 * 画出腰头。stops：下沿上的各个节点（从后中起绕一圈，角度从 −π 递增到 π，首尾都是后中），相邻两个之间是一条线 waist-0、waist-1……
 * 裤片缝在这些线上；裙子整圈用一条线。opening 为开口处（上层的一端盖在下层上）的角度；topstitch：上下压明线
 */
export function draftWaistband(waist: WaistSpec, chart: TorsoChart, stops: { node: string; angle: number }[], { opening, topstitch }: { opening: number; topstitch: boolean }) {
  const nodes = new Map<string, Vector3>();
  const curves = new Map<string, DraftCurve>();
  const plain = { chart, stitch: topstitch ? BAND : null, lapped: false, fold: null };
  const bottom = waist.top - waist.width;
  const ring = (from: number, to: number, height: number) => {
    const count = Math.max(Math.ceil((SAMPLES * (to - from)) / TAU), 4);
    return Array.from({ length: count + 1 }, (_, k): [number, number] => [from + ((to - from) * k) / count, height]);
  };
  for (const { node, angle } of stops) nodes.set(node, chart.point(angle, bottom, new Vector3()));
  const back = stops[0].node;
  nodes.set('waist-top', chart.point(-Math.PI, waist.top, new Vector3()));
  const lower = stops.slice(1).map(({ node, angle }, k) => {
    const name = `waist-${k}`;
    curves.set(name, { ...plain, path: ring(stops[k].angle, angle, bottom), from: stops[k].node, to: node });
    return { curve: name, reverse: false };
  });
  curves.set('waist-end', { ...plain, stitch: null, path: [[-Math.PI, bottom], [-Math.PI, waist.top]], from: back, to: 'waist-top' });
  curves.set('waist-top', { ...plain, path: ring(-Math.PI, Math.PI, waist.top), from: 'waist-top', to: 'waist-top' });
  const panel: DraftPanel = {
    name: BAND,
    chart,
    outline: [...lower, { curve: 'waist-end', reverse: false }, { curve: 'waist-top', reverse: true }, { curve: 'waist-end', reverse: true }],
    pinned: true,
    cuff: false,
    stiffness: () => BAND_STIFFNESS,
    shift: null,
    gather: null,
    marks: [{ path: [[opening, bottom], [opening, waist.top]], groove: true, stitched: false }],
    quilted: false,
  };
  return { nodes, curves, panel };
}
