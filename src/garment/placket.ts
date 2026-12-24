import { Vector3 } from 'three';
import { vertexNormals } from '../math/normals';
import type { TopSpec } from './garments';

/** 钮扣和竖扣眼共用的成衣尺寸（米）。扣脚通过扣眼，扣面留在外片上。 */
export const BUTTON_RADIUS = 0.0055;
export const BUTTON_THICKNESS = 0.0022;
/** 叠合的两道门襟放松时的中面间距、压实间距和扣脚留给布的长度（米）。 */
export const PLACKET_GAP = 0.0034;
export const COMPRESSED_GAP = 0.001;
export const SHANK_LENGTH = 0.0014;
export const SHANK_RADIUS = 0.0007;
export const SLOT_RADIUS = 0.0013;
export const SLOT_HALF = BUTTON_RADIUS + 0.001 - SLOT_RADIUS;

/** 沿下摆到领口采样的一行，横向按人体空间 x 从小到大。 */
export interface ButtonRow {
  center: number;
  minus: number;
  plus: number;
}

/** 内片钉扣点、外片扣眼中心，以及决定扣眼局部坐标系的四邻点。 */
export interface Fastener extends ButtonRow {
  button: number;
  /** 两片门襟各自的自由边，用于确定解扣时拨开布料的方向。 */
  eyeEdge: number;
  buttonEdge: number;
  below: number;
  above: number;
}

export interface Placket {
  vertices: number[];
  buttonRows: ButtonRow[];
}

/** 两层纸样在同一个坐标图上生成。只在穿衣前分层，随后的间距由布面接触和纽扣决定。 */
export function assemblePlacket(
  spec: TopSpec, heights: number[], points: Vector3[], index: Uint32Array, left: Placket, right: Placket,
): { fasteners: Fastener[]; overlap: Uint32Array } {
  const [outer, inner] = spec.figure === 'male' ? [left, right] : [right, left];
  const rows = outer.buttonRows;
  const fasteners = heights.map((y) => {
    let best = 1;
    const distance = (i: number) => Math.abs(points[rows[i].center].y - y);
    for (let i = 2; i < rows.length - 1; i++) if (distance(i) < distance(best)) best = i;
    const eye = rows[best], base = inner.buttonRows[best];
    return {
      ...eye, button: base.center, below: rows[best - 1].center, above: rows[best + 1].center,
      eyeEdge: outer === left ? eye.minus : eye.plus,
      buttonEdge: inner === left ? base.minus : base.plus,
    };
  });

  // 向外层的衣身与领座延伸几排网格，使两层在最初的碰撞检测前已有厚度，且缝线处没有台阶。
  const x = new Float32Array(points.length * 3);
  points.forEach((p, i) => p.toArray(x, i * 3));
  const normals = vertexNormals(x, index, new Float32Array(x.length));
  const rings = Math.ceil(spec.closing.width / spec.cell);
  const weights = new Uint8Array(points.length);
  for (const v of outer.vertices) weights[v] = rings;
  for (let level = rings; level > 1; level--) {
    for (let t = 0; t < index.length; t += 3) {
      const a = index[t], b = index[t + 1], c = index[t + 2];
      if (Math.max(weights[a], weights[b], weights[c]) !== level) continue;
      for (const v of [a, b, c]) if (!weights[v]) weights[v] = level - 1;
    }
  }
  const normal = new Vector3();
  weights.forEach((level, i) => {
    if (level) points[i].addScaledVector(normal.fromArray(normals, i * 3), PLACKET_GAP * level / rings);
  });
  return { fasteners, overlap: Uint32Array.from([...outer.vertices, ...inner.vertices]) };
}
