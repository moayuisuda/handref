import { MathUtils, Vector3 } from 'three';
import type { ClothSurface } from './ClothSurface';
import type { GarmentMesh } from './pattern';

/**
 * 大衣前中的交叠：上层前片压在下层上面，边缘有厚度、翻圆。
 *
 * 模拟里两层是一整块布（扣着扣子，不会分开），两片在上层的边上相接。显示时做出层次：
 * 重叠的一带把上层垫高一层布的厚度，往外平缓地落回去；上层的边再接一条翻圆的边，落到下层的布上。
 */

/** 左右前片的交叠：上层、下层是第几片版片，重叠的宽度（米） */
export interface Lap {
  upper: number;
  under: number;
  width: number;
}

/** 上层垫高的量：一层压实的呢料（米）；边缘翻圆的宽度 */
const THICKNESS = 0.0045;
const ROLL = 0.004;
/** 翻圆的边分几段 */
const ROLL_STEPS = 4;
/** 领口处（缝进领座）从 0 垫高到位的长度；皮带压着的地方是平的，离开带身后这么长一段里恢复 */
const NECK_TAPER = 0.02;
const BELT_TAPER = 0.015;

export class FrontLap {
  /** 翻圆的边：绕边的方向每处 ROLL_STEPS + 1 个点，从上层的边到下层的布上 */
  readonly index: Uint32Array;
  readonly positions: Float32Array<ArrayBuffer>;
  readonly normals: Float32Array<ArrayBuffer>;
  /** 各点在裁片图上的坐标：同上层的边，取布面的颜色 */
  readonly uv: Float32Array;
  /** 各点的蒙皮取自边上的哪个布料曲面顶点 */
  readonly source: Uint32Array;

  /** 上层的边：各处的裁片顶点，与沿边走的前后两处（到头时是自己） */
  private readonly edge: { vertex: number; cloth: number; before: number; after: number }[];
  /** 各裁片顶点垫高到几成（0~1），不在上层的为 0；后面接上翻圆的边各点，同边上一样 */
  readonly raised: Float32Array;

  constructor(lap: Lap, { panel, belt }: GarmentMesh, surface: ClothSurface) {
    const { cut, positions } = surface;
    const height = (cloth: number) => positions[cloth * 3 + 1];
    const path = sharedEdge(surface, panel, lap);
    const neck = Math.max(...path.map((v) => height(cut.vertex[v])));
    /** 高度 y 处离皮带的边多远 */
    const fromBelt = (y: number) => (belt ? Math.abs(y - belt.spec.height) - belt.spec.width / 2 : Infinity);
    /** 高度 y 处垫高到位的比例 */
    const full = (y: number) => smoothstep(neck - y, 0, NECK_TAPER) * smoothstep(fromBelt(y), 0, BELT_TAPER);

    this.raised = new Float32Array(cut.vertex.length + path.length * (ROLL_STEPS + 1));
    for (const v of panelVertices(cut.index, panel, lap.upper)) {
      let distance = Infinity;
      for (const e of path) distance = Math.min(distance, Math.hypot(cut.uv[v * 2] - cut.uv[e * 2], cut.uv[v * 2 + 1] - cut.uv[e * 2 + 1]));
      // 重叠的宽度以内是两层，再往外同样宽的一段里落回一层
      this.raised[v] = (1 - smoothstep(distance, lap.width, 2 * lap.width)) * full(height(cut.vertex[v]));
    }

    this.edge = path.map((vertex, k) => ({ vertex, cloth: cut.vertex[vertex], before: cut.vertex[path[Math.max(k - 1, 0)]], after: cut.vertex[path[Math.min(k + 1, path.length - 1)]] }));
    const row = ROLL_STEPS + 1, count = path.length * row;
    path.forEach((v, k) => this.raised.fill(this.raised[v], cut.vertex.length + k * row, cut.vertex.length + (k + 1) * row));
    this.source = Uint32Array.from({ length: count }, (_, i) => this.edge[Math.floor(i / row)].cloth);
    this.uv = Float32Array.from({ length: count * 2 }, (_, i) => cut.uv[path[Math.floor(i / 2 / row)] * 2 + (i % 2)]);
    const index: number[] = [];
    for (let k = 0; k < path.length - 1; k++) {
      for (let j = 0; j < ROLL_STEPS; j++) {
        const a = k * row + j, b = a + row;
        index.push(a, a + 1, b, b, a + 1, b + 1);
      }
    }
    this.index = Uint32Array.from(index);
    this.positions = new Float32Array(count * 3);
    this.normals = new Float32Array(count * 3);
  }

  /** 布料曲面变了：翻圆的边跟过去 */
  update({ positions, normals }: ClothSurface): void {
    this.edge.forEach(({ vertex, cloth, before, after }, k) => {
      origin.fromArray(positions, cloth * 3);
      up.fromArray(normals, cloth * 3);
      // 沿边走时上层在左手边，右手边是往下层去的方向
      along.fromArray(positions, after * 3).sub(out.fromArray(positions, before * 3));
      out.crossVectors(along, up).normalize();
      const raised = this.raised[vertex];
      for (let j = 0; j <= ROLL_STEPS; j++) {
        const angle = (Math.PI / 2) * (j / ROLL_STEPS), o = (k * (ROLL_STEPS + 1) + j) * 3;
        const sin = Math.sin(angle), cos = Math.cos(angle);
        point.copy(origin).addScaledVector(up, THICKNESS * raised * cos).addScaledVector(out, ROLL * raised * sin).toArray(this.positions, o);
        point.copy(up).multiplyScalar(cos).addScaledVector(out, sin).toArray(this.normals, o);
      }
    });
  }

  /** 把上层垫高：positions、normals 为展开到 count 个裁片顶点的曲面 */
  raise(positions: Float32Array, normals: Float32Array, count: number): void {
    this.raised.subarray(0, count).forEach((raised, v) => {
      if (raised > 0) for (let k = v * 3; k < v * 3 + 3; k++) positions[k] += normals[k] * THICKNESS * raised;
    });
  }
}

/** 第 piece 片的裁片顶点（细分后的第 t 个三角形属于第 panel[t / 4] 片） */
function panelVertices(index: Uint32Array, panel: Uint8Array, piece: number): Set<number> {
  return new Set(index.filter((_, corner) => panel[Math.floor(corner / 12)] === piece));
}

/** 两片相接的边上、上层这一片的裁片顶点，依次排列：沿着走时上层的布在左手边（逆时针的三角形） */
function sharedEdge({ cut: { index, vertex } }: ClothSurface, panel: Uint8Array, { upper, under }: Lap): number[] {
  const below = new Set([...panelVertices(index, panel, under)].map((v) => vertex[v]));
  const next = new Map<number, number>();
  const sides = new Map<string, [number, number]>();
  for (let corner = 0; corner < index.length; corner++) {
    if (panel[Math.floor(corner / 12)] !== upper) continue;
    const a = index[corner], b = index[corner % 3 === 2 ? corner - 2 : corner + 1];
    if (!below.has(vertex[a]) || !below.has(vertex[b])) continue;
    // 两侧各有一个三角形的边在片内，不是轮廓
    if (!sides.delete(`${b},${a}`)) sides.set(`${a},${b}`, [a, b]);
  }
  for (const [a, b] of sides.values()) next.set(a, b);
  const ends = new Set(next.values());
  const path = [[...next.keys()].find((v) => !ends.has(v))!];
  for (let v = next.get(path[0]); v !== undefined; v = next.get(v)) path.push(v);
  return path;
}

const { smoothstep } = MathUtils;
const origin = new Vector3();
const up = new Vector3();
const along = new Vector3();
const out = new Vector3();
const point = new Vector3();
