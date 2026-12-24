import { Matrix4, Quaternion, Vector3 } from 'three';
import { vertexNormals } from '../math/normals';
import type { BodyShape } from '../torso/bodyShape';
import { COLLAR_STIFFNESS } from './draft';
import { flatten } from './panelMesh';
import { TETHER, type GarmentMesh } from './pattern';
import { COLLAR_AROUND, COLLAR_ROLL, COLLAR_ROW, skinWeights, type SkinnedTrim } from './trims';

/** 领面与衣身共用同一套布料解算。显示网格保留卷边、厚度和明线，按领面各处的局部坐标系随布面转动。 */
export class CollarFit {
  readonly positions: Float32Array;
  readonly normals: Float32Array<ArrayBuffer>;
  readonly grid: number[] = [];
  readonly rows: number;
  private readonly frames: { at: Vector3; inverse: Quaternion; rotation: Quaternion }[];
  private readonly samples: { corners: number[]; weights: number[]; offset: Vector3 }[];
  private readonly across = new Vector3();
  private readonly down = new Vector3();
  private readonly normal = new Vector3();
  private readonly basis = new Matrix4();

  constructor(readonly trim: SkinnedTrim, seam: readonly number[], cloth: Float32Array, cell: number) {
    const count = (COLLAR_AROUND + 1) * COLLAR_ROW;
    const middle = (v: number) => new Vector3().fromArray(trim.positions, 3 * v)
      .lerp(new Vector3().fromArray(trim.positions, 3 * (v + count)), 0.5);
    // 领座上沿就是完整的翻折线，两个端点也参与缝合。
    const columns = seam.length - 1;
    const back = COLLAR_AROUND / 2 * COLLAR_ROW;
    const depth = Math.round(middle(back).distanceTo(middle(back + COLLAR_ROW - 1)) / cell);
    this.rows = depth + 1;
    // 卷边的半径比布料网格小，作为折线的弯曲静止角处理。其余行分布在领面上。
    const at = (i: number, j: number) => {
      const x = i / columns * COLLAR_AROUND;
      const y = j === 0 ? 0 : COLLAR_ROLL + j / depth * (COLLAR_ROW - 1 - COLLAR_ROLL);
      const sample = (c: number) => middle(c * COLLAR_ROW + Math.floor(y))
        .lerp(middle(c * COLLAR_ROW + Math.ceil(y)), y % 1);
      return sample(Math.floor(x)).lerp(sample(Math.ceil(x)), x % 1);
    };
    this.frames = [];
    let next = cloth.length / 3;
    for (let i = 0; i <= columns; i++) {
      const root = seam[i];
      const shift = new Vector3().fromArray(cloth, 3 * root).sub(at(i, 0));
      for (let j = 0; j <= depth; j++) {
        this.grid.push(j === 0 ? root : next++);
        this.frames.push({ at: at(i, j).addScaledVector(shift, 1 - j / depth), inverse: new Quaternion(), rotation: new Quaternion() });
      }
    }
    this.frames.forEach((f, i) => this.orientation(i, f.inverse).invert());
    this.samples = Array.from(trim.middle, (v, k) => {
      const x = Math.floor(v / COLLAR_ROW) / COLLAR_AROUND * columns;
      const y = Math.max(0, v % COLLAR_ROW - COLLAR_ROLL) / (COLLAR_ROW - 1 - COLLAR_ROLL) * depth;
      const i = Math.min(Math.floor(x), columns - 1), j = Math.min(Math.floor(y), depth - 1);
      const a = i * this.rows + j, b = a + this.rows;
      const u = x - i, w = y - j;
      const corners = [a, b, a + 1, b + 1];
      const weights = [(1 - u) * (1 - w), u * (1 - w), (1 - u) * w, u * w];
      const offset = new Vector3().fromArray(trim.positions, 3 * k);
      // 把卷边的中心缝到实际缝线上，沿领面向自由边逐渐放掉缝合时的位移。
      const join = new Vector3().lerpVectors(this.frames[i * this.rows].at, this.frames[(i + 1) * this.rows].at, u);
      offset.addScaledVector(join.sub(middle(v - v % COLLAR_ROW)), 1 - y / depth);
      corners.forEach((c, l) => offset.addScaledVector(this.frames[c].at, -weights[l]));
      return { corners, weights, offset };
    });
    this.positions = trim.positions.slice();
    this.normals = new Float32Array(this.positions.length);
  }

  /** 领面和领底都抓在共同的中层网格上。 */
  influences(v: number, add: (vertex: number, weight: number) => void): void {
    const { corners, weights } = this.samples[v];
    corners.forEach((corner, k) => add(this.grid[corner], weights[k]));
  }

  /** 缝线复用领座顶点，其余顶点、三角形和裁片坐标追加到求解网格，原版型可继续复用。 */
  sew(mesh: GarmentMesh, body: BodyShape) {
    const { rows, grid, frames } = this;
    const points = frames.map((f) => f.at);
    const extra = points.filter((_, k) => k % rows !== 0);
    const xyz = Float32Array.from(extra.flatMap((p) => p.toArray()));
    const skin = skinWeights(xyz, body);
    // 领面外沿比缝线长。用两条弧长和后中领宽确定展开扇形，再按三角形的真实边长展平。
    const columns = grid.length / rows - 1;
    const arc = (j: number) => {
      let length = 0;
      for (let i = j; i + rows < grid.length; i += rows) length += points[i].distanceTo(points[i + rows]);
      return length;
    };
    const back = Math.floor(columns / 2) * rows;
    const width = points[back].distanceTo(points[back + rows - 1]);
    const inner = arc(0);
    const angle = (arc(rows - 1) - inner) / width;
    const uv: number[] = [], triangles: number[] = [];
    for (let a = 0; a < grid.length; a++) {
      const i = Math.floor(a / rows), j = a % rows;
      const t = angle * (i / columns - 0.5);
      const radius = inner / angle + points[a - j].distanceTo(points[a]);
      uv.push(radius * Math.sin(t), radius * Math.cos(t));
      const b = a + rows;
      if (b >= grid.length || j === rows - 1) continue;
      // 两侧领尖的裁片向相反方向倾斜。沿短对角线剖分，避免某一侧出现狭长的三角形。
      if (points[a].distanceToSquared(points[b + 1]) < points[b].distanceToSquared(points[a + 1])) {
        triangles.push(a, b, b + 1, a, b + 1, a + 1);
      } else {
        triangles.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    const flat = flatten({ uv, triangles }, points);
    const { cut } = mesh;
    return {
      ...mesh,
      anchors: Float32Array.from([...mesh.anchors, ...xyz]),
      leash: Float32Array.from([...mesh.leash, ...extra.map(() => TETHER)]),
      positions: Float32Array.from([...mesh.positions, ...xyz]),
      index: Uint32Array.from([...mesh.index, ...triangles.map((v) => grid[v])]),
      cut: {
        vertex: Uint32Array.from([...cut.vertex, ...grid]),
        index: Uint32Array.from([...cut.index, ...triangles.map((v) => v + cut.vertex.length)]),
        uv: Float32Array.from([...cut.uv, ...flat]),
      },
      gather: Float32Array.from([...mesh.gather, ...grid.map(() => 1)]),
      stiffness: Float32Array.from([...mesh.stiffness, ...new Array(triangles.length / 3).fill(COLLAR_STIFFNESS)]),
      panel: Uint8Array.from([...mesh.panel, ...new Array(triangles.length / 3).fill(mesh.sheet.outlines.indexOf(this.trim.outline))]),
      pinned: Uint8Array.from([...mesh.pinned, ...extra.map(() => 0)]),
      cuff: Uint8Array.from([...mesh.cuff, ...extra.map(() => 0)]),
      clearance: Float32Array.from([...mesh.clearance, ...extra.map((p) => body.distance(p.x, p.y, p.z))]),
      joints: Uint16Array.from([...mesh.joints, ...skin.joints]),
      weights: Float32Array.from([...mesh.weights, ...skin.weights]),
    };
  }

  private orientation(k: number, out: Quaternion): Quaternion {
    const { frames, rows, across, down, normal } = this;
    const j = k % rows;
    across.subVectors(frames[k + rows < frames.length ? k + rows : k].at, frames[k < rows ? k : k - rows].at).normalize();
    down.subVectors(frames[j === rows - 1 ? k : k + 1].at, frames[j === 0 ? k : k - 1].at);
    normal.crossVectors(across, down).normalize();
    down.crossVectors(normal, across);
    return out.setFromRotationMatrix(this.basis.makeBasis(across, down, normal));
  }

  update(x: Float32Array): void {
    const { frames, grid, positions } = this;
    frames.forEach((f, k) => f.at.fromArray(x, 3 * grid[k]));
    frames.forEach((f, k) => this.orientation(k, f.rotation).multiply(f.inverse));
    const p = new Vector3(), q = new Vector3();
    this.samples.forEach(({ corners, weights, offset }, v) => {
      p.setScalar(0);
      for (let i = 0; i < 4; i++) {
        const f = frames[corners[i]];
        p.addScaledVector(q.copy(offset).applyQuaternion(f.rotation).add(f.at), weights[i]);
      }
      p.toArray(positions, 3 * v);
    });
    vertexNormals(positions, this.trim.index, this.normals);
  }
}
