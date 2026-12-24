import { MathUtils, ShapeUtils, Vector2, Vector3 } from 'three';
import { vertexNormals } from '../math/normals';
import type { ClothSurface } from './ClothSurface';
import { bindPoint, triangulatePoints } from './panelMesh';
import type { GarmentMesh } from './pattern';
import { SHANK_LENGTH, SHANK_RADIUS, SLOT_HALF, SLOT_RADIUS, type Fastener } from './placket';

/** 扣眼的两个半圆端点，尺寸与扣脚碰撞求解一致。 */
const rim: Vector2[] = [];
for (const side of [1, -1]) {
  rim.push(new Vector2(side * SLOT_RADIUS, 0));
  for (let i = 0; i <= 8; i++) {
    const a = i * Math.PI / 8;
    rim.push(new Vector2(side * SLOT_RADIUS * Math.cos(a), side * (SLOT_HALF + SLOT_RADIUS * Math.sin(a))));
  }
}

/** 在细分曲面上挖掉每个扣眼中心的一圈三角形，沿孔边重新剖分。中心仍用作求解和定位的参考点。 */
export class Buttonholes {
  readonly index: Uint32Array;
  readonly uv: Float32Array;
  readonly source: Uint32Array;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  private readonly fasteners: Fastener[];
  private readonly buttons: Uint32Array;
  private readonly exits: Float32Array;
  private readonly axes: Float32Array;
  private readonly bindings: ReturnType<typeof bindPoint>[] = [];
  private readonly patch: { index: Uint32Array; outer: number[]; positions: Float32Array; normals: Float32Array<ArrayBuffer> };

  constructor(
    { buttons, fasteners, cut: coarse }: GarmentMesh,
    { cut }: ClothSurface,
    private readonly open: ReadonlySet<number>,
  ) {
    this.fasteners = fasteners;
    this.buttons = buttons;
    this.exits = new Float32Array(buttons.length * 3);
    this.axes = new Float32Array(buttons.length * 3);
    const rings = new Map([...buttons].map((c) => [c, { edges: new Map<number, number>(), faces: [] as number[] }]));
    const index: number[] = [], uv: number[] = [], source: number[] = [];
    const { index: faces, vertex } = cut;
    const point = (v: number) => new Vector2().fromArray(cut.uv, v * 2);
    // 一个扣眼可能跨过第一圈细分边。沿原网格的对边和细分中点取完整外圈，保留与邻面的共边。
    for (let t = 0; t < coarse.index.length; t += 3) {
      let i = 0;
      while (i < 3 && !rings.has(coarse.index[t + i])) i++;
      if (i === 3) {
        for (let j = 0; j < 12; j++) index.push(faces[4 * t + j]);
        continue;
      }
      const ring = rings.get(coarse.index[t + i])!;
      ring.faces.push(...faces.subarray(4 * t, 4 * t + 12));
      const a = (i + 1) % 3, b = (i + 2) % 3;
      const mid = faces[4 * t + 3 * a + 1];
      ring.edges.set(coarse.index[t + a], mid).set(mid, coarse.index[t + b]);
    }
    const start = index.length;
    buttons.forEach((c, i) => {
      const { edges, faces: patchFaces } = rings.get(c)!;
      const ids = [edges.keys().next().value!];
      while (ids.length < edges.size) ids.push(edges.get(ids[ids.length - 1])!);
      const outline = ids.map(point);
      const center = point(c);
      const along = point(vertex.indexOf(fasteners[i].above)).sub(point(vertex.indexOf(fasteners[i].below))).normalize();
      const across = new Vector2(along.y, -along.x);
      const hole = rim.map(({ x, y }) => {
        const p = center.clone().addScaledVector(across, x).addScaledVector(along, y);
        // 孔沿落在弯曲的门襟上，沿纸样绑定到开孔前的细分面。刚性的切平面会在领口穿到里襟下。
        const hit = bindPoint(patchFaces, cut.uv, p.x, p.y);
        this.bindings.push({ ...hit, a: vertex[hit.a], b: vertex[hit.b], c: vertex[hit.c] });
        ids.push(vertex.length + source.length);
        source.push(vertex[c]);
        uv.push(p.x, p.y);
        return p;
      });
      const reverse = ShapeUtils.isClockWise(outline);
      // 约束孔沿和外圈边，避免跨过整块门襟的细长三角形把扣点拉出一道尖棱。
      const points = [...outline, ...hole].flatMap(({ x, y }) => [x, y]);
      const { triangles } = triangulatePoints(points, outline.length, '扣眼', hole.length);
      for (let t = 0; t < triangles.length; t += 3) {
        const a = triangles[t], b = triangles[t + 1], d = triangles[t + 2];
        index.push(ids[a], ids[reverse ? d : b], ids[reverse ? b : d]);
      }
    });
    this.index = Uint32Array.from(index);
    this.uv = Float32Array.from(uv);
    this.source = Uint32Array.from(source);
    // 只保留开孔重剖的三角形，局部编号先放孔沿、再放外围布面，用于按真实坡度重算法线。
    const outer: number[] = [];
    const patchIndex = this.index.subarray(start).map((v) => {
      if (v >= vertex.length) return v - vertex.length;
      const id = outer.indexOf(vertex[v]);
      return source.length + (id < 0 ? outer.push(vertex[v]) - 1 : id);
    });
    const size = (source.length + outer.length) * 3;
    this.patch = { index: patchIndex, outer, positions: new Float32Array(size), normals: new Float32Array(size) };
    this.positions = this.patch.positions.subarray(0, source.length * 3);
    this.normals = this.patch.normals.subarray(0, source.length * 3);
  }

  /** 孔心不再属于任何三角形，用它把扣脚穿出的位置同步到主线程。 */
  placeButtons(positions: Float32Array, normals: Float32Array): void {
    this.buttons.forEach((v, i) => {
      positions.set(this.exits.subarray(3 * i, 3 * i + 3), 3 * v);
      normals.set(this.axes.subarray(3 * i, 3 * i + 3), 3 * v);
    });
  }

  update({ positions, normals }: ClothSurface): void {
    const center = new Vector3(), along = new Vector3(), normal = new Vector3(), across = new Vector3(), p = new Vector3();
    let offset = 0;
    for (const { a, b, c, wa, wb, wc } of this.bindings) {
      for (let k = 0; k < 3; k++) this.positions[offset++] = wa * positions[3 * a + k] + wb * positions[3 * b + k] + wc * positions[3 * c + k];
    }
    for (const [i, f] of this.fasteners.entries()) {
      center.fromArray(positions, 3 * f.center);
      normal.fromArray(normals, 3 * f.center);
      along.fromArray(positions, 3 * f.above).sub(p.fromArray(positions, 3 * f.below));
      across.crossVectors(along, normal).normalize();
      along.crossVectors(normal, across);
      p.fromArray(positions, 3 * f.button);
      if (this.open.has(f.button)) {
        // 扣眼留在外襟，扣脚沿里襟法线竖起，随钉扣点移动。
        normal.fromArray(normals, 3 * f.button);
        p.addScaledVector(normal, SHANK_LENGTH);
      } else {
        // 扣上时沿扣眼滑动，扣脚的投影不能越过孔沿。
        p.sub(center).projectOnPlane(normal);
        const slide = MathUtils.clamp(p.dot(along), -SLOT_HALF, SLOT_HALF);
        p.addScaledVector(along, -slide).clampLength(0, SLOT_RADIUS - SHANK_RADIUS);
        p.addScaledVector(along, slide).add(center);
      }
      p.toArray(this.exits, 3 * i);
      normal.toArray(this.axes, 3 * i);
    }
    const { patch } = this;
    for (const v of patch.outer) {
      p.fromArray(positions, 3 * v).toArray(patch.positions, offset);
      offset += 3;
    }
    vertexNormals(patch.positions, patch.index, patch.normals);
  }
}
