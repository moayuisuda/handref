import { Vector3 } from 'three';
import { vertexNormals } from '../math/normals';
import type { DraftPanel } from './draft';
import type { ClothPanel, Sewn } from './panelMesh';
import { PLACKET_GAP } from './placket';

/** 里片从面布的腰口和指定缝线交点起裁，底部沿圆弧收回。 */
export interface Facing {
  panel: string;
  seam: string;
  width: number;
  depth: number;
  turn: number;
  /** 袋布下沿自由，门襟贴边沿明线缝合。 */
  topstitched: boolean;
}

/** 按三角形中心取完整单元，不在面布上插入窄三角形。 */
function cutCells({ uv, triangles, vertices }: ClothPanel, start: number, { width, depth, turn }: Facing) {
  const corner = 2 * vertices.indexOf(start);
  const faces: number[][] = [];
  for (let i = 0; i < triangles.length; i += 3) {
    const face = triangles.slice(i, i + 3);
    const center = (axis: number) => face.reduce((sum, v) => sum + uv[2 * v + axis], 0) / 3 - uv[corner + axis];
    const x = center(0), y = center(1);
    if (Math.hypot(x / width, Math.max(0, y - depth + turn) / turn) <= 1) faces.push(face);
  }
  return faces;
}

/** 内部有向边两两相消，剩下的边围出要压线的轮廓。 */
function stitchRim(faces: number[][], vertices: number[], fixed: Set<number>) {
  const rim = new Set<number>();
  const n = vertices.length;
  for (const face of faces) {
    for (let i = 0; i < 3; i++) {
      const a = face[i], b = face[(i + 1) % 3];
      if (!rim.delete(b * n + a)) rim.add(a * n + b);
    }
  }
  for (const edge of rim) fixed.add(vertices[edge % n]);
}

/** 里片与面布共用纸样经纬和边长，初始分层沿面法线，穿上后由碰撞保持间距。 */
export function cutFacings(sewn: Sewn, draft: { panels: DraftPanel[]; facings: Facing[] }, outer: { positions: Float32Array; index: Uint32Array }) {
  const { positions, index } = outer;
  const normals = vertexNormals(positions, index, new Float32Array(positions.length));
  const overlap = new Set<number>();
  const points = [...sewn.points];
  const panels: ClothPanel[] = [...sewn.panels];
  const normal = new Vector3();
  for (const facing of draft.facings) {
    const piece = sewn.panels[draft.panels.findIndex((p) => p.name === facing.panel)];
    const stitch = sewn.curves.get(facing.seam)!;
    const { vertices, uv } = piece;
    const faces = cutCells(piece, stitch[0], facing);
    const fixed = new Set(stitch);
    if (facing.topstitched) stitchRim(faces, vertices, fixed);
    const attached = (v: number) => fixed.has(vertices[v]) || sewn.pinned.has(vertices[v]);
    // 三点都已缝住时没有独立布面，重叠的三角形不能再参与自碰撞。
    const corners = faces.filter((face) => !face.every(attached)).flat();
    const source = [...new Set(corners)];
    const local = new Map(source.map((v, i) => [v, i]));
    const ids = source.map((v) => {
      const original = vertices[v];
      overlap.add(original);
      if (attached(v)) return original;
      const copy = points.length;
      points.push(points[original].clone().addScaledVector(normal.fromArray(normals, original * 3), -PLACKET_GAP));
      overlap.add(copy);
      return copy;
    });
    panels.push({
      vertices: ids, triangles: corners.map((v) => local.get(v)!),
      uv: Float32Array.from(source.flatMap((v) => [uv[2 * v], uv[2 * v + 1]])),
      gather: source.map((v) => piece.gather[v]), stiffness: source.map((v) => piece.stiffness[v]),
    });
  }
  return { points, panels, overlap: Uint32Array.from(overlap) };
}
