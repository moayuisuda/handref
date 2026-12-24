import { Vector3 } from 'three';
import type { SurfaceMesh } from './surfaceNets';

/** 平切：去掉 dot(p - point, normal) > 0 的一侧 */
export interface Cut {
  point: Vector3;
  normal: Vector3;
}

/**
 * 把封闭的网格沿平面切开并封口。切口恰好落在平面上，与侧面成一道直角棱；
 * 网格化采样（surfaceNets）分辨不出比格子小的棱角，直接对切过的距离场采样，切口的边缘会成锯齿。
 * 每圈切口按凸的处理（从中心向四周连三角形）
 */
export function clipMesh({ positions, normals, index }: SurfaceMesh, { point, normal }: Cut): SurfaceMesh {
  const side = new Float64Array(positions.length / 3);
  for (let v = 0; v < side.length; v++) {
    side[v] = (positions[v * 3] - point.x) * normal.x + (positions[v * 3 + 1] - point.y) * normal.y + (positions[v * 3 + 2] - point.z) * normal.z;
  }
  const outPositions: number[] = [], outNormals: number[] = [], outIndex: number[] = [];
  const add = (p: Vector3, n: Vector3) => {
    outPositions.push(p.x, p.y, p.z);
    outNormals.push(n.x, n.y, n.z);
    return outPositions.length / 3 - 1;
  };

  const kept = new Map<number, number>();
  const keep = (v: number) => {
    if (!kept.has(v)) kept.set(v, add(new Vector3().fromArray(positions, v * 3), new Vector3().fromArray(normals, v * 3)));
    return kept.get(v)!;
  };
  // 网格的边与平面的交点，两侧的三角形共用
  const crossings = new Map<number, number>();
  const cross = (a: number, b: number) => {
    const [i, j] = a < b ? [a, b] : [b, a];
    const key = i * side.length + j;
    if (!crossings.has(key)) {
      const t = side[i] / (side[i] - side[j]);
      const at = (values: Float32Array) => new Vector3().fromArray(values, i * 3).lerp(new Vector3().fromArray(values, j * 3), t);
      crossings.set(key, add(at(positions), at(normals).normalize()));
    }
    return crossings.get(key)!;
  };

  /** 切口上的边：一端 → 另一端，方向与相邻的侧面三角形相同 */
  const rim = new Map<number, number>();
  for (let t = 0; t < index.length; t += 3) {
    const polygon: number[] = [];
    let from = -1, to = -1;
    for (let k = 0; k < 3; k++) {
      const a = index[t + k], b = index[t + ((k + 1) % 3)];
      const inside = side[a] < 0;
      if (inside) polygon.push(keep(a));
      if (inside === side[b] < 0) continue;
      const c = cross(a, b);
      polygon.push(c);
      // 从里面走到外面的交点是切口边的起点，走回里面的是终点
      if (inside) from = c;
      else to = c;
    }
    for (let k = 2; k < polygon.length; k++) outIndex.push(polygon[0], polygon[k - 1], polygon[k]);
    if (from >= 0) rim.set(from, to);
  }

  // 封口：每圈另取一份顶点（法线为平面的法线）；切口边在盖子上的方向与在侧面上相反
  while (rim.size > 0) {
    const loop: number[] = [];
    for (let v = rim.keys().next().value!; rim.has(v); ) {
      loop.push(v);
      const next = rim.get(v)!;
      rim.delete(v);
      v = next;
    }
    const points = loop.map((v) => new Vector3().fromArray(outPositions, v * 3));
    const center = add(points.reduce((sum, p) => sum.add(p), new Vector3()).divideScalar(points.length), normal);
    const ring = points.map((p) => add(p, normal));
    ring.forEach((v, k) => outIndex.push(center, ring[(k + 1) % ring.length], v));
  }
  return { positions: Float32Array.from(outPositions), normals: Float32Array.from(outNormals), index: Uint32Array.from(outIndex) };
}
