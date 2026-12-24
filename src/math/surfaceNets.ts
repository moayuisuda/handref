import type { Box3 } from 'three';

/** 符号距离场：内部为负、外部为正，零等值面即形状表面 */
export type DistanceField = (x: number, y: number, z: number) => number;

export interface SurfaceMesh {
  positions: Float32Array;
  normals: Float32Array;
  index: Uint32Array;
}

/**
 * Surface Nets：把距离场的零等值面转成三角网格。
 *   1. 在包围盒内按 cell 间距采样距离场；
 *   2. 每个跨越表面的格子放一个顶点（各棱上零点的平均），再沿梯度投影一步贴到表面上；
 *   3. 每条跨越表面的格棱，由共享它的 4 个格子的顶点连成一个四边形。
 * 顶点在相邻四边形间共享，网格是封闭的；法线取距离场梯度，比由三角形求得的更平滑。
 */
export function surfaceNets(field: DistanceField, bounds: Box3, cell: number): SurfaceMesh {
  // 外扩一格，保证表面完全落在采样网格内部
  const origin = bounds.min.clone().subScalar(cell);
  const size = bounds.max.clone().addScalar(cell).sub(origin);
  const n = [Math.ceil(size.x / cell) + 1, Math.ceil(size.y / cell) + 1, Math.ceil(size.z / cell) + 1];
  const [nx, ny, nz] = n;
  const at = (i: number, j: number, k: number) => i + nx * (j + ny * k);

  const values = new Float32Array(nx * ny * nz);
  for (let k = 0; k < nz; k++)
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) values[at(i, j, k)] = field(origin.x + i * cell, origin.y + j * cell, origin.z + k * cell);

  // ── 每个跨越表面的格子一个顶点 ──
  const cellVertex = new Int32Array((nx - 1) * (ny - 1) * (nz - 1)).fill(-1);
  const cellAt = (i: number, j: number, k: number) => i + (nx - 1) * (j + (ny - 1) * k);
  const positions: number[] = [];
  const normals: number[] = [];
  const corner = new Float32Array(8);
  const eps = cell * 0.25;
  for (let k = 0; k < nz - 1; k++)
    for (let j = 0; j < ny - 1; j++)
      for (let i = 0; i < nx - 1; i++) {
        let inside = 0;
        for (let c = 0; c < 8; c++) {
          corner[c] = values[at(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1))];
          if (corner[c] < 0) inside++;
        }
        if (inside === 0 || inside === 8) continue;

        // 12 条棱上的零点取平均（格子内的局部坐标，单位为格）
        let sx = 0, sy = 0, sz = 0, count = 0;
        for (const [a, b] of CUBE_EDGES) {
          if (corner[a] < 0 === corner[b] < 0) continue;
          const t = corner[a] / (corner[a] - corner[b]);
          sx += (a & 1) + ((b & 1) - (a & 1)) * t;
          sy += ((a >> 1) & 1) + (((b >> 1) & 1) - ((a >> 1) & 1)) * t;
          sz += ((a >> 2) & 1) + (((b >> 2) & 1) - ((a >> 2) & 1)) * t;
          count++;
        }
        let x = origin.x + (i + sx / count) * cell;
        let y = origin.y + (j + sy / count) * cell;
        let z = origin.z + (k + sz / count) * cell;

        // 沿梯度投影到零等值面（一步牛顿迭代），梯度方向即法线
        let gx = field(x + eps, y, z) - field(x - eps, y, z);
        let gy = field(x, y + eps, z) - field(x, y - eps, z);
        let gz = field(x, y, z + eps) - field(x, y, z - eps);
        const g2 = gx * gx + gy * gy + gz * gz;
        if (g2 > 0) {
          const step = (field(x, y, z) * 2 * eps) / g2;
          x -= gx * step;
          y -= gy * step;
          z -= gz * step;
          gx = field(x + eps, y, z) - field(x - eps, y, z);
          gy = field(x, y + eps, z) - field(x, y - eps, z);
          gz = field(x, y, z + eps) - field(x, y, z - eps);
        }
        const gl = Math.hypot(gx, gy, gz) || 1;
        cellVertex[cellAt(i, j, k)] = positions.length / 3;
        positions.push(x, y, z);
        normals.push(gx / gl, gy / gl, gz / gl);
      }

  // ── 每条跨越表面的格棱一个四边形 ──
  const index: number[] = [];
  const p = (v: number, axis: number) => positions[v * 3 + axis];
  for (let axis = 0; axis < 3; axis++) {
    const [u, w] = [(axis + 1) % 3, (axis + 2) % 3];
    const step = [0, 0, 0];
    step[axis] = 1;
    for (let k = 0; k < nz; k++)
      for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++) {
          const c = [i, j, k];
          // 棱的终点须在网格内，且棱两侧的格子都存在
          if (c[axis] + 1 >= n[axis] || c[u] === 0 || c[w] === 0 || c[u] >= n[u] - 1 || c[w] >= n[w] - 1) continue;
          const v0 = values[at(i, j, k)];
          const v1 = values[at(i + step[0], j + step[1], k + step[2])];
          if (v0 < 0 === v1 < 0) continue;

          // 环绕该棱的 4 个格子（依次为 (-u,-w) (0,-w) (0,0) (-u,0) 偏移）
          const quad = [[-1, -1], [0, -1], [0, 0], [-1, 0]].map(([du, dw]) => {
            const q = [i, j, k];
            q[u] += du;
            q[w] += dw;
            return cellVertex[cellAt(q[0], q[1], q[2])];
          });
          // 外法线指向距离场增大的方向：v0 在内部时沿 +axis，据此确定绕序
          const [a, b, cc, d] = v0 < 0 ? quad : [quad[0], quad[3], quad[2], quad[1]];
          // 沿较短的对角线切成两个三角形
          const diagAC = Math.hypot(p(a, 0) - p(cc, 0), p(a, 1) - p(cc, 1), p(a, 2) - p(cc, 2));
          const diagBD = Math.hypot(p(b, 0) - p(d, 0), p(b, 1) - p(d, 1), p(b, 2) - p(d, 2));
          if (diagAC <= diagBD) index.push(a, b, cc, a, cc, d);
          else index.push(a, b, d, b, cc, d);
        }
  }

  return { positions: Float32Array.from(positions), normals: Float32Array.from(normals), index: Uint32Array.from(index) };
}

/** 立方体 12 条棱的端点（角点编号的三个比特依次为 x、y、z） */
const CUBE_EDGES: readonly (readonly [number, number])[] = [
  [0, 1], [2, 3], [4, 5], [6, 7],
  [0, 2], [1, 3], [4, 6], [5, 7],
  [0, 4], [1, 5], [2, 6], [3, 7],
];
