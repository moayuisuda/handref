import { Quaternion, Vector3 } from 'three';

/**
 * 最小二乘旋转拟合（Horn 1987 单位四元数闭式解）：求 R 使 Σ‖R·(aᵢ − ā) − (bᵢ − b̄)‖² 最小。
 * 两组点先各自减去质心；最优四元数是 4×4 对称矩阵 N 最大特征值对应的特征向量。
 * 闭式解没有迭代法在近共面点集上收敛慢、停在半路的问题。
 */
export function fitRotation(rest: readonly Vector3[], observed: readonly Vector3[], out: Quaternion): Quaternion {
  const a = centered(rest);
  const b = centered(observed);

  // 互协方差 S[i][j] = Σ aᵢ·bⱼ
  const S = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  a.forEach((pa, k) => {
    const p = pa.toArray();
    const q = b[k].toArray();
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i * 3 + j] += p[i] * q[j];
  });
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = S;
  const N = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  const [w, x, y, z] = largestEigenvector(N);
  return out.set(x, y, z, w).normalize();
}

/** 点集的质心 */
export function centroid(points: readonly Vector3[], out = new Vector3()): Vector3 {
  out.set(0, 0, 0);
  for (const p of points) out.add(p);
  return out.divideScalar(points.length);
}

function centered(points: readonly Vector3[]): Vector3[] {
  const c = centroid(points);
  return points.map((p) => p.clone().sub(c));
}

/** 对称矩阵的最大特征值对应的特征向量（循环 Jacobi 旋转，4×4 几轮即收敛到机器精度） */
function largestEigenvector(input: number[][]): number[] {
  const n = input.length;
  const A = input.map((row) => row.slice());
  const V: number[][] = A.map((_, i) => A.map((_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 32; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (A[p][q] === 0) continue;
        // 选旋转角使 A[p][q] 归零
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p];
          const akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k];
          const aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i < n; i++) if (A[i][i] > A[best][best]) best = i;
  return V.map((row) => row[best]);
}
