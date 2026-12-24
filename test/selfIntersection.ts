/** 一条边从另一个三角形中穿过：三角形序号、边的两端，及穿过的深度（边两端离三角形所在平面的较小距离，米） */
export interface Crossing {
  triangle: number;
  edge: [number, number];
  depth: number;
}

/**
 * 布面自己穿过自己的地方：网格的每条边与每个不共用顶点的三角形求交。
 * 用均匀网格按三角形的包围盒分桶，只检查边经过的桶里的三角形
 */
export function selfCrossings(x: ArrayLike<number>, index: ArrayLike<number>): Crossing[] {
  const CELL = 0.012;
  const bucket = (v: number) => Math.floor(v / CELL) + 512;
  const buckets = new Map<number, number[]>();
  const visit = (points: number[], f: (key: number) => void) => {
    const lo = [0, 1, 2].map((k) => bucket(Math.min(...points.map((p) => x[p * 3 + k]))));
    const hi = [0, 1, 2].map((k) => bucket(Math.max(...points.map((p) => x[p * 3 + k]))));
    for (let a = lo[0]; a <= hi[0]; a++) for (let b = lo[1]; b <= hi[1]; b++) for (let c = lo[2]; c <= hi[2]; c++) f((a * 1024 + b) * 1024 + c);
  };
  for (let t = 0; t < index.length; t += 3) {
    visit([index[t], index[t + 1], index[t + 2]], (key) => {
      const list = buckets.get(key);
      if (list) list.push(t);
      else buckets.set(key, [t]);
    });
  }
  const found: Crossing[] = [];
  for (let t = 0; t < index.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const p = index[t + k], q = index[t + ((k + 1) % 3)];
      // 内部边在两侧三角形里方向相反，只取一次
      if (p > q) continue;
      const seen = new Set<number>();
      visit([p, q], (key) => {
        for (const s of buckets.get(key) ?? []) {
          if (seen.has(s)) continue;
          seen.add(s);
          const a = index[s], b = index[s + 1], c = index[s + 2];
          if (a === p || a === q || b === p || b === q || c === p || c === q) continue;
          const depth = pierce(x, p, q, a, b, c);
          if (depth > 0) found.push({ triangle: s / 3, edge: [p, q], depth });
        }
      });
    }
  }
  return found;
}

/** 线段 pq 穿过三角形 abc 时两端离平面的较小距离，不相交为 0 */
function pierce(x: ArrayLike<number>, p: number, q: number, a: number, b: number, c: number): number {
  const at = (i: number, k: number) => x[i * 3 + k];
  const sub = (i: number, j: number): V => [at(i, 0) - at(j, 0), at(i, 1) - at(j, 1), at(i, 2) - at(j, 2)];
  const n = cross(sub(b, a), sub(c, a));
  const length = Math.hypot(...n);
  if (length < 1e-12) return 0;
  const dp = dot(n, sub(p, a)) / length, dq = dot(n, sub(q, a)) / length;
  if (dp * dq >= 0) return 0;
  const t = dp / (dp - dq);
  const hit: V = [0, 1, 2].map((k) => at(p, k) + (at(q, k) - at(p, k)) * t) as V;
  const from = (i: number): V => [hit[0] - at(i, 0), hit[1] - at(i, 1), hit[2] - at(i, 2)];
  for (const [i, j] of [[a, b], [b, c], [c, a]]) if (dot(cross(sub(j, i), from(i)), n) < 0) return 0;
  return Math.min(Math.abs(dp), Math.abs(dq));
}

type V = [number, number, number];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V): V => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
