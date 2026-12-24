/**
 * 平面点集的 Delaunay 三角剖分（Bowyer–Watson 逐点插入）：points 每两个数一个点，返回三角形的顶点下标（逆时针）。
 * 用于把版片（平面多边形内均匀分布的点）剖分成三角网格；点数几百到几千，O(n·k) 的朴素实现足够。
 */
export function delaunay(points: ArrayLike<number>): Uint32Array {
  const n = points.length / 2;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    minX = Math.min(minX, points[i * 2]);
    maxX = Math.max(maxX, points[i * 2]);
    minY = Math.min(minY, points[i * 2 + 1]);
    maxY = Math.max(maxY, points[i * 2 + 1]);
  }
  // 包住全部点的超级三角形，三个顶点编号 n、n+1、n+2，剖分完再去掉与它相连的三角形
  const size = Math.max(maxX - minX, maxY - minY) * 20;
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const x = Float64Array.from({ length: n + 3 }, (_, i) => (i < n ? points[i * 2] : 0));
  const y = Float64Array.from({ length: n + 3 }, (_, i) => (i < n ? points[i * 2 + 1] : 0));
  [x[n], y[n]] = [cx - size, cy - size];
  [x[n + 1], y[n + 1]] = [cx + size, cy - size];
  [x[n + 2], y[n + 2]] = [cx, cy + size];

  /** 三角形：顶点与外接圆（圆心、半径平方） */
  interface Triangle {
    a: number;
    b: number;
    c: number;
    ox: number;
    oy: number;
    r2: number;
  }
  const make = (a: number, b: number, c: number): Triangle => {
    const ax = x[a], ay = y[a], bx = x[b], by = y[b], qx = x[c], qy = y[c];
    const d = 2 * (ax * (by - qy) + bx * (qy - ay) + qx * (ay - by));
    const a2 = ax * ax + ay * ay, b2 = bx * bx + by * by, c2 = qx * qx + qy * qy;
    const ox = (a2 * (by - qy) + b2 * (qy - ay) + c2 * (ay - by)) / d;
    const oy = (a2 * (qx - bx) + b2 * (ax - qx) + c2 * (bx - ax)) / d;
    return { a, b, c, ox, oy, r2: (ax - ox) ** 2 + (ay - oy) ** 2 };
  };
  let triangles: Triangle[] = [make(n, n + 1, n + 2)];
  // 按坐标排序插入：新点的空腔都在最近插入的三角形附近，朴素扫描也快不少
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => x[i] - x[j] || y[i] - y[j]);
  for (const p of order) {
    const px = x[p], py = y[p];
    const kept: Triangle[] = [];
    /** 空腔的边界：被删去的三角形中只出现一次的边 */
    const boundary = new Map<number, [number, number]>();
    const key = (u: number, v: number) => (u < v ? u * 1048576 + v : v * 1048576 + u);
    for (const t of triangles) {
      if ((px - t.ox) ** 2 + (py - t.oy) ** 2 >= t.r2) {
        kept.push(t);
        continue;
      }
      for (const [u, v] of [[t.a, t.b], [t.b, t.c], [t.c, t.a]] as const) {
        const k = key(u, v);
        if (boundary.has(k)) boundary.delete(k);
        else boundary.set(k, [u, v]);
      }
    }
    for (const [u, v] of boundary.values()) kept.push(make(u, v, p));
    triangles = kept;
  }
  const out: number[] = [];
  for (const t of triangles) {
    if (t.a >= n || t.b >= n || t.c >= n) continue;
    // 统一为逆时针
    const cross = (x[t.b] - x[t.a]) * (y[t.c] - y[t.a]) - (y[t.b] - y[t.a]) * (x[t.c] - x[t.a]);
    if (cross > 0) out.push(t.a, t.b, t.c);
    else out.push(t.a, t.c, t.b);
  }
  return Uint32Array.from(out);
}

/**
 * 约束边恢复（Sloan 1993）：剖分中缺失的约束边（如版片的轮廓），把与它相交的边逐条翻转，直到它成为剖分的边。
 * 只翻转两侧三角形拼成凸四边形的边，翻转后仍是合法的三角剖分。三角形为逆时针，返回新的三角形下标
 */
export function constrainEdges(points: ArrayLike<number>, triangles: Uint32Array, edges: readonly [number, number][]): Uint32Array {
  const tris: number[][] = [];
  for (let t = 0; t < triangles.length; t += 3) tris.push([triangles[t], triangles[t + 1], triangles[t + 2]]);
  const x = (i: number) => points[i * 2], y = (i: number) => points[i * 2 + 1];
  const orient = (a: number, b: number, c: number) => (x(b) - x(a)) * (y(c) - y(a)) - (y(b) - y(a)) * (x(c) - x(a));
  /** 线段 ab 与 cd 在内部相交（不共端点） */
  const crosses = (a: number, b: number, c: number, d: number) =>
    a !== c && a !== d && b !== c && b !== d && orient(a, b, c) * orient(a, b, d) < 0 && orient(c, d, a) * orient(c, d, b) < 0;
  const hasEdge = (a: number, b: number) => tris.some((t) => t.includes(a) && t.includes(b));
  for (const [a, b] of edges) {
    for (let guard = 0; !hasEdge(a, b); guard++) {
      if (guard > 10000) throw new Error('约束边恢复没有收敛');
      let flipped = false;
      for (let i = 0; i < tris.length && !flipped; i++) {
        for (let k = 0; k < 3 && !flipped; k++) {
          const p = tris[i][k], q = tris[i][(k + 1) % 3], r = tris[i][(k + 2) % 3];
          if (!crosses(a, b, p, q)) continue;
          // 另一侧的三角形 (q, p, s)
          const j = tris.findIndex((t, m) => m !== i && t.includes(p) && t.includes(q));
          if (j < 0) continue;
          const s = tris[j].find((v) => v !== p && v !== q)!;
          if (!crosses(r, s, p, q)) continue;
          tris[i] = [r, p, s];
          tris[j] = [s, q, r];
          flipped = true;
        }
      }
      if (!flipped) throw new Error('约束边恢复：找不到可翻转的边');
    }
  }
  return Uint32Array.from(tris.flat());
}
