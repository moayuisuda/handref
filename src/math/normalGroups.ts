/**
 * 有硬棱的网格（熨出的折痕）各点的法线：棱的两侧不平均，棱才是清楚的一道线，而不是一条被磨圆、沿着三角形忽明忽暗的带子。
 * 返回各个三角形的角属于哪一条法线：同一顶点周围、不跨过硬棱能连到一起的角共用一条。
 * 一个顶点周围没有硬棱时只有一条，序号就是顶点的序号；其余的排在 vertexCount 之后
 */
export function normalGroups(index: Uint32Array, vertexCount: number, hard: (a: number, b: number) => boolean): { index: Uint32Array; count: number } {
  // 并查集：相邻两个三角形在公共边的两端各自合并
  const { root, join } = disjointSets(index.length);
  const open = new Map<number, [number, number]>();
  for (let t = 0; t < index.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const i = t + k, j = t + ((k + 1) % 3);
      const a = index[i], b = index[j];
      if (hard(a, b)) continue;
      const other = open.get(b * vertexCount + a);
      if (!other) {
        open.set(a * vertexCount + b, [i, j]);
        continue;
      }
      join(i, other[1]);
      join(j, other[0]);
    }
  }
  const named = new Map<number, number>();
  const taken = new Uint8Array(vertexCount);
  let count = vertexCount;
  const groups = Uint32Array.from(index, (v, corner) => {
    const r = root(corner);
    if (!named.has(r)) {
      named.set(r, taken[v] ? count++ : v);
      taken[v] = 1;
    }
    return named.get(r)!;
  });
  return { index: groups, count };
}

/** 以法线编号为顶点，找出不跨越硬棱就能连通的面。 */
export function normalRegions(index: Uint32Array, count: number): Uint32Array {
  const { root, join } = disjointSets(count);
  for (let i = 0; i < index.length; i += 3) {
    join(index[i + 1], index[i]);
    join(index[i + 2], index[i]);
  }
  const regions = new Map<number, number>();
  return Uint32Array.from({ length: count }, (_, n) => {
    const r = root(n);
    if (!regions.has(r)) regions.set(r, regions.size);
    return regions.get(r)!;
  });
}

function disjointSets(count: number) {
  const parent = Uint32Array.from({ length: count }, (_, i) => i);
  const root = (c: number): number => {
    while (parent[c] !== c) c = parent[c] = parent[parent[c]];
    return c;
  };
  const join = (a: number, b: number) => {
    parent[root(a)] = root(b);
  };
  return { root, join };
}
