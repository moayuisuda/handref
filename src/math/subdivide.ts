/**
 * 三角网格细分一次（每个三角形拆成 4 个）。细分后每个顶点是原顶点的加权平均，权重只取决于网格的连接关系，
 * 所以先算出权重表（Subdivision），再套用到任意维度的顶点数据上：连接不变、位置逐帧变化的网格（布料）只需算一次表。
 */
export interface Subdivision {
  /** 细分后的三角形：原来第 t 个三角形拆成第 4t 到 4t + 3 个 */
  index: Uint32Array<ArrayBuffer>;
  /** 细分后的顶点数；前面是原来的各顶点（序号不变），后面是各条边上的新顶点 */
  count: number;
  /** 第 v 个顶点的权重在 source、weight 的 [start[v], start[v + 1]) 中 */
  start: Uint32Array;
  source: Uint32Array;
  weight: Float32Array;
}

interface Edge {
  a: number;
  b: number;
  /** 硬边：网格的边界，或调用方指定的线（衣服的缝线）。硬边上的点只受这条线上的点影响，线保持原来的走向 */
  hard: boolean;
  /** 第一个三角形里 a 所在的角（index 的下标） */
  corner: number;
  /** 与该边相邻的三角形中，对边的顶点（内部边 2 个，边界边 1 个） */
  opposite: number[];
  /** 细分后新生成的边点下标 */
  vertex: number;
}

/** 细分时保持原样的部分 */
export interface Creases {
  /** 两个三角形的公共边是不是硬边（见 Edge.hard）；i、j 为两个三角形里同一端点所在的角（index 的下标） */
  hard?(i: number, j: number): boolean;
  /** 不动的顶点（除了几条硬边的交点，它们总是不动） */
  fixed?(v: number): boolean;
}

/** Loop 细分的权重表：曲面变得圆润；各项系数均为正且和为 1，用在蒙皮权重上仍是凸组合 */
export function subdivision(index: Uint32Array, vertexCount: number, { hard = () => false, fixed = () => false }: Creases = {}): Subdivision {
  const edges = new Map<number, Edge>();
  const edgeKey = (a: number, b: number) => (a < b ? a * vertexCount + b : b * vertexCount + a);

  // 1. 建立边表：记录每条边的对顶点，只有一个的是网格的边界
  for (let t = 0; t < index.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = index[t + k];
      const b = index[t + ((k + 1) % 3)];
      const c = index[t + ((k + 2) % 3)];
      const key = edgeKey(a, b);
      const edge = edges.get(key);
      if (edge) {
        edge.opposite.push(c);
        edge.hard = hard(edge.corner, t + ((k + 1) % 3));
      } else edges.set(key, { a, b, corner: t + k, hard: true, opposite: [c], vertex: -1 });
    }
  }

  const start = [0], source: number[] = [], weight: number[] = [];
  const add = (v: number, w: number) => {
    source.push(v);
    weight.push(w);
  };
  const close = () => start.push(source.length);

  // 2. 原顶点：内部点用 Loop β 权重；硬边上的点只受线上两个邻居影响；几条硬边的交点不动
  const neighbors: number[][] = Array.from({ length: vertexCount }, () => []);
  const hardNeighbors: number[][] = Array.from({ length: vertexCount }, () => []);
  for (const e of edges.values()) {
    for (const list of e.hard ? [neighbors, hardNeighbors] : [neighbors]) {
      list[e.a].push(e.b);
      list[e.b].push(e.a);
    }
  }
  for (let v = 0; v < vertexCount; v++) {
    const line = hardNeighbors[v];
    if (line.length > 2 || fixed(v)) add(v, 1);
    else if (line.length === 2) {
      add(v, 3 / 4);
      add(line[0], 1 / 8);
      add(line[1], 1 / 8);
    } else {
      const ring = neighbors[v];
      const n = ring.length;
      const beta = n === 3 ? 3 / 16 : 3 / (8 * n);
      add(v, 1 - n * beta);
      for (const u of ring) add(u, beta);
    }
    close();
  }

  // 3. 边点：普通边 3/8·端点 + 1/8·对顶点，硬边取中点
  let next = vertexCount;
  for (const e of edges.values()) {
    e.vertex = next++;
    add(e.a, e.hard ? 1 / 2 : 3 / 8);
    add(e.b, e.hard ? 1 / 2 : 3 / 8);
    if (!e.hard) for (const c of e.opposite) add(c, 1 / 8);
    close();
  }

  // 4. 每个三角形拆成 4 个
  const outIndex = new Uint32Array(index.length * 4);
  const mid = (a: number, b: number) => edges.get(edgeKey(a, b))!.vertex;
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t], b = index[t + 1], c = index[t + 2];
    const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
    outIndex.set([a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca], t * 4);
  }
  return { index: outIndex, count: next, start: Uint32Array.from(start), source: Uint32Array.from(source), weight: Float32Array.from(weight) };
}

/** 顶点数据（每顶点 dim 个分量）按权重表细分。out 只容纳原顶点时，跳过新增的边点 */
export function refine(
  { count, start, source, weight }: Subdivision,
  data: Float32Array,
  dim: number,
  out: Float32Array<ArrayBuffer> = new Float32Array(count * dim),
): Float32Array<ArrayBuffer> {
  out.fill(0);
  for (let v = 0; v < out.length / dim; v++) {
    for (let k = start[v]; k < start[v + 1]; k++) {
      const from = source[k] * dim, w = weight[k];
      for (let d = 0; d < dim; d++) out[v * dim + d] += data[from + d] * w;
    }
  }
  return out;
}
