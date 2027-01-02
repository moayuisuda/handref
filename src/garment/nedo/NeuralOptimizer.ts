import type { BoundKernel, ClothGpu } from '../clothGpu';

/** 训练时的初始步长（米） */
const INITIAL_STEP = 1e-4;
/** 第一次迭代还不知道梯度多大（牛）：取得远大于实际，不截断任何一点 */
const UNKNOWN_FORCE = 1e3;
/** 与 network.wgsl 一致：每个工作组的点数、通道的向量数 */
const LANES = 64;
const CHANNELS = 8;
/** 每簇的点数、每个大簇的簇数 */
const CLUSTER = 16;

/**
 * 神经形变优化器（NeDO，Zhou 等 2026）：代替 Gauss–Seidel、牛顿法求隐式积分的极小点。每次迭代由调用方写入各点的能量梯度，
 * 网络给出下一次位移的方向（各分量在 ±1 之间）和整块布的步长，调用方投影、截断之后把实际走过的位移写回 lastMove。
 * 网络只看归一化的量，与布料的材质、网格疏密无关。历史跨越时间步保留，静止的布几次迭代就能接上。
 */
export class NeuralOptimizer {
  readonly buffers: Record<'gradient' | 'lastGradient' | 'lastMove' | 'direction' | 'pace', GPUBuffer>;
  private readonly owned: GPUBuffer[] = [];
  private readonly steps: { kernel: BoundKernel; groups: number }[];

  /** edges：网格各边的两端；free：能动的点数；longest：一次迭代最多走多远（米） */
  constructor(private readonly gpu: ClothGpu, private readonly count: number, edges: Uint32Array, free: number, longest: number) {
    const fine = adjacency(count, edges);
    const coarse = clustered(count, fine);
    const top = clustered(coarse.count, coarse.links);
    // 各张表接成一整块，网络按起点查
    const tables: Uint32Array[] = [];
    let end = 0;
    const add = (table: Uint32Array) => {
      tables.push(table);
      end += table.length;
      return end - table.length;
    };
    // 起点表后面紧跟着内容，起点改成在整块缓冲里的位置
    const addLists = ({ start, items }: Lists) => {
      const base = end + start.length, at = add(start.map((k) => k + base));
      add(items);
      return at;
    };
    // 与 network.wgsl 的 Net 逐项对应
    const net = new ArrayBuffer(64), head = new Uint32Array(net);
    head[0] = count;
    new Float32Array(net, 4, 2).set([free, Math.log(longest)]);
    head[3] = coarse.count;
    head.set([addLists(fine), addLists(coarse.members), add(coarse.owner), 0], 4);
    head.set([addLists(coarse.links), addLists(top.members), add(top.owner), 0], 8);
    head.set([addLists(top.links), 0, 0, top.count], 12);
    const graph = new Uint32Array(end);
    let at = 0;
    for (const table of tables) {
      graph.set(table, at);
      at += table.length;
    }
    const groups = (n: number) => Math.ceil(n / LANES);
    this.buffers = {
      gradient: this.buffer(count * 16),
      lastGradient: this.buffer(count * 16),
      lastMove: this.buffer(count * 16),
      direction: this.buffer(count * 16),
      pace: this.buffer(32),
    };
    const internal = {
      weights: gpu.weights,
      net: this.buffer(net, GPUBufferUsage.UNIFORM),
      nodes: this.buffer(count * 2 * CHANNELS * 4 * gpu.realBytes),
      clusters: this.buffer(coarse.count * 3 * CHANNELS * 4 * gpu.realBytes),
      supers: this.buffer(top.count * 3 * CHANNELS * 4 * gpu.realBytes),
      graph: this.buffer(graph.buffer),
      pooled: this.buffer(groups(count) * CHANNELS * 16),
    };
    const bind = (name: Parameters<ClothGpu['bind']>[0]) => gpu.bind(name, { ...this.buffers, ...internal });
    this.steps = [
      { kernel: bind('measureGradient'), groups: 1 },
      { kernel: bind('encodeNodes'), groups: groups(count) },
      { kernel: bind('passCoarse'), groups: 1 },
      { kernel: bind('decodeNodes'), groups: groups(count) },
      { kernel: bind('scaleStep'), groups: 1 },
    ];
    this.reset();
  }

  /** 忘掉之前的迭代 */
  reset(): void {
    const { queue } = this.gpu.device;
    const zero = new Float32Array(this.count * 4);
    queue.writeBuffer(this.buffers.lastGradient, 0, zero);
    queue.writeBuffer(this.buffers.lastMove, 0, zero);
    // 与 network.wgsl 的 Pace 一致：三个方向步长的对数、梯度的均方根（未知，先不压低任何一点），翻转，第几种翻转
    const step = Math.log(INITIAL_STEP);
    queue.writeBuffer(this.buffers.pace, 0, Float32Array.of(step, step, step, UNKNOWN_FORCE, 1, 1, 1, 0));
  }

  /** 由 gradient 与上一次迭代求出 direction、pace */
  encode(dispatch: (kernel: BoundKernel, groups: number) => void): void {
    for (const { kernel, groups } of this.steps) dispatch(kernel, groups);
  }

  private buffer(data: ArrayBuffer | number, usage = GPUBufferUsage.STORAGE): GPUBuffer {
    const { device } = this.gpu;
    const buffer = device.createBuffer({ size: typeof data === 'number' ? data : data.byteLength, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (typeof data !== 'number') device.queue.writeBuffer(buffer, 0, data);
    this.owned.push(buffer);
    return buffer;
  }

  dispose(): void {
    for (const buffer of this.owned) buffer.destroy();
  }
}

/** 各点的相邻点（含自己），按点依次存放 */
function adjacency(count: number, edges: Uint32Array): Lists {
  const start = new Uint32Array(count + 1);
  for (let v = 0; v < count; v++) start[v + 1] = 1;
  for (const v of edges) start[v + 1]++;
  for (let v = 0; v < count; v++) start[v + 1] += start[v];
  const neighbors = new Uint32Array(count + edges.length);
  const next = start.slice();
  for (let v = 0; v < count; v++) neighbors[next[v]++] = v;
  for (let e = 0; e < edges.length; e += 2) {
    neighbors[next[edges[e]]++] = edges[e + 1];
    neighbors[next[edges[e + 1]]++] = edges[e];
  }
  return { start, items: neighbors };
}

interface Lists { start: Uint32Array; items: Uint32Array }

/** 从编号最小的点起逐圈合并，每簇至多 CLUSTER 个；次序与训练时相同 */
function clustered(count: number, graph: Lists) {
  const owner = new Uint32Array(count).fill(0xffffffff), groups: number[][] = [];
  for (let seed = 0; seed < count; seed++) {
    if (owner[seed] !== 0xffffffff) continue;
    const id = groups.length, group = [seed];
    owner[seed] = id;
    for (let head = 0; head < group.length && group.length < CLUSTER; head++) {
      for (let k = graph.start[group[head]]; k < graph.start[group[head] + 1] && group.length < CLUSTER; k++) {
        const v = graph.items[k];
        if (owner[v] === 0xffffffff) { owner[v] = id; group.push(v); }
      }
    }
    groups.push(group);
  }
  const links = groups.map((_, id) => new Set([id]));
  for (let v = 0; v < count; v++) for (let k = graph.start[v]; k < graph.start[v + 1]; k++) {
    links[owner[v]].add(owner[graph.items[k]]);
    links[owner[graph.items[k]]].add(owner[v]);
  }
  return { count: groups.length, owner, members: lists(groups), links: lists(links.map((set) => [...set])) };
}

function lists(rows: number[][]): Lists {
  const start = new Uint32Array(rows.length + 1);
  rows.forEach((row, k) => { start[k + 1] = start[k] + row.length; });
  return { start, items: Uint32Array.from(rows.flat()) };
}
