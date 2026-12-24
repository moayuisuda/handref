/**
 * 点的空间哈希（稠密表）：把点按格子分桶，查询一个点附近 spacing 以内的点。
 * 表长取点数的两倍，每次 build 重新分桶，只用两次线性扫描、不分配内存（Müller「Ten Minute Physics」的做法）。
 */
export class SpatialHash {
  private readonly size: number;
  /** cellStart[h]..cellStart[h+1] 是哈希值为 h 的点在 entries 中的范围 */
  private readonly cellStart: Int32Array;
  private readonly entries: Int32Array;
  private spacing = 1;
  /** 各桶最后一次被取时的查询编号：一次查询中同一个桶只取一次 */
  private readonly visited: Int32Array;
  private queryId = 0;

  constructor(count: number) {
    this.size = 2 * count;
    this.cellStart = new Int32Array(this.size + 1);
    this.entries = new Int32Array(count);
    this.visited = new Int32Array(this.size);
  }

  /** 按格子边长 spacing 重新分桶；之后 query 的半径不超过 spacing */
  build(positions: Float32Array, spacing: number): void {
    this.spacing = spacing;
    const { cellStart, entries } = this;
    const count = positions.length / 3;
    cellStart.fill(0);
    for (let i = 0; i < count; i++) cellStart[this.hashOf(positions, i)]++;
    // 前缀和：先得到每个桶的结束位置，再倒着填入，结束时恰好是起始位置
    for (let h = 1; h <= this.size; h++) cellStart[h] += cellStart[h - 1];
    for (let i = 0; i < count; i++) entries[--cellStart[this.hashOf(positions, i)]] = i;
  }

  /**
   * (x, y, z) 周围 3×3×3 个格子里的点（候选点，调用方再按距离筛）写入 out，返回个数。
   * 不同格子可能落在同一个桶里，每个桶只取一次，每个点至多出现一次：out 的长度不小于点数即可装下
   */
  query(x: number, y: number, z: number, out: Int32Array): number {
    const cx = Math.floor(x / this.spacing), cy = Math.floor(y / this.spacing), cz = Math.floor(z / this.spacing);
    const { visited } = this;
    // 编号存在 Int32Array 里：快到上限时清零重来（每秒几十万次查询，约一个多小时一次）
    if (this.queryId === 0x7fffffff) {
      visited.fill(0);
      this.queryId = 0;
    }
    const id = ++this.queryId;
    let n = 0;
    for (let i = cx - 1; i <= cx + 1; i++) {
      for (let j = cy - 1; j <= cy + 1; j++) {
        for (let k = cz - 1; k <= cz + 1; k++) {
          const h = this.hashCell(i, j, k);
          if (visited[h] === id) continue;
          visited[h] = id;
          for (let e = this.cellStart[h]; e < this.cellStart[h + 1]; e++) out[n++] = this.entries[e];
        }
      }
    }
    return n;
  }

  private hashOf(positions: Float32Array, i: number): number {
    const s = this.spacing;
    return this.hashCell(Math.floor(positions[i * 3] / s), Math.floor(positions[i * 3 + 1] / s), Math.floor(positions[i * 3 + 2] / s));
  }

  private hashCell(i: number, j: number, k: number): number {
    return Math.abs((i * 92837111) ^ (j * 689287499) ^ (k * 283923481)) % this.size;
  }
}
