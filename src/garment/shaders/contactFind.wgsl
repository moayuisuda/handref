// 找出下次查找之前可能碰到的点面、边边对，以及已经穿插的地方。
// 顶点、三角形、边各按中心点登记在空间哈希的一格里，格子的边长不小于查找的范围，只须看周围 3×3×3 格。
// 先统计各桶的大小，分配互不重叠的连续区间，再按桶内序号写入图元。邻格再密也不必串行追链表。

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> moves: array<Move>;
/** 版型中的位置，用来分辨两点之间的布是否折起；w 为那里的布比版型的外形长多少倍（袖山、袖长多出的布），不小于 1；非正数表示门襟，负值的绝对值是未扣上的纽扣高度 */
@group(0) @binding(3) var<storage, read> restPosition: array<vec4f>;
struct Bucket {
  count: atomic<u32>,
  radius: atomic<u32>,
  start: u32,
}

struct Entry {
  key: u32, // 桶号加一，0 表示未登记
  rank: u32,
  item: u32, // 按桶连续存放的图元编号
}

struct Grid {
  used: atomic<u32>,
  buckets: array<Bucket, TABLE>,
  entries: array<Entry>,
}

@group(0) @binding(4) var<storage, read_write> grid: Grid;
/** 登记在格子里的三角形或边的包围球：球心与半径 */
@group(0) @binding(5) var<storage, read_write> balls: array<vec4f>;
/** 各顶点的标记，见 CROWDED、TANGLED */
@group(0) @binding(6) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> faces: array<vec4u>;
@group(0) @binding(8) var<storage, read> edges: array<vec2u>;
@group(0) @binding(9) var<storage, read_write> contacts: array<vec4u>;
@group(0) @binding(10) var<storage, read_write> counts: Counts;
/** 已经穿插的地方：边、三角形的序号 */
@group(0) @binding(11) var<storage, read_write> crossings: array<vec2u>;
@group(0) @binding(12) var<storage, read> velocity: array<vec4f>;
/** 每子步随其他布层一起移动的距离 */
@group(0) @binding(13) var<storage, read> led: array<vec4f>;
/** 预测起点，后续分离时据此限制移动范围 */
@group(0) @binding(14) var<storage, read_write> searched: array<vec4f>;

struct Counts {
  contacts: atomic<u32>,
  crossings: atomic<u32>,
}

/** 附近有折过来的布；在已经穿插的地方（那里的接触不可信） */
const CROWDED = 1u;
const TANGLED = 2u;
/** 两点的直线距离小于布面上距离的这一比例，说明之间的布折起来了；平整的布不必检查 */
const FOLDED = 0.85;

fn cellOf(p: vec3f, size: f32) -> vec3i { return vec3i(floor(p / size)); }
fn bucketOf(c: vec3i) -> u32 { return u32((c.x * 92837111) ^ (c.y * 689287499) ^ (c.z * 283923481)) % TABLE; }

fn enroll(item: u32, cell: vec3i, radius: f32) {
  let bucket = bucketOf(cell);
  grid.entries[item].key = bucket + 1u;
  grid.entries[item].rank = atomicAdd(&grid.buckets[bucket].count, 1u);
  // 半径非负，按位转成无符号整数后仍单调。同桶的其他格子只会放大范围。
  if (radius > 0.0) { atomicMax(&grid.buckets[bucket].radius, bitcast<u32>(radius)); }
}

@compute @workgroup_size(64)
fn allocateGrid(@builtin(global_invocation_id) id: vec3u) {
  let count = atomicLoad(&grid.buckets[id.x].count);
  if (count > 0u) { grid.buckets[id.x].start = atomicAdd(&grid.used, count); }
}

@compute @workgroup_size(64)
fn packGrid(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&grid.entries)) { return; }
  let key = grid.entries[id.x].key;
  if (key == 0u) { return; }
  let slot = grid.buckets[key - 1u].start + grid.entries[id.x].rank;
  grid.entries[slot].item = id.x;
  // 同一块缓冲轮流登记点、面、边。消费完即清除，下次粗筛跳过的图元不会残留。
  grid.entries[id.x].key = 0u;
}

fn itemsIn(cell: vec3i) -> Range {
  let bucket = bucketOf(cell);
  return Range(grid.buckets[bucket].start, atomicLoad(&grid.buckets[bucket].count));
}

/** 3×3×3 格中的第 k 格 */
fn neighbor(k: u32) -> vec3i { return vec3i(vec3u(k % 3u, (k / 3u) % 3u, k / 9u)) - 1; }

// 格子按最长边统一划分。短边和点只需遍历搜索球碰得到的格子。
fn inReach(center: vec3f, cell: vec3i, size: f32, radius: f32) -> bool {
  let d = max(abs(center - (vec3f(cell) + 0.5) * size) - 0.5 * size, vec3f(0.0));
  let reach = radius + bitcast<f32>(atomicLoad(&grid.buckets[bucketOf(cell)].radius));
  return dot(d, d) <= reach * reach;
}

fn crowded(v: u32) -> bool { return (atomicLoad(&flags[v]) & CROWDED) != 0u; }
fn tangled(v: u32) -> bool { return (atomicLoad(&flags[v]) & TANGLED) != 0u; }
/** 到下次查找之前两点的位移最多相差多少：各自随时可能停下，所以单独一个走、两个都走都要算 */
fn apart(a: u32, b: u32) -> f32 {
  let p = moves[a].own;
  let q = moves[b].own;
  return distance(moves[a].led, moves[b].led) + max(distance(p, q), max(length(p), length(q)));
}

fn faceBall(f: vec3u) -> vec4f {
  let a = x[f.x].xyz;
  let b = x[f.y].xyz;
  let c = x[f.z].xyz;
  let center = (a + b + c) / 3.0;
  return vec4f(center, max(distance(a, center), max(distance(b, center), distance(c, center))));
}
fn edgeBall(e: vec2u) -> vec4f {
  let a = x[e.x].xyz;
  let b = x[e.y].xyz;
  return vec4f((a + b) / 2.0, distance(a, b) / 2.0);
}
/** 两个球相距不超过 reach，并且 ball 确实登记在这一格（哈希相同的别的格子不算，免得同一对找到两次） */
fn near(own: vec4f, ball: vec4f, reach: f32, cell: vec3i, size: f32) -> bool {
  let d = own.xyz - ball.xyz;
  let far = own.w + ball.w + reach;
  return dot(d, d) <= far * far && all(cellOf(ball.xyz, size) == cell);
}

@compute @workgroup_size(64)
fn clearGrid(@builtin(global_invocation_id) id: vec3u) {
  if (id.x == 0u) { atomicStore(&grid.used, 0u); }
  atomicStore(&grid.buckets[id.x].count, 0u);
  atomicStore(&grid.buckets[id.x].radius, 0u);
}

@compute @workgroup_size(64)
fn gridVertices(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  // 登记顶点时只写本点的预测，接触计数到后续派发才会用到，无需单独同步。
  if (i == 0u) {
    atomicStore(&counts.contacts, 0u);
    atomicStore(&counts.crossings, 0u);
  }
  let together = led[i].xyz * params.searchInterval;
  let own = velocity[i].xyz * params.h * params.searchInterval - together;
  moves[i] = Move(together, own * min(1.0, params.travel / max(length(own), 1e-12)));
  searched[i] = x[i];
  atomicStore(&flags[i], 0u);
  enroll(i, cellOf(x[i].xyz, params.vertexCell), 0.0);
}

// 粗筛：点面、边边相距 reach 时，总有一对顶点近于 reach 与最长边的 1 / √2 的斜边
@compute @workgroup_size(64)
fn findCrowded(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  // 门襟与翻领从打版时就有交叠，不能按平整处的网格邻点剔除。
  if (restPosition[i].w <= 0.0 || i >= params.collarStart) {
    atomicOr(&flags[i], CROWDED);
    return;
  }
  let p = x[i].xyz;
  let home = cellOf(p, params.vertexCell);
  let half2 = params.longestEdge * params.longestEdge / 2.0;
  for (var k = 0u; k < 27u; k++) {
    let items = itemsIn(home + neighbor(k));
    for (var n = 0u; n < items.count; n++) {
      let j = grid.entries[items.start + n].item;
      let d = p - x[j].xyz;
      let d2 = dot(d, d);
      let r = (restPosition[i].xyz - restPosition[j].xyz) * max(restPosition[i].w, restPosition[j].w);
      // 同一点、平整处的邻居 r² 不大于 d²，都在这里排除；别的格子里同桶的点离得远，同样通不过后面的距离
      if (j < params.collarStart && d2 >= FOLDED * FOLDED * dot(r, r)) { continue; }
      let reach = params.distance + params.slack + apart(i, j);
      if (d2 <= reach * reach + half2) {
        atomicOr(&flags[i], CROWDED);
        return;
      }
    }
  }
}

@compute @workgroup_size(64)
fn gridFaces(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.faceCount) { return; }
  let f = faces[id.x].xyz;
  if (crowded(f.x) || crowded(f.y) || crowded(f.z)) {
    balls[id.x] = faceBall(f);
    enroll(id.x, cellOf(balls[id.x].xyz, params.faceCell), balls[id.x].w);
  }
}

@compute @workgroup_size(64)
fn gridEdges(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.edgeCount) { return; }
  let e = edges[id.x];
  if (crowded(e.x) || crowded(e.y)) {
    balls[id.x] = edgeBall(e);
    enroll(id.x, cellOf(balls[id.x].xyz, params.edgeCell), balls[id.x].w);
  }
}

// 同一组线程访问相同的格子，按余数分摊格内的图元，避免一个线程独自遍历最密集的格子。
// 已经穿插的地方：边从三角形中间穿过
@compute @workgroup_size(64)
fn findCrossings(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x / SEARCH_LANES;
  if (i >= params.edgeCount) { return; }
  let e = edges[i];
  if (!crowded(e.x) && !crowded(e.y)) { return; }
  let own = edgeBall(e);
  let home = cellOf(own.xyz, params.faceCell);
  for (var k = 0u; k < 27u; k++) {
    let cell = home + neighbor(k);
    if (!inReach(own.xyz, cell, params.faceCell, own.w)) { continue; }
    let items = itemsIn(cell);
    for (var n = id.x % SEARCH_LANES; n < items.count; n += SEARCH_LANES) {
      let item = grid.entries[items.start + n].item;
      if (!near(own, balls[item], 0.0, cell, params.faceCell)) { continue; }
      let f = faces[item].xyz;
      if (any(f == e.xxx) || any(f == e.yyy) || !pierce(x[e.x].xyz, x[e.y].xyz, x[f.x].xyz, x[f.y].xyz, x[f.z].xyz).valid) { continue; }
      let at = atomicAdd(&counts.crossings, 1u);
      if (at < arrayLength(&crossings)) { crossings[at] = vec2u(i, item); }
      for (var c = 0u; c < 3u; c++) { atomicOr(&flags[f[c]], TANGLED); }
      atomicOr(&flags[e.x], TANGLED);
      atomicOr(&flags[e.y], TANGLED);
    }
  }
}

fn add(c: vec4u, kind: u32) {
  if (tangled(c.x) && tangled(c.y) && tangled(c.z) && tangled(c.w)) { return; }
  let at = atomicAdd(&counts.contacts, 1u);
  if (at < arrayLength(&contacts)) { contacts[at] = vec4u(c.x | kind, c.yzw); }
}

@compute @workgroup_size(64)
fn findFaceContacts(@builtin(global_invocation_id) id: vec3u) {
  let p = id.x / SEARCH_LANES;
  if (p >= params.vertexCount || !crowded(p)) { return; }
  let own = vec4f(x[p].xyz, 0.0);
  let widest = params.distance + params.slack + 2.0 * params.travel;
  let home = cellOf(own.xyz, params.faceCell);
  for (var k = 0u; k < 27u; k++) {
    let cell = home + neighbor(k);
    if (!inReach(own.xyz, cell, params.faceCell, widest)) { continue; }
    let items = itemsIn(cell);
    for (var n = id.x % SEARCH_LANES; n < items.count; n += SEARCH_LANES) {
      let item = grid.entries[items.start + n].item;
      if (!near(own, balls[item], widest, cell, params.faceCell)) { continue; }
      let f = faces[item].xyz;
      if (any(f == vec3u(p))) { continue; }
      let reach = params.distance + params.slack + max(apart(p, f.x), max(apart(p, f.y), apart(p, f.z)));
      if (triangleDistance(x[p].xyz, x[f.x].xyz, x[f.y].xyz, x[f.z].xyz) <= reach) { add(vec4u(p, f), 0u); }
    }
  }
}

@compute @workgroup_size(64)
fn findEdgeContacts(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x / SEARCH_LANES;
  if (i >= params.edgeCount) { return; }
  let e = edges[i];
  if (!crowded(e.x) && !crowded(e.y)) { return; }
  let own = balls[i];
  let widest = params.distance + params.slack + 2.0 * params.travel;
  let home = cellOf(own.xyz, params.edgeCell);
  for (var k = 0u; k < 27u; k++) {
    let cell = home + neighbor(k);
    if (!inReach(own.xyz, cell, params.edgeCell, own.w + widest)) { continue; }
    let items = itemsIn(cell);
    for (var n = id.x % SEARCH_LANES; n < items.count; n += SEARCH_LANES) {
      let item = grid.entries[items.start + n].item;
      // 每一对只由序号小的一条报告
      if (item <= i || !near(own, balls[item], widest, cell, params.edgeCell)) { continue; }
      let f = edges[item];
      if (any(f == e.xx) || any(f == e.yy)) { continue; }
      let reach = params.distance + params.slack + max(max(apart(e.x, f.x), apart(e.x, f.y)), max(apart(e.y, f.x), apart(e.y, f.y)));
      if (segmentDistance(x[e.x].xyz, x[e.y].xyz, x[f.x].xyz, x[f.y].xyz) <= reach) { add(vec4u(e, f), EDGE_EDGE); }
    }
  }
}

// 只读取缓冲中实际登记的接触和穿插。
@compute @workgroup_size(1)
fn limitCounts() {
  let c = min(atomicLoad(&counts.contacts), arrayLength(&contacts));
  let p = min(atomicLoad(&counts.crossings), arrayLength(&crossings));
  atomicStore(&counts.contacts, c);
  atomicStore(&counts.crossings, p);
}
