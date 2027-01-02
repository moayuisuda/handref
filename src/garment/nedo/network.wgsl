// tinyNeDO v3 的图网络（宽 32，三层粗细网格）：由各点当前与上一次的能量梯度、上一次的位移，给出下一次位移的方向与步长。
// 网络结构与权重来自 wrong-nebula/tinyNeDO（Apache-2.0）。32 个通道存成 8 个四维向量，全连接层是 4×4 矩阵乘，列对应输入。

struct Net {
  vertexCount: u32,
  /** 能动的点数 */
  free: f32,
  /** 步长对数的上限 */
  longest: f32,
  clusterCount: u32,
  /** 细网格的点归到簇、簇归到大簇。graph 里各张表的起点：x 相邻表、y 成员表、z 所属表 */
  fine: vec4u,
  coarse: vec4u,
  super_: vec4u,
}
@group(0) @binding(0) var<uniform> net: Net;
/** 能量梯度（牛）；w 为 0 的点固定不动 */
@group(0) @binding(1) var<storage, read> gradient: array<vec4f>;
@group(0) @binding(2) var<storage, read> lastGradient: array<vec4f>;
@group(0) @binding(3) var<storage, read> lastMove: array<vec4f>;
@group(0) @binding(4) var<storage, read> weights: array<Mat>;
/** 每点：编码、归一化的编码 */
@group(0) @binding(5) var<storage, read_write> nodes: array<Vec>;
@group(0) @binding(6) var<storage, read> graph: array<u32>;
/** 每簇：成员的平均、第一跳、输出 */
@group(0) @binding(7) var<storage, read_write> clusters: array<Vec>;
@group(0) @binding(8) var<storage, read_write> direction: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> pooled: array<vec4f>;
struct Pace {
  /** xyz 为三个方向步长的对数，w 为梯度的均方根 */
  step: vec4f,
  /** 这一次迭代在各轴翻转的坐标里算：1 或 -1 */
  flip: vec4f,
}
@group(0) @binding(11) var<storage, read_write> pace: Pace;
/** 每个大簇：成员的平均、第一跳、输出 */
@group(0) @binding(12) var<storage, read_write> supers: array<Vec>;

const LANES = 64u;
const C = 8u;
const EPSILON = 1e-5;
const TINY = 1.17549435e-38;
const SHORTEST = -11.5;
/** 单个点在均方根里最多按上次均方根的这么多倍算：个别锁死的点受力可达自重的几千倍，不能让整件衣服的重力被它压没。与网络输入的截断一致 */
const LOUDEST = 10.0;
alias Code = array<Vec, 8>;

/** 粗层的图很小，由一个工作组按步骤走完，省去逐步派发。兼容模式的设备一组最多 128 个线程 */
const CREW = 128u;

var<workgroup> sums: array<vec4f, 512>;
var<workgroup> shares: array<f32, CREW>;

fn silu(x: Vec) -> Vec { return x / (1.0 + exp(-clamp(x, Vec(-10.0), Vec(10.0)))); }
fn gelu(x: Vec) -> Vec {
  let s = vec4f(x) * 0.7071067811865476;
  let t = 1.0 / (1.0 + 0.3275911 * abs(s));
  let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let e = sign(s) * (1.0 - p * exp(-s * s));
  return Vec(0.5 * vec4f(x) * (1.0 + e));
}
fn softClip(x: vec3f) -> vec3f { return 10.0 * tanh(clamp(x * 0.1, vec3f(-15.0), vec3f(15.0))); }
/** 每 4 个通道向量占一个矩阵 */
fn row(at: u32, c: u32) -> Vec { return weights[at + c / 4u][c % 4u]; }
fn dense(at: u32, bias: u32, x: Code) -> Code {
  var y: Code;
  for (var o = 0u; o < C; o++) {
    var s = row(bias, o);
    for (var i = 0u; i < C; i++) { s += weights[at + i * C + o] * x[i]; }
    y[o] = s;
  }
  return y;
}
fn normalized(x: Code) -> Code {
  var total = vec4f();
  for (var c = 0u; c < C; c++) { total += vec4f(x[c]); }
  let mean = dot(total, vec4f(1.0 / 32.0));
  var spread = 0.0;
  for (var c = 0u; c < C; c++) { let d = vec4f(x[c]) - mean; spread += dot(d, d); }
  let k = inverseSqrt(spread / 32.0 + EPSILON);
  var y: Code;
  for (var c = 0u; c < C; c++) { y[c] = Vec((vec4f(x[c]) - mean) * k); }
  return y;
}

// 梯度的均方根。一个工作组分头累加再合起来，与线程先后无关
@compute @workgroup_size(CREW)
fn measureGradient(@builtin(local_invocation_index) lane: u32) {
  let most = 3.0 * LOUDEST * LOUDEST * pace.step.w * pace.step.w;
  var part = 0.0;
  for (var v = lane; v < net.vertexCount; v += CREW) { part += min(dot(gradient[v].xyz, gradient[v].xyz), most) * gradient[v].w; }
  shares[lane] = part;
  workgroupBarrier();
  if (lane > 0u) { return; }
  var sum = 0.0;
  for (var k = 0u; k < CREW; k++) { sum += shares[k]; }
  pace.step.w = max(sqrt(sum / (3.0 * net.free)), TINY);
}

@compute @workgroup_size(LANES)
fn encodeNodes(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= net.vertexCount) { return; }
  var now = vec3f(); var before = vec3f(); var moved = vec3f();
  if (gradient[v].w != 0.0) {
    now = softClip(gradient[v].xyz / pace.step.w);
    before = softClip(lastGradient[v].xyz / pace.step.w);
    moved = softClip(lastMove[v].xyz / exp(pace.step.xyz));
  }
  now *= pace.flip.xyz; before *= pace.flip.xyz; moved *= pace.flip.xyz;
  let a = Vec(vec4f(now, before.x)); let b = Vec(vec4f(before.yz, moved.xy)); let c = Vec(vec4f(moved.z, 0.0, 0.0, 0.0));
  var hidden: Code;
  for (var o = 0u; o < C; o++) {
    hidden[o] = silu(weights[W1 + o] * a + weights[W1 + C + o] * b + weights[W1 + 2u * C + o] * c + row(B1, o));
  }
  let code = dense(W2, B2, hidden);
  let even = normalized(code);
  for (var o = 0u; o < C; o++) {
    nodes[v * 2u * C + o] = code[o];
    nodes[(v * 2u + 1u) * C + o] = even[o] * row(GAMMA1, o) + row(BETA1, o);
  }
}

fn poolClusters(which: u32) {
  let first = graph[net.fine.y + which]; let last = graph[net.fine.y + which + 1u];
  var sum: Code;
  for (var k = first; k < last; k++) { let at = (graph[k] * 2u + 1u) * C; for (var c = 0u; c < C; c++) { sum[c] += nodes[at + c]; } }
  for (var c = 0u; c < C; c++) { clusters[which * 3u * C + c] = sum[c] / real(last - first); }
}

fn hopClusters(which: u32) {
  let first = graph[net.coarse.x + which]; let last = graph[net.coarse.x + which + 1u];
  var sum: Code;
  for (var k = first; k < last; k++) { let at = graph[k] * 3u * C; for (var c = 0u; c < C; c++) { sum[c] += clusters[at + c]; } }
  for (var c = 0u; c < C; c++) { sum[c] /= real(last - first); }
  let y = dense(WC1_W, WC1_B, sum);
  for (var c = 0u; c < C; c++) { clusters[(which * 3u + 1u) * C + c] = silu(y[c]); }
}

fn poolSupers(which: u32) {
  let first = graph[net.coarse.y + which]; let last = graph[net.coarse.y + which + 1u];
  var sum: Code;
  for (var k = first; k < last; k++) { let at = (graph[k] * 3u + 1u) * C; for (var c = 0u; c < C; c++) { sum[c] += clusters[at + c]; } }
  for (var c = 0u; c < C; c++) { supers[which * 3u * C + c] = sum[c] / real(last - first); }
}

fn aroundSuper(s: u32, slot: u32) -> Code {
  let first = graph[net.super_.x + s]; let last = graph[net.super_.x + s + 1u];
  var sum: Code;
  for (var k = first; k < last; k++) { let at = (graph[k] * 3u + slot) * C; for (var c = 0u; c < C; c++) { sum[c] += supers[at + c]; } }
  for (var c = 0u; c < C; c++) { sum[c] /= real(last - first); }
  return sum;
}
fn hopSupers(which: u32) {
  let y = dense(WS1_W, WS1_B, aroundSuper(which, 0u));
  for (var c = 0u; c < C; c++) { supers[(which * 3u + 1u) * C + c] = silu(y[c]); }
}
fn spreadSupers(which: u32) {
  let y = dense(WS2_W, WS2_B, aroundSuper(which, 1u));
  for (var c = 0u; c < C; c++) { supers[(which * 3u + 2u) * C + c] = y[c]; }
}

// 第二跳：先加上大簇传回的部分
fn spreadClusters(which: u32) {
  let first = graph[net.coarse.x + which]; let last = graph[net.coarse.x + which + 1u];
  var sum: Code;
  for (var k = first; k < last; k++) {
    let at = (graph[k] * 3u + 1u) * C; let above = (graph[net.coarse.z + graph[k]] * 3u + 2u) * C;
    for (var c = 0u; c < C; c++) { sum[c] += clusters[at + c] + supers[above + c]; }
  }
  for (var c = 0u; c < C; c++) { sum[c] /= real(last - first); }
  let y = dense(WC2_W, WC2_B, sum);
  for (var c = 0u; c < C; c++) { clusters[(which * 3u + 2u) * C + c] = y[c]; }
}

/** 粗的两层：簇内求平均、往外传一跳，归到大簇再传两跳，最后传回各簇 */
@compute @workgroup_size(CREW)
fn passCoarse(@builtin(local_invocation_index) lane: u32) {
  for (var k = lane; k < net.clusterCount; k += CREW) { poolClusters(k); }
  storageBarrier();
  for (var k = lane; k < net.clusterCount; k += CREW) { hopClusters(k); }
  storageBarrier();
  for (var k = lane; k < net.super_.w; k += CREW) { poolSupers(k); }
  storageBarrier();
  for (var k = lane; k < net.super_.w; k += CREW) { hopSupers(k); }
  storageBarrier();
  for (var k = lane; k < net.super_.w; k += CREW) { spreadSupers(k); }
  storageBarrier();
  for (var k = lane; k < net.clusterCount; k += CREW) { spreadClusters(k); }
}

@compute @workgroup_size(LANES)
fn decodeNodes(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let v = id.x;
  var z: Code;
  if (v < net.vertexCount) {
    let first = graph[net.fine.x + v]; let last = graph[net.fine.x + v + 1u];
    var around: Code;
    for (var k = first; k < last; k++) { let at = (graph[k] * 2u + 1u) * C; for (var c = 0u; c < C; c++) { around[c] += nodes[at + c]; } }
    for (var c = 0u; c < C; c++) { around[c] /= real(last - first); }
    var x = dense(PROJ_W, PROJ_B, around);
    let above = (graph[net.fine.z + v] * 3u + 2u) * C;
    for (var c = 0u; c < C; c++) { x[c] += nodes[v * 2u * C + c] + clusters[above + c]; }
    let even = normalized(x);
    for (var c = 0u; c < C; c++) { x[c] += row(B4, c); }
    for (var w = 0u; w < 2u * C; w++) {
      var s = row(B3, w);
      for (var i = 0u; i < C; i++) { s += weights[W3 + i * 2u * C + w] * even[i]; }
      let wide = gelu(s);
      for (var c = 0u; c < C; c++) { x[c] += weights[W4 + w * C + c] * wide; }
    }
    z = normalized(x);
    let aimed = dense(D1_W, D1_B, z);
    var out = row(D2_B, 0u);
    for (var i = 0u; i < C; i++) { out += weights[D2_W + i] * silu(aimed[i]); }
    direction[v] = vec4f(tanh(clamp(vec3f(out.xyz), vec3f(-15.0), vec3f(15.0))) * pace.flip.xyz, 0.0);
  }
  // 整块布的平均编码：先在组内求和，scaleStep 再合起各组
  for (var c = 0u; c < C; c++) { sums[lane * C + c] = vec4f(z[c]); }
  workgroupBarrier();
  if (lane >= C) { return; }
  var sum = vec4f();
  for (var k = 0u; k < LANES; k++) { sum += sums[k * C + lane]; }
  pooled[group.x * C + lane] = sum;
}

// 由整块布的平均编码调整步长。每个线程管一个通道向量
@compute @workgroup_size(C)
fn scaleStep(@builtin(local_invocation_index) c: u32) {
  var sum = vec4f();
  for (var t = 0u; t * LANES < net.vertexCount; t++) { sum += pooled[t * C + c]; }
  sums[c] = sum / f32(net.vertexCount);
  workgroupBarrier();
  var hidden = row(S1_B, c);
  for (var i = 0u; i < C; i++) { hidden += weights[S1_W + i * C + c] * Vec(sums[i]); }
  let part = weights[S2_W + c] * silu(hidden);
  workgroupBarrier();
  sums[c] = vec4f(part);
  workgroupBarrier();
  if (c > 0u) { return; }
  var change = vec4f(row(S2_B, 0u));
  for (var i = 0u; i < C; i++) { change += sums[i]; }
  pace.step = vec4f(clamp(pace.step.xyz + 2.0 * tanh(change.xyz * 0.5) - 1.0, vec3f(SHORTEST), vec3f(net.longest)), pace.step.w);
  // 成对地走：每个坐标系后面紧跟着它的反向，相邻两次的偏差先抵消；四对合起来覆盖各轴翻转的全部组合
  let turn = (u32(pace.flip.w) + 1u) % 8u;
  let pair = turn / 2u;
  let mirrored = vec3f(1.0) - 2.0 * vec3f(f32(pair > 1u), f32(pair == 1u || pair == 3u), f32(pair == 1u || pair == 2u));
  pace.flip = vec4f(mirrored * select(1.0, -1.0, turn % 2u == 1u), f32(turn));
}
