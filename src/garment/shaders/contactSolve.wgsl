// 自碰撞：每子步把近于 distance 的两层布推开，并保证布面不互相穿过。
// 各接触并行计算，推开的位移先用定点整数累加到各顶点（原子加，与先后无关，结果可重复），再取加权平均、一起移动

// 按布点数的固定倍数直接派发，避免每轮接触求解都要间接派发。接触数仍可能更多，
// 每个线程以整个网格的线程数为步长遍历，覆盖所有已登记的接触与穿插。
const GROUP_SIZE = 64u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> previous: array<vec4f>;
/** 人台每子步带着各点走的位移 */
@group(0) @binding(3) var<storage, read> carried: array<vec4f>;
/** xyz 为各点被带着走的位移。w 在 applyTogether 中清零，推开时标记上一轮没有移动的顶点。 */
@group(0) @binding(14) var<storage, read_write> led: array<vec4f>;
@group(0) @binding(4) var<storage, read> contacts: array<vec4u>;
@group(0) @binding(5) var<storage, read> counts: vec2u;
/** 各顶点累加的位移（定点）与推它的接触的权重之和 */
@group(0) @binding(6) var<storage, read_write> sum: array<atomic<i32>>;
/** 各顶点这一子步相对 led 最多移动多远（定点） */
@group(0) @binding(7) var<storage, read_write> bound: array<atomic<u32>>;
/** 这一子步推开过的接触的权重，没有推开的全为 0 */
@group(0) @binding(8) var<storage, read_write> touching: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> velocity: array<vec4f>;
@group(0) @binding(10) var<storage, read> crossings: array<vec2u>;
@group(0) @binding(11) var<storage, read> edges: array<vec2u>;
@group(0) @binding(12) var<storage, read> faces: array<vec4u>;
/** 各条边两侧三角形的对角顶点，布的边缘只有一侧，另一个为 NONE */
@group(0) @binding(13) var<storage, read> opposite: array<vec2u>;
/** 上次查找接触时各点的位置 */
@group(0) @binding(15) var<storage, read> searched: array<vec4f>;
@group(0) @binding(16) var<storage, read> moves: array<Move>;
/** 这是第几个子步（从 1 开始） */
@group(0) @binding(17) var<uniform> substep: vec4u;
@group(0) @binding(18) var<storage, read> restPosition: array<vec4f>;
/** 子步开始时的间距、接触法线和有符号距离，迭代时只读。 */
@group(0) @binding(19) var<storage, read_write> separationAtStart: array<f32>;
@group(0) @binding(20) var<storage, read_write> gapAtStart: array<vec4f>;

/** 手臂、腿的一段圆台：两端的球心与半径，这一帧开始时（A、B）与结束时（toA、toB） */
struct Limb {
  A: vec4f,
  B: vec4f,
  toA: vec4f,
  toB: vec4f,
}
@group(0) @binding(21) var<storage, read> limbs: array<Limb>;

/** 定点的单位：位置 10 纳米，速度 10 微米每秒 */
const FIXED_SPEED = 1e5;
const FREE = 0xffffffffu;
const NONE = 0xffffffffu;
/** 一对接触的间隙最多用掉这一比例，两侧各占一半：都按上限相向而行也碰不到 */
const SHARE = 0.9;
/** 一对接触两侧被带着走的位移，相差最多用掉间隙的这一比例，见 followTogether */
const DRIFT = 0.2;
/** 边与三角形平面夹角正弦的下限，见 untangle */
const GRAZING = 0.2;
/** 快碰到的接触在平均时最多顶这么多个间隙正常的接触，见 pushContact */
const URGENT = 32.0;
/** 提前排除时为单精度舍入留的余量（米） */
const ROUNDING = 1e-5;

fn accumulate(v: u32, by: vec3f, unit: f32, weight: i32) {
  let q = vec3i(round(by * unit)) * weight;
  atomicAdd(&sum[v * 4u], q.x);
  atomicAdd(&sum[v * 4u + 1u], q.y);
  atomicAdd(&sum[v * 4u + 2u], q.z);
  atomicAdd(&sum[v * 4u + 3u], weight);
}

/** 取出累加的平均位移，清零 */
fn collect(v: u32, unit: f32) -> vec3f {
  if (atomicLoad(&sum[v * 4u + 3u]) == 0) { return vec3f(0.0); }
  let q = vec3i(atomicExchange(&sum[v * 4u], 0), atomicExchange(&sum[v * 4u + 1u], 0), atomicExchange(&sum[v * 4u + 2u], 0));
  let n = atomicExchange(&sum[v * 4u + 3u], 0);
  return vec3f(q) / (unit * f32(max(n, 1)));
}

fn measure(edgeEdge: bool, a: vec3f, b: vec3f, c: vec3f, d: vec3f, inside: bool) -> Gap {
  if (edgeEdge) { return edgeGap(a, b, c, d, inside); }
  return faceGap(a, b, c, d, inside);
}

struct Contact {
  v: vec4u,
  edgeEdge: bool,
}

fn contactAt(c: u32) -> Contact { return Contact(vec4u(contacts[c].x & ~EDGE_EDGE, contacts[c].yzw), (contacts[c].x & EDGE_EDGE) != 0u); }

// 一帧开头各点被带着走的位移（led）就是锚点的位移，各子步接着调整。肘窝、腋下夹着的布两边锚点走得不一样，位移差大过间隙时，
// 光是跟着锚点走就会互相穿过，所以让它们的位移向共同的位移靠拢、一起走，两侧才有余地推开
@compute @workgroup_size(GROUP_SIZE)
fn followAnchors(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < params.vertexCount) { led[id.x] = carried[id.x]; }
}

@compute @workgroup_size(GROUP_SIZE)
fn measureStart(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) { measureContact(c); }
}

fn measureContact(c: u32) {
  let contact = contactAt(c);
  let v = contact.v;
  let a = previous[v.x].xyz;
  let b = previous[v.y].xyz;
  let p = previous[v.z].xyz;
  let q = previous[v.w].xyz;
  separationAtStart[c] = separation(contact.edgeEdge, a, b, p, q);
  let g = measure(contact.edgeEdge, a, b, p, q, false);
  gapAtStart[c] = vec4f(g.normal, g.distance);
}

@compute @workgroup_size(GROUP_SIZE)
fn followTogether(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) { followContact(c); }
}

fn followContact(c: u32) {
  let contact = contactAt(c);
  let v = contact.v;
  let apart = spread(contact.edgeEdge, led[v.x].xyz, led[v.y].xyz, led[v.z].xyz, led[v.w].xyz);
  let room = separationAtStart[c] * DRIFT;
  if (apart <= room) { return; }
  // 固定点只能在锚点上，有固定点时都跟着它走
  var pinned: vec4f;
  for (var k = 0u; k < 4u; k++) { pinned[k] = select(0.0, 1.0, previous[v[k]].w == 0.0); }
  let fixed = dot(pinned, vec4f(1.0));
  let share = select(vec4f(0.25), pinned / max(fixed, 1.0), fixed > 0.0);
  let together = led[v.x].xyz * share.x + led[v.y].xyz * share.y + led[v.z].xyz * share.z + led[v.w].xyz * share.w;
  for (var k = 0u; k < 4u; k++) { if (pinned[k] == 0.0) { accumulate(v[k], (together - led[v[k]].xyz) * (1.0 - room / apart), FIXED, 1); } }
}

// 布层共同位移与分离位移必须遵守同一个坐板接触面，否则自碰撞的行程限制会把布压回板内。
fn boardCorrection(p: vec3f) -> vec3f {
  if (params.boardRound > 0.0) {
    let top = mix(params.stoolFrom, params.stoolTo, f32(substep.x) / params.substeps);
    if (top > params.floor && abs(p.y - top + params.boardY) < params.boardY + params.thickness) {
      return onBoard(p, p, top, vec3f(0.0)) - p;
    }
  }
  return vec3f(0.0);
}

@compute @workgroup_size(GROUP_SIZE)
fn applyTogether(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  var movement = led[i].xyz + collect(i, FIXED);
  movement += boardCorrection(previous[i].xyz + movement);
  // 多层一起下落时，上一层不能把已经着地的布继续带进地面。
  led[i] = vec4f(movement.x, max(movement.y, params.floor - previous[i].y), movement.z, 0.0);
}

// 每子步一次：两侧各自相对 led 的移动不超过剩下的间隙的一半；led 之间的相对移动（人台带着两层布靠近）先扣掉
@compute @workgroup_size(GROUP_SIZE)
fn boundMoves(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) { boundContact(c); }
}

fn boundContact(c: u32) {
  touching[c] = vec4f(0.0);
  let contact = contactAt(c);
  let v = contact.v;
  let m0 = led[v.x].xyz;
  let m1 = led[v.y].xyz;
  let m2 = led[v.z].xyz;
  let m3 = led[v.w].xyz;
  let between = separationAtStart[c];
  let drift = spread(contact.edgeEdge, m0, m1, m2, m3);
  let room = u32(max(between - drift, 0.0) * SHARE * 0.5 * FIXED);
  for (var k = 0u; k < 4u; k++) { atomicMin(&bound[v[k]], room); }
}

/** 一对接触两侧的位移最多相差多少 */
fn spread(edgeEdge: bool, a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> f32 {
  let first = max(distance(a, c), distance(a, d));
  return max(first, select(distance(a, b), max(distance(b, c), distance(b, d)), edgeEdge));
}

/** 一对接触相距多远（不分在哪一侧） */
fn separation(edgeEdge: bool, a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> f32 {
  if (edgeEdge) { return segmentDistance(a, b, c, d); }
  return triangleDistance(a, b, c, d);
}

// 两侧的重心权重各自和为 1。可动权重合计不足 1，说明接触两侧都受固定点约束。
fn contactMobility(inverseMass: vec4f, weight: vec4f) -> f32 {
  let movable = min(1.0, dot(abs(weight), select(vec4f(0.0), vec4f(1.0), inverseMass > vec4f(0.0))));
  return movable * movable;
}

// 只剩一个权重为 t 的自由点时，位移和速度投影都要除以 t。缝边能多撑开的距离
// 至多是 t² × 布层间距。仅当它不足一个定点单位时才衰减响应，避免放大舍入误差。
fn contactResponse(mobility: f32) -> f32 {
  return min(1.0, mobility * params.distance * FIXED);
}

// 腰头等固定缝边已把多层布压紧，不能把它们撑到自由布面的厚度。
fn contactSpacing(contact: Contact, mobility: f32) -> f32 {
  if (mobility == 1.0) { return params.distance; }
  let v = contact.v;
  let rest = separation(contact.edgeEdge, restPosition[v.x].xyz, restPosition[v.y].xyz, restPosition[v.z].xyz, restPosition[v.w].xyz);
  return mix(min(params.distance, rest), params.distance, mobility);
}

// 每子步几遍：各接触并行推开、取平均，一处牵连好几个接触时一遍推不到位
@compute @workgroup_size(GROUP_SIZE)
fn pushApart(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) { pushContact(c); }
}

fn pushContact(c: u32) {
  let contact = contactAt(c);
  let v = contact.v;
  let w = vec4f(x[v.x].w, x[v.y].w, x[v.z].w, x[v.w].w);
  // 四个顶点都没移动且这对接触在本子步从未受压，重复计算只会得到同一结果。
  if (led[v.x].w + led[v.y].w + led[v.z].w + led[v.w].w == 4.0 && all(touching[c] == vec4f(0.0))) { return; }
  var gap = measure(contact.edgeEdge, x[v.x].xyz, x[v.y].xyz, x[v.z].xyz, x[v.w].xyz, true);
  if (!gap.valid) { return; }
  let before = gapAtStart[c];
  if (dot(before.xyz, before.xyz) == 0.0) { return; }
  // 在哪一侧取自这一子步开始时。两条边转过平行的位置时叉积得到的法线会反向，所以按两次法线的夹角判断
  if ((dot(gap.normal, before.xyz) < 0.0) != (before.w < 0.0)) {
    gap.normal = -gap.normal;
    gap.distance = -gap.distance;
  }
  let total = dot(w, gap.weight * gap.weight);
  if (total == 0.0) { return; }
  // 接触两侧各自的重心权重之和为 1。只有两侧都覆盖门襟时才允许压缩，缝边处连续过渡。
  let rest = vec4f(restPosition[v.x].w, restPosition[v.y].w, restPosition[v.z].w, restPosition[v.w].w);
  let mask = select(vec4f(0.0), vec4f(1.0), rest <= vec4f(0.0));
  let overlap = max(dot(abs(gap.weight), mask) - 1.0, 0.0);
  // 解开的纽扣跟随里襟，在扣面与外襟接触时额外留出扣脚和扣面的空间。
  let button = dot(abs(gap.weight), max(-rest, vec4f(0.0)));
  let mobility = contactMobility(w, gap.weight);
  let spacing = contactSpacing(contact, mobility);
  let free = mix(spacing, params.placketGap + button, overlap);
  let limit = mix(spacing, params.compressedGap + button, overlap);
  // 布层受压时有弹性，压实后阻止相穿。每个子步限制回弹距离，防止给布注入过多能量。
  let recovery = abs(before.w) + params.recovery;
  let elastic = (free - gap.distance) * total / (total + params.compression * overlap);
  let depth = contactResponse(mobility) * min(recovery - gap.distance, max(limit - gap.distance, elastic));
  if (depth <= 0.0) { return; }
  touching[c] = gap.weight;
  // 褶角压皱时，一点同时被几层布往不同方向推。间隙越小权重越大：若一律平均，推力互相抵消，快碰到的一对会被越压越近。
  // 而每子步只许走剩余间隙的一部分（boundMoves），间隙趋近于 0 后就再也推不开，直到舍入误差让布翻到另一侧
  let urgency = i32(clamp(spacing / max(abs(before.w), 1e-9), 1.0, URGENT));
  for (var k = 0u; k < 4u; k++) { if (w[k] > 0.0) { accumulate(v[k], gap.normal * (w[k] * gap.weight[k] * depth / total), FIXED, urgency); } }
}

// 解开已经穿插的地方（Volino 2006「Resolving Surface Collisions through Intersection Contour Minimization」）：
// 边 e 从三角形（法线 n）中穿过，交线从穿过的那一点沿边两侧的三角形伸出去，方向为 R；
// 边相对三角形沿 Σ(R − 2 (e·R) / (e·n) n) 移动时，交线缩短得最快
@compute @workgroup_size(GROUP_SIZE)
fn untangle(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.y; c += groups.x * GROUP_SIZE) { untangleCrossing(c); }
}

fn untangleCrossing(c: u32) {
  let pair = crossings[c];
  let e = edges[pair.x];
  let f = faces[pair.y];
  let a = x[e.x];
  let b = x[e.y];
  let hit = pierce(a.xyz, b.xyz, x[f.x].xyz, x[f.y].xyz, x[f.z].xyz);
  if (!hit.valid) { return; }
  let n = hit.normal;
  let along = normalize(b.xyz - a.xyz);
  let en = dot(along, n);
  let steep = select(en, select(GRAZING, -GRAZING, en < 0.0), abs(en) < GRAZING);
  var g = vec3f(0.0);
  for (var side = 0u; side < 2u; side++) {
    let o = opposite[pair.x][side];
    if (o == NONE) { continue; }
    let m = cross(along, x[o].xyz - a.xyz);
    var r = cross(m, n);
    let l = length(r);
    if (l < 1e-9) { continue; }
    // 取朝这一侧三角形里面的方向
    r *= select(1.0, -1.0, dot(r, cross(m, along)) < 0.0) / l;
    g += r - n * (2.0 * dot(along, r) / steep);
  }
  let l = length(g);
  let total = a.w * (1.0 - hit.s) * (1.0 - hit.s) + b.w * hit.s * hit.s + dot(vec3f(x[f.x].w, x[f.y].w, x[f.z].w), hit.weight * hit.weight);
  if (l < 1e-9 || total == 0.0) { return; }
  let by = g * (params.untangle / (l * total));
  accumulate(e.x, by * (a.w * (1.0 - hit.s)), FIXED, 1);
  accumulate(e.y, by * (b.w * hit.s), FIXED, 1);
  for (var k = 0u; k < 3u; k++) { accumulate(f[k], -by * (x[f[k]].w * hit.weight[k]), FIXED, 1); }
}

/** p 离 center 超过 radius 时拉回到这么远 */
fn within(p: vec3f, center: vec3f, radius: f32) -> vec3f {
  let away = p - center;
  return center + away * min(1.0, radius / max(length(away), 1e-12));
}

@compute @workgroup_size(GROUP_SIZE)
fn applyPushes(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let by = collect(i, FIXED);
  let room = atomicLoad(&bound[i]);
  if (x[i].w == 0.0) { return; }
  // 查找时留了 slack 的余量，一对接触两侧各占一半：离预计走过的这一段不超过它，就碰不到没有登记过的布
  let share = (f32((substep.x - 1u) % u32(params.searchInterval)) + 1.0) / params.searchInterval;
  let start = searched[i].xyz + moves[i].led * share;
  let own = moves[i].own;
  // 分开褶层时也要求解板面接触，随后仍受自碰撞的安全行程限制。
  let candidate = x[i].xyz + by;
  let proposed = candidate + boardCorrection(candidate);
  let gone = clamp(dot(proposed - start, own) / max(dot(own, own), 1e-12), 0.0, share);
  var p = within(proposed, start + own * gone, params.slack / 2.0);
  if (room != FREE) { p = within(p, previous[i].xyz + led[i].xyz, f32(room) / FIXED); }
  led[i].w = select(0.0, 1.0, all(p == x[i].xyz));
  x[i] = vec4f(p, x[i].w);
}

// 布贴着布是非弹性的、有摩擦：消去贴着的两处的相对速度，推开的位移不变成弹开的速度
@compute @workgroup_size(GROUP_SIZE)
fn dampContacts(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) { dampContact(c); }
}

fn dampContact(c: u32) {
  let k = touching[c];
  if (all(k == vec4f(0.0))) { return; }
  let contact = contactAt(c);
  let v = contact.v;
  let w = vec4f(x[v.x].w, x[v.y].w, x[v.z].w, x[v.w].w);
  var relative = velocity[v.x].xyz * k.x + velocity[v.y].xyz * k.y + velocity[v.z].xyz * k.z + velocity[v.w].xyz * k.w;
  // 重叠的门襟是可以滑动的布边，切向减速不能超过法向冲量乘以摩擦系数。
  let rest = vec4f(restPosition[v.x].w, restPosition[v.y].w, restPosition[v.z].w, restPosition[v.w].w);
  if (dot(abs(k), select(vec4f(0.0), vec4f(1.0), rest <= vec4f(0.0))) > 1.0) {
    let n = measure(contact.edgeEdge, x[v.x].xyz, x[v.y].xyz, x[v.z].xyz, x[v.w].xyz, false).normal;
    let impact = dot(relative, n);
    let slide = relative - n * impact;
    relative = n * impact + slide * min(1.0, params.friction * abs(impact) / max(length(slide), 1e-9));
  }
  relative *= contactResponse(contactMobility(w, k));
  let total = dot(w, k * k);
  for (var i = 0u; i < 4u; i++) { if (w[i] > 0.0) { accumulate(v[i], -relative * (w[i] * k[i] / total), FIXED_SPEED, 1); } }
}

@compute @workgroup_size(GROUP_SIZE)
fn applyDamping(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  velocity[i] += vec4f(collect(i, FIXED_SPEED), 0.0);
  // 下一子步重新求上限
  atomicStore(&bound[i], FREE);
}

// 静止的人台不再是拖动时唯一的参照。用抓取后的布速预测布层共同运动，固定点仍跟随人台。
@compute @workgroup_size(GROUP_SIZE)
fn followDrag(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let base = carried[i].xyz;
  let displacement = within(velocity[i].xyz * params.h, base, gripTravel(params));
  led[i] = vec4f(select(base, displacement, x[i].w > 0.0), 0.0);
}

/** 圆台把三角形往外推：推在三角形的哪一处（重心坐标）、朝哪边、多深 */
struct Press {
  weight: vec3f,
  away: vec3f,
  depth: f32,
}

fn deeper(best: Press, a: vec4f, b: vec4f, s: f32, weight: vec3f, p: vec3f, q: vec3f, r: vec3f) -> Press {
  let on = mix(a, b, s);
  let away = p * weight.x + q * weight.y + r * weight.z - on.xyz;
  let depth = on.w - length(away);
  if (depth > best.depth) { return Press(weight, away, depth); }
  return best;
}

/** 圆台陷进三角形最深的一处。最近处在轴线的一端、三角形的一个角，或两者的公垂线上 */
fn sinkIn(a: vec4f, b: vec4f, p: vec3f, q: vec3f, r: vec3f) -> Press {
  var press: Press;
  press = deeper(press, a, b, 0.0, nearestOnTriangle(a.xyz, p, q, r), p, q, r);
  press = deeper(press, a, b, 1.0, nearestOnTriangle(b.xyz, p, q, r), p, q, r);
  let corners = array<vec3f, 3>(p, q, r);
  for (var k = 0u; k < 3u; k++) {
    var corner = vec3f(0.0);
    corner[k] = 1.0;
    press = deeper(press, a, b, nearestOnSegment(corners[k], a.xyz, b.xyz), corner, p, q, r);
    let next = (k + 1u) % 3u;
    let edge = edgeGap(a.xyz, b.xyz, corners[k], corners[next], true);
    if (!edge.valid) { continue; }
    var along = vec3f(0.0);
    along[k] = -edge.weight.z;
    along[next] = -edge.weight.w;
    press = deeper(press, a, b, edge.weight.y, along, p, q, r);
  }
  return press;
}

/**
 * 圆台的轴线已经穿过三角形：离轴线的方向时左时右，照它推不出来。圆台只有远端是空的，布从那一头退出去，
 * 每次最多退一个半径。没有穿过时深度为 0
 */
fn slipOff(a: vec4f, b: vec4f, p: vec3f, q: vec3f, r: vec3f) -> Press {
  var none: Press;
  let normal = cross(q - p, r - p);
  let near = dot(a.xyz - p, normal);
  let far = dot(b.xyz - p, normal);
  if (near * far >= 0.0) { return none; }
  let hit = mix(a.xyz, b.xyz, near / (near - far));
  let area = dot(normal, normal);
  let weight = vec3f(dot(cross(r - q, hit - q), normal), dot(cross(p - r, hit - r), normal), dot(cross(q - p, hit - p), normal)) / area;
  if (any(weight < vec3f(0.0))) { return none; }
  return Press(weight, b.xyz - a.xyz, b.w);
}

// 同一子步内障碍物位置固定。每种障碍物首轮全查，之后只重查上轮有顶点收到修正的面。
// 记录累加次数而非合位移，保留修正相抵或舍入为零的接触。
@group(0) @binding(22) var<storage, read_write> affected: array<u32>;
fn stillFace(f: vec3u) -> bool {
  return substep.y != 0u && (affected[f.x] | affected[f.y] | affected[f.z]) == 0u;
}

// 手臂、腿推开布的三角形。人台平时只与布点接触（motion.wgsl）；宽大的袖子被风绷开、裙子被拽着绷在大腿上时，
// 手臂、腿会从几个布点之间钻出去。布点已隔开一个布厚，这里只要求三角形不陷进去
@compute @workgroup_size(GROUP_SIZE)
fn pushLimbs(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.faceCount) { return; }
  let f = faces[id.x].xyz;
  if (stillFace(f)) { return; }
  let p = x[f.x].xyz;
  let q = x[f.y].xyz;
  let r = x[f.z].xyz;
  let w = vec3f(x[f.x].w, x[f.y].w, x[f.z].w);
  // 三角形上任一点离轴线的距离平方，不小于三个角中最近的距离平方减去最长边平方的三分之一。
  // 大多数三角形罩在腿外，据此跳过，不必逐边求陷进多深
  let size = max(distance(p, q), distance(p, r));
  let sag2 = max(dot(p - q, p - q), max(dot(q - r, q - r), dot(r - p, r - p))) / 3.0;
  for (var i = 0u; i < arrayLength(&limbs); i++) {
    let t = f32(substep.x) / params.substeps;
    let a = mix(limbs[i].A, limbs[i].toA, t);
    let b = mix(limbs[i].B, limbs[i].toB, t);
    let widest = max(a.w, b.w) + ROUNDING;
    let first = pointSegmentDistance(p, a.xyz, b.xyz);
    if (first > widest + size) { continue; }
    let nearest = min(first, min(pointSegmentDistance(q, a.xyz, b.xyz), pointSegmentDistance(r, a.xyz, b.xyz)));
    if (nearest * nearest - sag2 > widest * widest) { continue; }
    var press = slipOff(a, b, p, q, r);
    if (press.depth == 0.0) { press = sinkIn(a, b, p, q, r); }
    let gap = length(press.away);
    let total = dot(w, press.weight * press.weight);
    let at = p * press.weight.x + q * press.weight.y + r * press.weight.z;
    // 压在小腿、脚背下面的布不算陷进去，否则会被推到地面以下
    let height = at.y - params.floor;
    if (press.depth <= 0.0 || height < params.underfoot || gap < 1e-9 || total == 0.0) { continue; }
    for (var k = 0u; k < 3u; k++) {
      let share = w[k] * press.weight[k];
      if (share > 0.0) { accumulate(f[k], press.away * (share * press.depth / (total * gap)), FIXED, 1); }
    }
  }
}

/** 每个三角形沿边取几段，在分点上量离坐板多远 */
const BOARD_STEPS = 4u;

// 逐点推离坐板（motion.wgsl 的 constrain）管不到顶点之间：边比板还厚时，三个顶点都在板外，板角仍会从三角形中间戳出来。
// 找出三角形上陷得最深的一点推到板外，位移按重心权重分给三个顶点
@compute @workgroup_size(GROUP_SIZE)
fn pushBoard(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.faceCount) { return; }
  let f = faces[id.x].xyz;
  if (stillFace(f)) { return; }
  let corners = mat3x3f(x[f.x].xyz, x[f.y].xyz, x[f.z].xyz);
  let top = mix(params.stoolFrom, params.stoolTo, f32(substep.x) / params.substeps);
  let height = vec3f(corners[0].y, corners[1].y, corners[2].y) - top;
  if (all(height > vec3f(params.thickness)) || all(height < vec3f(-2.0 * params.boardY - params.thickness))) { return; }
  var away = vec3f(0.0);
  var weight = vec3f(0.0);
  for (var i = 0u; i <= BOARD_STEPS; i++) {
    for (var j = 0u; j <= BOARD_STEPS - i; j++) {
      let share = vec3f(vec3u(i, j, BOARD_STEPS - i - j)) / f32(BOARD_STEPS);
      let p = corners * share;
      let out = onBoard(p, p, top, vec3f(0.0)) - p;
      if (dot(out, out) > dot(away, away)) {
        away = out;
        weight = share;
      }
    }
  }
  let w = vec3f(x[f.x].w, x[f.y].w, x[f.z].w);
  let total = dot(w, weight * weight);
  if (total == 0.0) { return; }
  for (var k = 0u; k < 3u; k++) {
    let share = w[k] * weight[k];
    if (share > 0.0) { accumulate(f[k], away * (share / total), FIXED, 1); }
  }
}

/** 逐个三角形推离手臂、腿、坐板之后，各顶点一起移动 */
@compute @workgroup_size(GROUP_SIZE)
fn applyFaces(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.vertexCount) { return; }
  affected[id.x] = u32(atomicLoad(&sum[id.x * 4u + 3u]));
  if (affected[id.x] != 0u) { x[id.x] += vec4f(collect(id.x, FIXED), 0.0); }
}

// 共同运动是预测值。拉扯时若几层布的预测不同，推开后还需用子步起点的实际间隙检查一次。
// 可以限制总位移，也可以只限制朝对面的位移，允许沿布面滑动。每一对选保留行程更多的
// 同一种界限，不能四个点各选各的。近乎平行的边没有公共法线，只用距离。
@compute @workgroup_size(GROUP_SIZE)
fn sweepDrag(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) { sweepContact(c); }
}

fn sweepContact(c: u32) {
  let contact = contactAt(c);
  let v = contact.v;
  let gap = gapAtStart[c];
  let drift = spread(contact.edgeEdge, carried[v.x].xyz, carried[v.y].xyz, carried[v.z].xyz, carried[v.w].xyz);
  let room = max(0.0, separationAtStart[c] - drift) * SHARE * 0.5;
  let normalRoom = (abs(gap.w) - drift) * SHARE * 0.5;
  var radial = vec4f(1.0);
  var projected = vec4f(1.0);
  for (var k = 0u; k < 4u; k++) {
    let i = v[k];
    let displacement = x[i].xyz - previous[i].xyz - carried[i].xyz;
    let travel = length(displacement);
    let side = select(-1.0, 1.0, k == 0u || (k == 1u && contact.edgeEdge));
    let closing = -side * sign(gap.w) * dot(displacement, gap.xyz);
    if (travel > room) { radial[k] = room / travel; }
    if (normalRoom > 0.0 && closing > normalRoom) { projected[k] = normalRoom / closing; }
  }
  let useNormal = normalRoom > 0.0 && dot(projected, vec4f(1.0)) > dot(radial, vec4f(1.0));
  let safe = select(radial, projected, useNormal);
  // 推开阶段已清空 sum。复用各点的第一项记需要撤回的最大比例，下一步取走并清零。
  for (var k = 0u; k < 4u; k++) {
    if (safe[k] < 1.0) { atomicMax(&sum[4u * v[k]], i32(ceil((1.0 - safe[k]) * FIXED))); }
  }
}

@compute @workgroup_size(GROUP_SIZE)
fn limitDrag(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let undo = atomicExchange(&sum[4u * i], 0);
  if (undo == 0 || x[i].w == 0.0) { return; }
  let base = previous[i].xyz + carried[i].xyz;
  x[i] = vec4f(mix(x[i].xyz, base, f32(undo) / FIXED), x[i].w);
}
