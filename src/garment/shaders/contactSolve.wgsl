// 自碰撞：两层布近于 distance 时互相推开，相对滑动时有摩擦；每次迭代的位移截断到布面不会互相穿过为止。
// 能量取自 NeDO（Zhou 等 2026），截断取自 Newton 的 Divide and Truncate（Chen 等，Apache-2.0，见 scripts/licenses/tinynedo-notice.txt）

// 按布点数直接派发，避免每次迭代都要间接派发。接触数可能远多于布点数，
// 每个线程以整个网格的线程数为步长遍历，覆盖所有已登记的接触与穿插。
const GROUP_SIZE = 64u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> previous: array<vec4f>;
@group(0) @binding(3) var<storage, read> contacts: array<vec4u>;
@group(0) @binding(4) var<storage, read> counts: vec2u;
@group(0) @binding(5) var<storage, read> restPosition: array<vec4f>;
@group(0) @binding(6) var<storage, read> crossings: array<vec2u>;
@group(0) @binding(7) var<storage, read> edges: array<vec2u>;
@group(0) @binding(8) var<storage, read> faces: array<vec4u>;
/** 各条边两侧三角形的对角顶点，布的边缘只有一侧，另一个为 NONE */
@group(0) @binding(9) var<storage, read> opposite: array<vec2u>;
/** 这是第几个子步（从 1 开始） */
@group(0) @binding(10) var<uniform> substep: vec4u;
/** 这次迭代想走到的位置（motion.wgsl） */
@group(0) @binding(11) var<storage, read> candidate: array<vec4f>;
/** 各点最多走想走的位移的几成。非负浮点数按位转成无符号整数后仍单调，可以直接取原子最小 */
@group(0) @binding(12) var<storage, read_write> fraction: array<atomic<u32>>;
/** 手臂、腿的一段圆台：两端的球心与半径，这一帧开始时（A、B）与结束时（toA、toB） */
struct Limb {
  A: vec4f,
  B: vec4f,
  toA: vec4f,
  toB: vec4f,
}
@group(0) @binding(13) var<storage, read> limbs: array<Limb>;

const NONE = 0xffffffffu;
/** 边与三角形平面夹角正弦的下限，见 untangle */
const GRAZING = 0.2;
/** 相对滑动快于这个速度（米 / 秒）时摩擦力达到上限 */
const SLIDING = 0.01;
/** 每次迭代最多用掉离分界面距离的这一比例 */
const SHARE = 0.9;
/** 分界面离两侧各至少留间隙的这一比例 */
const LEAST = 0.05;
/**
 * 两层布各离分界面至少这么远（米）。手臂把几层袖子夹死在腋下时间隙一再被挤小，留 0.05 毫米会守不住，布从那里穿过去；
 * 留到 0.6 毫米，紧贴着的褶裥又会被冻住，跟不上人台
 */
const CLEARANCE = 3e-4;

struct Contact {
  v: vec4u,
  edgeEdge: bool,
}

fn contactAt(c: u32) -> Contact { return Contact(vec4u(contacts[c].x & ~EDGE_EDGE, contacts[c].yzw), (contacts[c].x & EDGE_EDGE) != 0u); }

fn measure(edgeEdge: bool, a: vec3f, b: vec3f, c: vec3f, d: vec3f, inside: bool) -> Gap {
  if (edgeEdge) { return edgeGap(a, b, c, d, inside); }
  return faceGap(a, b, c, d, inside);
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

// 腰头等固定缝边已把多层布压紧，不能把它们撑到自由布面的厚度。
fn contactSpacing(contact: Contact, mobility: f32) -> f32 {
  if (mobility == 1.0) { return params.distance; }
  let v = contact.v;
  let rest = separation(contact.edgeEdge, restPosition[v.x].xyz, restPosition[v.y].xyz, restPosition[v.z].xyz, restPosition[v.w].xyz);
  return mix(min(params.distance, rest), params.distance, mobility);
}

@compute @workgroup_size(GROUP_SIZE)
fn pressContacts(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) { pressContact(c); }
}

/** 有手臂、腿的人台：接触与圆台推布的力一次算完 */
@compute @workgroup_size(GROUP_SIZE)
fn pressAround(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) { pressContact(c); }
  if (id.x < params.faceCount) { pushLimbs(id.x); }
}

fn pressContact(c: u32) {
  let contact = contactAt(c);
  let v = contact.v;
  let p = mat4x4f(x[v.x], x[v.y], x[v.z], x[v.w]);
  var gap = measure(contact.edgeEdge, p[0].xyz, p[1].xyz, p[2].xyz, p[3].xyz, true);
  if (!gap.valid) { return; }
  // 布面从不互相穿过，所以现在在哪一侧就从哪一侧推开
  if (gap.distance < 0.0) {
    gap.normal = -gap.normal;
    gap.distance = -gap.distance;
  }
  // 接触两侧各自的重心权重之和为 1。只有两侧都覆盖门襟时才允许压缩，缝边处连续过渡。
  let rest = vec4f(restPosition[v.x].w, restPosition[v.y].w, restPosition[v.z].w, restPosition[v.w].w);
  let mask = select(vec4f(0.0), vec4f(1.0), rest <= vec4f(0.0));
  let overlap = max(dot(abs(gap.weight), mask) - 1.0, 0.0);
  // 解开的纽扣跟随里襟，在扣面与外襟接触时额外留出扣脚和扣面的空间。
  let button = dot(abs(gap.weight), max(-rest, vec4f(0.0)));
  let mobility = contactMobility(vec4f(p[0].w, p[1].w, p[2].w, p[3].w), gap.weight);
  let spacing = mix(contactSpacing(contact, mobility), params.placketGap + button, overlap);
  let depth = spacing - gap.distance;
  if (depth <= 0.0 || spacing <= 0.0) { return; }
  let load = params.contact * depth * depth / spacing;
  let moved = (p - mat4x4f(previous[v.x], previous[v.y], previous[v.z], previous[v.w])) * gap.weight;
  let slip = moved.xyz - gap.normal * dot(moved.xyz, gap.normal);
  let ratio = min(length(slip) / (SLIDING * params.h), 1.0);
  let rub = slip * (params.friction * load * ratio * (2.0 - ratio) / max(length(slip), 1e-12));
  for (var k = 0u; k < 4u; k++) { pull(v[k], (gap.normal * load - rub) * gap.weight[k]); }
}

/** 沿 axis 量，第一组点在第二组点外侧多远；near 为第二组最靠外的位置 */
struct Divide {
  axis: vec3f,
  near: f32,
  gap: f32,
}

/** first：前几个点属于第一组（点面为 1，边边为 2）。数值都相对第一个点，减小舍入误差 */
fn divide(axis: vec3f, d: mat4x3f, first: u32) -> Divide {
  let along = axis * d;
  let near = select(max(along.y, max(along.z, along.w)), max(along.z, along.w), first == 2u);
  return Divide(axis, near, select(0.0, min(0.0, along.y), first == 2u) - near);
}

/** 两组点最近处的连线 */
fn closestAxis(contact: Contact, p: mat4x4f) -> vec3f {
  let a = p[0].xyz;
  if (contact.edgeEdge) {
    let at = closestOnEdges(a, p[1].xyz, p[2].xyz, p[3].xyz);
    return mix(a, p[1].xyz, at.x) - mix(p[2].xyz, p[3].xyz, at.y);
  }
  let w = nearestOnTriangle(a, p[1].xyz, p[2].xyz, p[3].xyz);
  return a - (p[1].xyz * w.x + p[2].xyz * w.y + p[3].xyz * w.z);
}

/** 一对接触之间的分界面，各点离它还能走多远、想朝它走多远（米） */
struct Border {
  /** 从第二组点指向第一组点 */
  axis: vec3f,
  room: vec4f,
  toward: vec4f,
  first: vec4<bool>,
}

// 在两块布之间取一个分界面，谁也不许越过它，布面就不会相穿。分界面按两侧靠近的快慢分配间隙：
// 一侧退开、另一侧跟上时几乎整个间隙都让给跟上的一侧，夹在一起的布能随人台一起走
fn borderOf(contact: Contact) -> Border {
  let v = contact.v;
  let isFirst = vec4<bool>(true, contact.edgeEdge, false, false);
  let free = Border(vec3f(0.0), vec4f(0.0), vec4f(0.0), isFirst);
  let p = mat4x4f(x[v.x], x[v.y], x[v.z], x[v.w]);
  let steps = mat4x3f(candidate[v.x].xyz - p[0].xyz, candidate[v.y].xyz - p[1].xyz, candidate[v.z].xyz - p[2].xyz, candidate[v.w].xyz - p[3].xyz);
  let axis = closestAxis(contact, p);
  let far = length(axis);
  let first = select(1u, 2u, contact.edgeEdge);
  let reach = max(length(steps[0]), max(length(steps[1]), max(length(steps[2]), length(steps[3]))));
  if (2.0 * reach < far * SHARE * LEAST) { return free; }
  let d = mat4x3f(vec3f(0.0), p[1].xyz - p[0].xyz, p[2].xyz - p[0].xyz, p[3].xyz - p[0].xyz);
  var best = divide(axis / max(far, 1e-12), d, first);
  if (best.gap < 2.0 * CLEARANCE) {
    // 贴得太近，最近点的连线方向不可靠，改用公共法线
    let g = measure(contact.edgeEdge, p[0].xyz, p[1].xyz, p[2].xyz, p[3].xyz, false);
    let other = divide(select(g.normal, -g.normal, g.distance < 0.0), d, first);
    if (other.gap > best.gap) { best = other; }
  }
  if (best.gap <= 0.0) { return free; }
  let along = best.axis * steps;
  let toward = max(select(along, -along, isFirst), vec4f(0.0));
  let ahead = max(toward.x, select(0.0, toward.y, contact.edgeEdge));
  let behind = max(select(toward.y, 0.0, contact.edgeEdge), max(toward.z, toward.w));
  if (ahead + behind == 0.0) { return free; }
  let least = max(LEAST, CLEARANCE / best.gap);
  let border = best.near + best.gap * select(0.5, clamp(behind / (ahead + behind), least, 1.0 - least), best.gap >= 2.0 * CLEARANCE);
  let places = best.axis * d;
  return Border(best.axis, max(select(vec4f(border) - places, places - vec4f(border), isFirst) - CLEARANCE, vec4f(0.0)) * SHARE, toward, isFirst);
}

/** 一对接触的两侧沿最近处的连线靠近多少（米）。两侧一起平移不算靠近 */
struct Approach {
  /** 从第二组点指向第一组点 */
  axis: vec3f,
  /** 现在相距多远 */
  gap: f32,
  /** 各点沿 axis 的位移 */
  along: vec4f,
  /** 两侧各自朝对方走了多远，后退为负 */
  first: f32,
  second: f32,
  isFirst: vec4<bool>,
}

fn approachOf(contact: Contact) -> Approach {
  let v = contact.v;
  let p = mat4x4f(x[v.x], x[v.y], x[v.z], x[v.w]);
  let steps = mat4x3f(candidate[v.x].xyz - p[0].xyz, candidate[v.y].xyz - p[1].xyz, candidate[v.z].xyz - p[2].xyz, candidate[v.w].xyz - p[3].xyz);
  let axis = closestAxis(contact, p);
  let gap = length(axis);
  let n = axis / max(gap, 1e-9);
  let along = n * steps;
  let first = max(-along.x, select(-along.x, -along.y, contact.edgeEdge));
  let second = max(select(along.y, along.z, contact.edgeEdge), max(along.z, along.w));
  return Approach(n, gap, along, first, second, vec4<bool>(true, contact.edgeEdge, false, false));
}

// 随固定点平移的布（motion.wgsl 的 ride）不能停下来，它前面的布要让开：靠近得超过间隙时，走得慢的一侧跟着走
@compute @workgroup_size(GROUP_SIZE)
fn makeWay(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) {
    let contact = contactAt(c);
    let a = approachOf(contact);
    let room = max(a.gap - 2.0 * CLEARANCE, 0.0);
    if (a.first + a.second <= room) { continue; }
    let pushFirst = a.second > a.first;
    for (var k = 0u; k < 4u; k++) {
      let v = contact.v[k];
      if (x[v].w == 0.0 || a.isFirst[k] != pushFirst) { continue; }
      let short = select(a.first + a.along[k], a.second - a.along[k], pushFirst) - room;
      if (short > 0.0) { deflect(v, select(-a.axis, a.axis, pushFirst), short); }
    }
  }
}

// 同时被几处推着让路的布，合起来可能撞上另一层。仍会碰到的，朝对方走的点缩短位移
@compute @workgroup_size(GROUP_SIZE)
fn holdBack(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) {
    let contact = contactAt(c);
    let a = approachOf(contact);
    let closing = a.first + a.second;
    if (closing <= a.gap * SHARE) { continue; }
    for (var k = 0u; k < 4u; k++) {
      let toward = select(a.along[k], -a.along[k], a.isFirst[k]);
      if (toward <= 0.0) { continue; }
      // 对方迎面走来时按各自走的比例分间隙，对方退开时可以多走它让出的那些
      let other = select(a.first, a.second, a.isFirst[k]);
      let most = select(a.gap * SHARE - other, a.gap * SHARE * toward / closing, other > 0.0);
      atomicMin(&fraction[contact.v[k]], bitcast<u32>(clamp(most / toward, 0.0, 1.0)));
    }
  }
}

// 越过分界面的位移只去掉垂直于它的部分，布仍能贴着另一层滑动、跟着人台走。一点牵连几个分界面时按越过的多少取平均
@compute @workgroup_size(GROUP_SIZE)
fn slideAlong(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) {
    let contact = contactAt(c);
    let border = borderOf(contact);
    let over = border.toward - border.room;
    for (var k = 0u; k < 4u; k++) {
      if (over[k] > 0.0) { deflect(contact.v[k], border.axis * select(-1.0, 1.0, border.first[k]), over[k]); }
    }
  }
}

// 仍越过某个分界面的，整段位移按比例缩短
@compute @workgroup_size(GROUP_SIZE)
fn truncate(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  for (var c = id.x; c < counts.x; c += groups.x * GROUP_SIZE) {
    let contact = contactAt(c);
    let border = borderOf(contact);
    for (var k = 0u; k < 4u; k++) {
      if (border.toward[k] > border.room[k]) { atomicMin(&fraction[contact.v[k]], bitcast<u32>(border.room[k] / border.toward[k])); }
    }
  }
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
  // 没有别的力时，这么大的力让两处一个子步错开 untangle 远
  let by = g * (params.untangle / (l * total * params.h * params.h));
  pull(e.x, by * (1.0 - hit.s));
  pull(e.y, by * hit.s);
  for (var k = 0u; k < 3u; k++) { pull(f[k], -by * hit.weight[k]); }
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

// 手臂、腿推开布的三角形。人台平时只与布点接触（motion.wgsl）；宽大的袖子被风绷开、裙子被拽着绷在大腿上时，
// 手臂、腿会从几个布点之间钻出去。布点已隔开一个布厚，这里只要求三角形不陷进去
fn pushLimbs(t: u32) {
  let f = faces[t].xyz;
  let p = x[f.x].xyz;
  let q = x[f.y].xyz;
  let r = x[f.z].xyz;
  let size = max(distance(p, q), distance(p, r));
  for (var i = 0u; i < arrayLength(&limbs); i++) {
    let t = f32(substep.x) / params.substeps;
    let a = mix(limbs[i].A, limbs[i].toA, t);
    let b = mix(limbs[i].B, limbs[i].toB, t);
    if (pointSegmentDistance(p, a.xyz, b.xyz) > max(a.w, b.w) + size) { continue; }
    var press = slipOff(a, b, p, q, r);
    if (press.depth == 0.0) { press = sinkIn(a, b, p, q, r); }
    let gap = length(press.away);
    // 压在小腿、脚背下面的布不算陷进去，否则会被推到地面以下
    let height = dot(press.weight, vec3f(p.y, q.y, r.y)) - params.floor;
    if (press.depth <= 0.0 || height < params.underfoot || gap < 1e-9) { continue; }
    for (var k = 0u; k < 3u; k++) { pull(f[k], press.away * (press.weight[k] * params.contact * press.depth / gap)); }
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
      let board = boardSurface(p, top, vec3f(0.0));
      let out = board.normal * max(board.depth, 0.0);
      if (dot(out, out) > dot(away, away)) {
        away = out;
        weight = share;
      }
    }
  }
  for (var k = 0u; k < 3u; k++) { pull(f[k], away * (weight[k] * params.contact)); }
}
