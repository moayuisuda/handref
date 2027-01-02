// 逐点的步骤。每个子步求隐式积分的极小点：½ m |x − goal|² / h² + 布的弹性、接触的能量，goal 为没有弹力时到达的位置。
// 先走到大致的位置（proposeStart），再由神经优化器（nedo/network.wgsl）反复改进：求梯度，按网络给的位移走，投影到人台、锚点允许的范围，
// 最后截断到布面不会互相穿过为止（contactSolve.wgsl）

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> previous: array<vec4f>;
/** w 为上一子步实际得到了几成的重力和风：悬空下落时为 1，挂住、放稳时为 0 */
@group(0) @binding(3) var<storage, read_write> velocity: array<vec4f>;
@group(0) @binding(4) var<storage, read> tethers: array<Tether>;
@group(0) @binding(5) var<storage, read> bodies: array<Nearby>;
/** 这是第几个子步（从 1 开始） */
@group(0) @binding(9) var<uniform> substep: vec4u;
/** 风的加速度 */
@group(0) @binding(13) var<storage, read> push: array<vec4f>;

/** 没有弹力时各点到子步末的位置 */
@group(0) @binding(10) var<storage, read_write> goal: array<vec4f>;
/** 这次迭代想走到的位置；w 见 RUB */
@group(0) @binding(11) var<storage, read_write> candidate: array<vec4f>;
/** 能量梯度（牛），能动的点 w 为 1 */
@group(0) @binding(14) var<storage, read_write> gradient: array<vec4f>;
@group(0) @binding(16) var<storage, read_write> lastGradient: array<vec4f>;
@group(0) @binding(17) var<storage, read_write> lastMove: array<vec4f>;
@group(0) @binding(18) var<storage, read> direction: array<vec4f>;
@group(0) @binding(19) var<storage, read> pace: vec4f;
/** 各点最多走想走的位移的几成（非负浮点数的位模式） */
@group(0) @binding(21) var<storage, read_write> fraction: array<atomic<u32>>;
/** 上次查找接触时各点的位置、预计的位移 */
@group(0) @binding(22) var<storage, read> searched: array<vec4f>;
@group(0) @binding(23) var<storage, read> moves: array<Move>;

struct Grip {
  goal: vec3f,
  count: f32,
  /** 手在这个子步末的位置 */
  hand: vec3f,
  /** 抓点落后手一米时，布不受阻的话一个子步内移动多远（米） */
  give: f32,
  /** 手的拉力，算成布不受阻时一个子步内移动多远；已经计入 goal */
  pull: vec3f,
  points: array<vec2f>,
}
@group(0) @binding(15) var<storage, read_write> grip: Grip;

/**
 * 手的刚度（牛/米）。手的力气不随面料的轻重变。手每个子步最多领先布 gripTravelLimit，所以拉力也有上限，约三牛。
 * 布绷紧后手跟不过去；再大就会把布扯长、大腿从布里顶出来，再小厚大衣跟不上手
 */
const GRIP_STIFFNESS = 750.0;

// 手指隔着布按在身体上时只能沿着身体拖，去掉朝身体里去的部分。指针划到腿的另一侧时，不去掉就会把布往腿里拽：
// 抓着的几个点各自从腿的两边滑开，布绷在腿的两侧，腿从它们之间露出来，松手后也被摩擦卡住
fn alongBody(offset: vec3f) -> vec3f {
  var out = vec3f(0.0);
  for (var i = 0u; i < u32(grip.count); i++) {
    let v = u32(grip.points[i].x);
    for (var o = v; o < 2u * params.vertexCount; o += params.vertexCount) {
      let gap = dot(bodies[o].plane.xyz, x[v].xyz) + bodies[o].plane.w - params.thickness;
      if (bodies[o].sweep.w > 0.0 && gap < params.gripTravelLimit) { out += bodies[o].plane.xyz * grip.points[i].y; }
    }
  }
  let size = length(out);
  if (size < 1e-6) { return offset; }
  let n = out / size;
  return offset - n * min(0.0, dot(offset, n));
}

fn gripStep(center: vec3f) -> vec3f {
  let offset = alongBody(grip.goal - center) * (1.0 - exp(-100.0 * params.h));
  return offset * min(1.0, params.gripTravelLimit / max(1e-9, length(offset)));
}

/** 抓着的几个点按命中点的权重平均 */
fn gripCenter() -> vec3f {
  var center = vec3f(0.0);
  for (var i = 0u; i < u32(grip.count); i++) { center += x[u32(grip.points[i].x)].xyz * grip.points[i].y; }
  return center;
}

// 手在这个子步末要把布带到哪里
@compute @workgroup_size(1)
fn aimGrip() {
  let center = gripCenter();
  var mass = 0.0;
  for (var i = 0u; i < u32(grip.count); i++) {
    let w = x[u32(grip.points[i].x)].w;
    if (w > 0.0) { mass += 1.0 / w; }
  }
  grip.hand = center + gripStep(center);
  grip.give = GRIP_STIFFNESS * params.h * params.h / max(mass, 1e-9);
  grip.pull = vec3f(0.0);
}

// 手也是能量的一项：连在 hand 上的弹簧，和布的弹力一起求平衡。布绷紧时抓点落在手的后面，手按住不动布就停住；
// 要是差多少就一次次加多少力，布拉不动时每个子步都从零加到上限，抓点会一直抖。
// 抓住的是命中点所在的整小片布，给各点同样的加速度，保留它们之间的相对运动
@compute @workgroup_size(1)
fn holdFabric() {
  let pull = (grip.hand - gripCenter()) * grip.give;
  let change = pull - grip.pull;
  grip.pull = pull;
  for (var i = 0u; i < u32(grip.count); i++) {
    let v = u32(grip.points[i].x);
    if (x[v].w > 0.0) { goal[v] += vec4f(change, 0.0); }
  }
}

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let at = x[i];
  previous[i] = at;
  // 纱线之间的干摩擦：不论快慢都减去同样多，剩下的力小到推不动时布就停住。只有空气阻力的话越慢越没有阻力，会一直漂
  let speed = length(velocity[i].xyz);
  velocity[i] = vec4f(velocity[i].xyz * max(0.0, 1.0 - params.yarnFriction * params.h / max(speed, 1e-9)), velocity[i].w);
  goal[i] = vec4f(at.xyz + velocity[i].xyz * (params.drag * params.h) + fall(i), 0.0);
}

struct Rider {
  pin: u32,
  share: f32,
}
@group(0) @binding(25) var<storage, read> riders: array<Rider>;

/** 固定点这一子步末的位置 */
fn pinned(i: u32) -> vec3f { return tethers[i].anchor.xyz - tethers[i].carried.xyz * (params.substeps - f32(substep.x)); }

// 固定点一步能走过好几个布层间距，而布每次迭代只能走到下一层布跟前，褶裥的腰头会从下面的布里穿过去。
// 所以附近的布先随最近的固定点平移：同一处的几层布走得一样远，不会互相穿过。贴着它们却没有跟着走的布
// （夹在腋下的袖子、垂在腰旁的另一片）由 makeWay 顶开。这只是换个起点，速度仍按 previous 算
@compute @workgroup_size(64)
fn ride(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let pin = riders[i].pin;
  candidate[i] = vec4f(x[i].xyz + (pinned(pin) - previous[pin].xyz) * riders[i].share, 0.0);
}

@compute @workgroup_size(64)
fn giveWay(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < params.vertexCount) { candidate[id.x] += vec4f(takeDetour(id.x), 0.0); }
}

/** 固定点总要跟着锚点 */
@compute @workgroup_size(64)
fn shortenRide(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let share = bitcast<f32>(atomicExchange(&fraction[i], bitcast<u32>(1.0)));
  if (x[i].w > 0.0) { candidate[i] = vec4f(mix(x[i].xyz, candidate[i].xyz, share), 0.0); }
}

@compute @workgroup_size(64)
fn commitRide(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < params.vertexCount) { x[id.x] = vec4f(candidate[id.x].xyz, x[id.x].w); }
}

/** 离表面这么近（米）就算贴着：推出来之后的舍入误差 */
const TOUCH = 2e-6;
/** candidate.w：第一步按陷进去的深度算摩擦；之后记下被静摩擦抓住的点贴着第几个表面（从 1 开始），没有为 0 */
const RUB = -1.0;

/** 重力和风一个子步内带来的位移 */
fn fall(i: u32) -> vec3f { return (params.gravity + push[i].xyz) * (params.drag * params.h * params.h); }

// 重力、风按上一子步实际得到的比例算（NeDO 的 adaptive 起点）：挂稳的布从原处开始找，不必每子步先落下去再拉回来
@compute @workgroup_size(64)
fn proposeStart(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < params.vertexCount) { candidate[i] = vec4f(goal[i].xyz - fall(i) * (1.0 - velocity[i].w), RUB); }
}

fn passed() -> f32 { return f32(substep.x) / params.substeps; }

const SURFACES = SUPPORTS + 2u;
/** 地面、凳子，最后是人台的两侧 */
fn surfaceAt(k: u32, i: u32, p: vec3f) -> Surface {
  if (k < SUPPORTS) { return supportSurface(k, p, passed()); }
  let body = bodies[i + (k - SUPPORTS) * params.vertexCount];
  if (body.sweep.w == 0.0) { return Surface(vec3f(0.0), NOWHERE, vec3f(0.0)); }
  let n = body.plane.xyz;
  return Surface(n, params.thickness - (dot(n, p) + body.plane.w + (1.0 - passed()) * dot(n, body.sweep.xyz)), body.sweep.xyz / params.substeps);
}

// 下装坐下时腰头一帧能移动一整个网格，限位也要与固定点同步推进。
fn anchorNow(i: u32) -> vec3f { return select(tethers[i].anchor.xyz, pinned(i), params.floor == 0.0); }

/** 已到尽头的限制承担朝外的力：outward 为限制不许去的方向，g 里朝那边推的部分去掉 */
fn borne(g: vec3f, outward: vec3f, atLimit: bool) -> vec3f {
  return g - outward * select(0.0, min(0.0, dot(g, outward)), atLimit);
}

// 锚点的限制已经到头时，朝外的力由它承担，布再用力也不会动。不扣掉的话，几个绷死的点会一直占着网络的注意
fn bear(i: u32, p: vec3f, pulled: vec3f) -> vec3f {
  var g = pulled;
  let at = anchorNow(i);
  let away = p - at;
  let far = length(away);
  let leash = tethers[i].normal.w;
  let n = tethers[i].normal.xyz;
  let s = tethers[i].slide.xyz;
  g = borne(g, away / max(far, 1e-9), leash >= 0.0 && far >= leash - TOUCH);
  g = borne(g, -n, dot(away, n) <= TOUCH - tethers[i].anchor.w);
  g = borne(g, -s, any(s != vec3f(0.0)) && dot(away, s) <= TOUCH);
  return g;
}

fn along(v: vec3f, normal: vec3f) -> vec3f { return v - normal * dot(v, normal); }

// 能量梯度。压在表面上的力由表面承担，只剩沿表面的分力；它不足以克服静摩擦时这一点就不动，否则再减去滑动摩擦
@compute @workgroup_size(64)
fn gatherGradient(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let pulled = vec3f(vec3i(atomicExchange(&force[3u * i], 0), atomicExchange(&force[3u * i + 1u], 0), atomicExchange(&force[3u * i + 2u], 0))) / NEWTON;
  candidate[i].w = 0.0;
  if (x[i].w == 0.0) {
    gradient[i] = vec4f(0.0);
    return;
  }
  let p = x[i].xyz;
  let inertia = 1.0 / (x[i].w * params.h * params.h);
  var g = (p - goal[i].xyz) * inertia - pulled;
  for (var k = 0u; k < SURFACES; k++) {
    let surface = surfaceAt(k, i, p);
    let load = dot(g, surface.normal);
    if (surface.depth < -TOUCH || load <= 0.0) { continue; }
    g -= surface.normal * load;
    let slip = along(p - previous[i].xyz - surface.drift, surface.normal);
    let hold = g - inertia * slip;
    let limit = params.friction * load;
    if (length(hold) <= limit) {
      g = vec3f(0.0);
      candidate[i].w = f32(k + 1u);
      continue;
    }
    let distance = length(slip);
    g += select(-hold / length(hold), slip / max(distance, 1e-12), distance > 1e-9) * limit;
  }
  gradient[i] = vec4f(bear(i, p, g), 1.0);
}

/** 推离第 k 个表面并受摩擦；w 为 1 表示碰到了。人台的一侧没碰到时为零，不参与平均 */
fn restOn(k: u32, i: u32, from_: vec3f, held: f32) -> vec4f {
  let surface = surfaceAt(k, i, from_);
  let stuck = held == f32(k + 1u);
  if (surface.depth <= 0.0 && !stuck) { return select(vec4f(0.0), vec4f(from_, 0.0), k < SUPPORTS); }
  let p = from_ + surface.normal * max(surface.depth, 0.0);
  let slip = along(p - previous[i].xyz - surface.drift, surface.normal);
  var rub = 0.0;
  if (stuck) { rub = 1.0; }
  else if (held == RUB) { rub = min(1.0, params.friction * surface.depth / max(length(slip), 1e-12)); }
  return vec4f(p - slip * rub, 1.0);
}

// 长程约束、后挡、袖头的滑动方向，再推离地面、凳子，最后推离人台
fn constrained(i: u32, wanted: vec4f) -> vec4f {
  if (previous[i].w == 0.0) { return vec4f(pinned(i), 0.0); }
  let at = anchorNow(i);
  var p = wanted.xyz;
  let held = wanted.w;
  let away = p - at;
  let far = length(away);
  let leash = tethers[i].normal.w;
  if (leash >= 0.0 && far > leash) { p = at + away * (leash / far); }
  let n = tethers[i].normal.xyz;
  p += n * max(0.0, -tethers[i].anchor.w - dot(p - at, n));
  let s = tethers[i].slide.xyz;
  p += s * max(0.0, -dot(p - at, s));
  for (var k = 0u; k < SUPPORTS; k++) { p = restOn(k, i, p, held).xyz; }
  // 人台两侧都碰到时取平均，布停在正中间
  let sides = restOn(SUPPORTS, i, p, held) + restOn(SUPPORTS + 1u, i, p, held);
  if (sides.w > 0.0) { p = sides.xyz / sides.w; }
  return vec4f(p, held);
}

@compute @workgroup_size(64)
fn constrainStart(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < params.vertexCount) { candidate[id.x] = constrained(id.x, candidate[id.x]); }
}

/** 按网络给的方向、步长走，再投影回限制以内 */
@compute @workgroup_size(64)
fn propose(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < params.vertexCount) { candidate[i] = constrained(i, vec4f(x[i].xyz + exp(pace.xyz) * direction[i].xyz, candidate[i].w)); }
}

/** p 离 center 超过 radius 时拉回到这么远 */
fn within(p: vec3f, center: vec3f, radius: f32) -> vec3f {
  let away = p - center;
  return center + away * min(1.0, radius / max(length(away), 1e-12));
}

// 沿分界面滑动，并且不走出查找接触时预计的范围：余量 slack 由一对接触的两侧各占一半，离预计走过的这一段不超过它，
// 就碰不到没有登记过的布
@compute @workgroup_size(64)
fn applyDetour(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let wanted = candidate[i].xyz + takeDetour(i);
  let time = (f32((substep.x - 1u) % u32(params.searchInterval)) + 1.0) / params.searchInterval;
  let start = searched[i].xyz + moves[i].led * time;
  let own = moves[i].own;
  let gone = clamp(dot(wanted - start, own) / max(dot(own, own), 1e-12), 0.0, time);
  candidate[i] = vec4f(within(wanted, start + own * gone, params.slack / 2.0), candidate[i].w);
}

// 走到 candidate，布面快要相碰的停在半路（contactSolve.wgsl 的 truncate）。固定点总要跟着锚点
fn advance(i: u32) -> vec3f {
  let share = bitcast<f32>(atomicExchange(&fraction[i], bitcast<u32>(1.0)));
  let from_ = x[i];
  let p = select(mix(from_.xyz, candidate[i].xyz, share), candidate[i].xyz, from_.w == 0.0);
  x[i] = vec4f(p, from_.w);
  return p - from_.xyz;
}

@compute @workgroup_size(64)
fn commitStart(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < params.vertexCount) { _ = advance(id.x); }
}

@compute @workgroup_size(64)
fn commit(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  lastMove[i] = vec4f(advance(i), 0.0);
  lastGradient[i] = gradient[i];
}

@compute @workgroup_size(64)
fn updateVelocity(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let v = (x[i].xyz - previous[i].xyz) / params.h;
  let f = fall(i);
  let gained = (v - velocity[i].xyz * params.drag) * params.h;
  velocity[i] = vec4f(v, clamp(dot(gained, f) / max(dot(f, f), 1e-20), 0.0, 1.0));
}
