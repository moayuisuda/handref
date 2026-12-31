// 逐点的步骤：积分，离人台、锚点的约束，由位移求速度

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> previous: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> velocity: array<vec4f>;
/** 锚点这一帧末的位置；w 为各点沿锚点法线向内最多移动的距离 */
@group(0) @binding(4) var<storage, read> anchor: array<vec4f>;
/** 人台每子步带着各点走的位移（一帧内匀速） */
@group(0) @binding(5) var<storage, read> carried: array<vec4f>;
/** 锚点处衣服的外法线：后挡的方向；w 为离锚点的最大距离 */
@group(0) @binding(6) var<storage, read> anchorNormal: array<vec4f>;
/** 人台在各点附近的切平面：法线，w 为偏移；第二个数组为那里的人台表面一帧内的位移，w 为会不会碰到 */
@group(0) @binding(7) var<storage, read> plane: array<vec4f>;
@group(0) @binding(8) var<storage, read> sweep: array<vec4f>;
/** 这是第几个子步（从 1 开始） */
@group(0) @binding(9) var<uniform> substep: vec4u;
/** 袖头滑动的方向，只能从锚点往这个方向去；其余各点为 0 */
@group(0) @binding(12) var<storage, read> slide: array<vec4f>;
/** 风的加速度 */
@group(0) @binding(13) var<storage, read> push: array<vec4f>;

struct Grip {
  goal: vec3f,
  count: f32,
  applied: vec4f, // xyz 为本子步已施加的单位质量冲量，w 为其上限
  points: array<vec2f>,
}
@group(0) @binding(15) var<storage, read_write> grip: Grip;

// 手最多给布多大的加速度（米/秒²），各种面料一样。布绷紧后手跟不过去；再大就会把布扯长、大腿从布里顶出来，再小厚大衣跟不上手
const GRIP_ACCELERATION = 3500.0;

fn limited(dv: vec3f, limit: f32) -> vec3f {
  return dv * min(1.0, limit / max(1e-9, length(dv)));
}

// 手指隔着布按在身体上时只能沿着身体拖，去掉朝身体里去的部分。指针划到腿的另一侧时，不去掉就会把布往腿里拽：
// 抓着的几个点各自从腿的两边滑开，布绷在腿的两侧，腿从它们之间露出来，松手后也被摩擦卡住
fn alongBody(offset: vec3f) -> vec3f {
  var out = vec3f(0.0);
  for (var i = 0u; i < u32(grip.count); i++) {
    let v = u32(grip.points[i].x);
    for (var o = v; o < 2u * params.vertexCount; o += params.vertexCount) {
      let gap = dot(plane[o].xyz, x[v].xyz) + plane[o].w - params.thickness;
      if (sweep[o].w > 0.0 && gap < gripTravel(params)) { out += plane[o].xyz * grip.points[i].y; }
    }
  }
  let size = length(out);
  if (size < 1e-6) { return offset; }
  let n = out / size;
  return offset - n * min(0.0, dot(offset, n));
}

fn gripStep(center: vec3f) -> vec3f {
  let offset = alongBody(grip.goal - center) * (1.0 - exp(-100.0 * params.h));
  let limit = min(gripTravel(params), params.gripTravelLimit);
  return limited(offset, limit);
}

// 所有迭代共享一次摩擦冲量上限。布绷紧时只施加剩余冲量，允许抓点落后于指针。
@compute @workgroup_size(1)
fn holdFabric() {
  var start = vec3f(0.0);
  var now = vec3f(0.0);
  for (var i = 0u; i < u32(grip.count); i++) {
    let v = u32(grip.points[i].x);
    let w = grip.points[i].y;
    start += previous[v].xyz * w;
    now += x[v].xyz * w;
  }
  let dv = (start + gripStep(start) - now) / params.h;
  let total = limited(grip.applied.xyz + dv, grip.applied.w);
  let correction = (total - grip.applied.xyz) * params.h;
  grip.applied = vec4f(total, grip.applied.w);
  for (var i = 0u; i < u32(grip.count); i++) {
    let v = u32(grip.points[i].x);
    if (x[v].w > 0.0 && grip.points[i].y > 0.0) { x[v] += vec4f(correction, 0.0); }
  }
}

// 抓点的速度在预测碰撞之前生效，静止的布也能在第一帧沿抓取方向移动。
@compute @workgroup_size(1)
fn pullFabric() {
  var center = vec3f(0.0);
  var motion = vec3f(0.0);
  for (var i = 0u; i < u32(grip.count); i++) {
    let v = u32(grip.points[i].x);
    let w = grip.points[i].y;
    center += x[v].xyz * w;
    motion += velocity[v].xyz * w;
  }
  // 抓住命中点所在的整小片布，给它共同的速度增量，保留各点之间的相对运动。
  // 每步不越过半个层间距，也不超出碰撞预测范围。靠近固定缝线时只带动自由点。
  let delta = gripStep(center);
  let limit = GRIP_ACCELERATION * params.h;
  let dv = limited(delta / params.h - motion, limit);
  grip.applied = vec4f(dv, limit);
  for (var i = 0u; i < u32(grip.count); i++) {
    let v = u32(grip.points[i].x);
    if (x[v].w > 0.0 && grip.points[i].y > 0.0) { velocity[v] += vec4f(dv, 0.0); }
  }
}

@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let at = x[i];
  previous[i] = at;
  if (at.w == 0.0) {
    let left = params.substeps - f32(substep.x);
    x[i] = vec4f(anchor[i].xyz - carried[i].xyz * left, 0.0);
    return;
  }
  let v = (velocity[i].xyz + (params.gravity + push[i].xyz) * params.h) * params.drag;
  velocity[i] = vec4f(v, 0.0);
  x[i] = vec4f(at.xyz + v * params.h, at.w);
}

/** 地面与圆凳（竖直的圆柱，上沿倒圆角）：离它们不到布的厚度的推出来 */
fn supported(at: vec3f, from_: vec3f, t: f32) -> vec3f {
  var p = at;
  let top = mix(params.stoolFrom, params.stoolTo, t);
  if (top > params.floor) {
    let drift = vec3f(0.0, (params.stoolTo - params.stoolFrom) / params.substeps, 0.0);
    let board = params.boardRound > 0.0;
    if (board) { p = onBoard(p, from_, top, drift); }
    let columnTop = select(top, top - 2.0 * params.boardY, board);
    let r = select(params.stoolRound, 0.0, board);
    let axis = vec2f(p.x, p.z - params.stoolZ);
    let d = length(axis);
    let outward = axis / max(d, 1e-9);
    let q = vec2f(d - params.stoolRadius + r, p.y - columnTop + r);
    let corner = length(max(q, vec2f(0.0)));
    let depth = params.thickness - (corner + min(max(q.x, q.y), 0.0) - r);
    if (depth > 0.0) {
      var n = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), q.x > q.y);
      if (corner > 0.0) { n = max(q, vec2f(0.0)) / corner; }
      p = rest(p, from_, vec3f(outward.x * n.x, n.y, outward.y * n.x), depth, drift);
    }
  }
  let sunk = params.floor + params.thickness - p.y;
  if (sunk > 0.0) { p = rest(p, from_, vec3f(0.0, 1.0, 0.0), sunk, vec3f(0.0)); }
  return p;
}

// 长程约束、后挡、袖头的滑动方向，再推离地面、凳子，最后推离人台：接触处相对人台表面的切向滑动按库仑摩擦抵消
@compute @workgroup_size(64)
fn constrain(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount || x[i].w == 0.0) { return; }
  let left = params.substeps - f32(substep.x);
  // 下装坐下时腰头一帧能移动一整个网格，限位也要与固定点同步推进。
  let a = anchor[i] - select(vec4f(0), carried[i] * left, params.floor == 0.0);
  var p = x[i].xyz;
  let away = p - a.xyz;
  let far = length(away);
  let leash = anchorNormal[i].w;
  if (leash >= 0.0 && far > leash) { p = a.xyz + away * (leash / far); }
  let n = anchorNormal[i].xyz;
  let along = dot(p - a.xyz, n);
  if (along < -a.w) { p += n * (-a.w - along); }
  let s = slide[i].xyz;
  p += s * max(0.0, -dot(p - a.xyz, s));
  let t = f32(substep.x) / params.substeps;
  p = supported(p, previous[i].xyz, t);
  // 两侧都碰到时取平均，布停在正中间
  var pushed = vec3f(0.0);
  var sides = 0.0;
  for (var o = i; o < 2u * params.vertexCount; o += params.vertexCount) {
    if (sweep[o].w == 0.0) { continue; }
    let m = plane[o].xyz;
    let depth = params.thickness - (dot(m, p) + plane[o].w + (1.0 - t) * dot(m, sweep[o].xyz));
    if (depth > 0.0) {
      pushed += rest(p, previous[i].xyz, m, depth, sweep[o].xyz / params.substeps);
      sides += 1.0;
    }
  }
  if (sides > 0.0) { p = pushed / sides; }
  x[i] = vec4f(p, x[i].w);
}

@compute @workgroup_size(64)
fn updateVelocity(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  velocity[i] = vec4f((x[i].xyz - previous[i].xyz) / params.h, 0.0);
}
