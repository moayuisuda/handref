// 人台的距离场，与 torso/bodyShape.ts 的 BodyShape.distance 相同，数据由 BodyField.ts 写入。

struct Primitive {
  /** 圆锥台：两个端点与半径；椭球：中心、三轴半径 */
  a: vec4f,
  b: vec4f,
  /** 平切：法线，w 为平面沿法线的位置 */
  cut: vec4f,
  /** 包围球 */
  ball: vec4f,
  blend: f32,
  joint: u32,
  cone: u32,
  /** 这一帧里它上面的点最多移动多远（米） */
  moved: f32,
}
/** 若干个基本形的集合（torso/partSet.ts），每个占一位：x 为前 32 个，y 为其余的 */
alias PartSet = vec2u;
struct Press { one: PartSet, other: PartSet, joined: PartSet }
struct Fold { proximal: PartSet, distal: PartSet }
/** 弯起的关节在某一姿态下：w 为 1 时两段相对；into 为两段夹角的平分方向 */
struct Hinge { at: vec4f, into: vec4f }
struct Pose {
  /** 当前姿态到静止姿态的刚体变换，每个关节三行 */
  joints: array<array<vec4f, 3>, JOINTS>,
  hinges: array<Hinge, 4>,
}
struct Body {
  count: u32,
  crevice: f32,
  /** 抓取时为手的动作预留的行程（米） */
  grip: f32,
  /** 贴地时离地留出的高度（米） */
  underfoot: f32,
  /** 全身人台最多：两条前臂、两腿之间；两侧的手肘、膝盖。用不到的为空集 */
  presses: array<Press, 3>,
  folds: array<Fold, 4>,
  wrapped: PartSet,
  primitives: array<Primitive, MAX_PARTS>,
  /** 帧初、帧末的姿态 */
  poses: array<Pose, 2>,
}
@group(0) @binding(7) var<storage, read> body: Body;

/** 筛选附近基本形的范围（米）：两侧的面相距这么远时，另一侧不影响离得近的一侧 */
const REACH = 0.04;

const NO_FOLD = 0xffffffffu;

/** 各基本形到当前点的距离，combine 从这里取 */
var<private> parts: array<f32, MAX_PARTS>;
/** 只量一侧时，另一侧的各基本形（BodyShape.surface）；空集表示量整个人台 */
var<private> opposite: PartSet;

fn isEmpty(some: PartSet) -> bool { return (some.x | some.y) == 0u; }
fn meets(a: PartSet, b: PartSet) -> bool { return !isEmpty(a & b); }
/** 集合中编号最小的一个。逐个取出：for (var left = some; !isEmpty(left); left = dropFirst(left)) { let k = firstPart(left); … } */
fn firstPart(some: PartSet) -> u32 { return select(32u + firstTrailingBit(some.y), firstTrailingBit(some.x), some.x != 0u); }
fn dropFirst(some: PartSet) -> PartSet {
  if (some.x != 0u) { return PartSet(some.x & (some.x - 1u), some.y); }
  return PartSet(0u, some.y & (some.y - 1u));
}

fn shapeDistance(k: u32, p: vec3f) -> f32 {
  let a = body.primitives[k].a;
  let b = body.primitives[k].b;
  if (body.primitives[k].cone == 1u) { return roundCone(p, a.xyz, b.xyz, a.w, b.w); }
  let q = (p - a.xyz) / b.xyz;
  let k0 = length(q);
  let k1 = length(q / b.xyz);
  if (k1 == 0.0) { return -min(b.x, min(b.y, b.z)); }
  let d = k0 * (k0 - 1.0) / k1;
  if (d <= 0.0) { return d; }
  return max(d, length(max(abs(p - a.xyz) - b.xyz, vec3f(0.0))));
}

fn roundCone(p: vec3f, a: vec3f, b: vec3f, r1: f32, r2: f32) -> f32 {
  let ba = b - a;
  let l2 = dot(ba, ba);
  let rr = r1 - r2;
  let a2 = l2 - rr * rr;
  let pa = p - a;
  let y = dot(pa, ba);
  let z = y - l2;
  let q = pa * l2 - ba * y;
  let x2 = dot(q, q);
  let y2 = y * y * l2;
  let z2 = z * z * l2;
  let k = sign(rr) * rr * rr * x2;
  if (sign(z) * a2 * z2 > k) { return sqrt(x2 + z2) / l2 - r2; }
  if (sign(y) * a2 * y2 < k) { return sqrt(x2 + y2) / l2 - r1; }
  return (sqrt(x2 * a2 / l2) + y * rr) / l2 - r1;
}

fn toRest(pose: u32, joint: u32, p: vec3f) -> vec3f {
  let at = vec4f(p, 1.0);
  return vec3f(dot(body.poses[pose].joints[joint][0], at), dot(body.poses[pose].joints[joint][1], at), dot(body.poses[pose].joints[joint][2], at));
}

/** 固定在骨骼上的点从姿态 before 带到姿态 after */
fn carry(p: vec3f, joint: u32, before: u32, after: u32) -> vec3f {
  let rest = toRest(before, joint, p);
  let x = body.poses[after].joints[joint][0];
  let y = body.poses[after].joints[joint][1];
  let z = body.poses[after].joints[joint][2];
  return x.xyz * (rest.x - x.w) + y.xyz * (rest.y - y.w) + z.xyz * (rest.z - z.w);
}

fn primitiveDistance(pose: u32, k: u32, p: vec3f) -> f32 {
  let rest = toRest(pose, body.primitives[k].joint, p);
  let cut = body.primitives[k].cut;
  return max(shapeDistance(k, rest), dot(rest, cut.xyz) - cut.w);
}

/** 离 p 不超过 reach 的基本形，距离记在 parts 里 */
fn nearby(pose: u32, p: vec3f, reach: f32) -> PartSet {
  var mask = PartSet();
  for (var k = 0u; k < body.count; k++) {
    let ball = body.primitives[k].ball;
    let far = reach + body.primitives[k].blend;
    if (distance(toRest(pose, body.primitives[k].joint, p), ball.xyz) > ball.w + far) { continue; }
    parts[k] = primitiveDistance(pose, k, p);
    if (parts[k] <= far) { mask[k / 32u] |= 1u << (k % 32u); }
  }
  return mask;
}

/** 集合中最近的基本形 */
fn closestPart(mask: PartSet) -> u32 {
  var best = firstPart(mask);
  for (var left = mask; !isEmpty(left); left = dropFirst(left)) {
    let k = firstPart(left);
    if (parts[k] < parts[best]) { best = k; }
  }
  return best;
}

fn nearest(mask: PartSet) -> f32 {
  var d = 1e9;
  for (var left = mask; !isEmpty(left); left = dropFirst(left)) { d = min(d, parts[firstPart(left)]); }
  return d;
}

fn unionOf(mask: PartSet) -> f32 {
  if (isEmpty(mask)) { return 1e9; }
  var d = parts[firstPart(mask)];
  for (var left = dropFirst(mask); !isEmpty(left); left = dropFirst(left)) {
    let k = firstPart(left);
    let blend = body.primitives[k].blend;
    let h = max(blend - abs(d - parts[k]), 0.0) / blend;
    d = min(d, parts[k]) - h * h * blend * 0.25;
  }
  return d;
}

fn combine(pose: u32, p: vec3f, mask: PartSet) -> f32 {
  var d = unionOf(mask);
  if (meets(mask, opposite)) {
    // 与 bodyShape.ts 的 sides、pressedDistance 相同
    let own = unionOf(mask & ~opposite);
    let other = unionOf(mask & opposite);
    let fillet = d - min(own, other);
    d = max(own + fillet, min(-other - fillet, (own - other) / 2.0 + body.crevice));
  }
  if (params.floor == 0.0) { d = max(d, body.underfoot - p.y); }
  for (var i = 0u; i < 3u; i++) {
    let press = body.presses[i];
    if (!meets(mask, press.one) || !meets(mask, press.other)) { continue; }
    let apart = abs(nearest(mask & press.one) - nearest(mask & press.other)) / 2.0;
    let root = mask & press.joined;
    var stop = nearest(root);
    if (meets(press.one, body.wrapped)) { stop = unionOf(root); }
    d = max(d, min(body.crevice - apart, stop));
  }
  return d;
}

/** 点在哪个弯起的关节的两段之间，都不在时为 NO_FOLD。同时在两条腿附近时取近的一处 */
fn foldAt(pose: u32, p: vec3f, mask: PartSet) -> u32 {
  var best = NO_FOLD;
  var least = 1e9;
  for (var k = 0u; k < 4u; k++) {
    let fold = body.folds[k];
    let hinge = body.poses[pose].hinges[k];
    if (hinge.at.w == 0.0 || !meets(mask, fold.proximal) || !meets(mask, fold.distal) || dot(p - hinge.at.xyz, hinge.into.xyz) <= 0.0) { continue; }
    let reach = max(nearest(mask & fold.proximal), nearest(mask & fold.distal));
    if (reach < least) { best = k; least = reach; }
  }
  return best;
}

fn measure(pose: u32, p: vec3f, mask: PartSet) {
  for (var left = mask; !isEmpty(left); left = dropFirst(left)) {
    let k = firstPart(left);
    parts[k] = primitiveDistance(pose, k, p);
  }
}

fn bodyDistance(pose: u32, p: vec3f, mask: PartSet) -> f32 {
  measure(pose, p, mask);
  return combine(pose, p, mask);
}

/** 四面体差分求外法线。步长取单精度下舍入误差与曲率误差都小的 1 毫米 */
fn bodyNormal(pose: u32, p: vec3f, mask: PartSet) -> vec3f {
  let e = vec2f(1.0, -1.0) * 1e-3;
  return normalize(e.xyy * bodyDistance(pose, p + e.xyy, mask) + e.yyx * bodyDistance(pose, p + e.yyx, mask)
    + e.yxy * bodyDistance(pose, p + e.yxy, mask) + e.xxx * bodyDistance(pose, p + e.xxx, mask));
}
