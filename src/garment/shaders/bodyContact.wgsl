// 每帧开始时求一次：各点会不会碰到人台、人台在它附近的切平面，以及人台顶着布走多远。
// 子步中按切平面线性近似（motion.wgsl 的 constrain）：一帧内的移动只有几毫米，远小于人台的曲率半径

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> velocity: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> carried: array<vec4f>;
/** 各点本帧接触的人台部位，空集表示没有接触：细分布面时沿用同一组部位 */
@group(0) @binding(4) var<storage, read_write> touched: array<PartSet>;
/** 切平面，每点两份（后一份从 vertexCount 起）：夹在大腿和小腿、上臂和前臂之间的布两侧各有一个接触，别处只用第一份。
 *  外法线与偏移，离人台的距离 = normal·x + w + (1 − t)·normal·sweep，t 为子步在一帧中的位置 */
@group(0) @binding(5) var<storage, read_write> plane: array<vec4f>;
/** 那里的人台表面在一帧内的位移，w 为会不会碰到 */
@group(0) @binding(6) var<storage, read_write> sweep: array<vec4f>;

const START = 0u;
const END = 1u;
/** 地面、凳面附近的预测位移过渡区（米），覆盖几层堆在一起的布褶 */
const SUPPORT_RANGE = 0.09;

// 离人台的间隙大于附近人台的移动量、这一点自身的移动量与自碰撞的推开量之和的点，这一帧内碰不到，跳过。
//
// 切平面取在这一帧开始时布料相对人台的位置（点随最近的骨骼带到帧末姿态），子步中随人台的移动扫过去，即连续碰撞：
// 帧率低、动作快时前臂一帧移动好几厘米，只按帧末姿态求，一帧前在手臂外侧的布已在手臂里面过半，
// 会从另一侧被推出去，袖子从此挂在手臂后面
@compute @workgroup_size(64)
fn findBody(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= params.vertexCount) { return; }
  let p = x[i].xyz;
  touched[i] = PartSet();
  sweep[i] = vec4f(0.0);
  sweep[i + params.vertexCount] = vec4f(0.0);
  if (x[i].w > 0.0) { touchBody(i, p); }
  if (params.floor == 0.0) { lead(i, p); }
}

fn touchBody(i: u32, p: vec3f) {
  let around = nearby(END, p, params.thickness + REACH);
  if (isEmpty(around)) { return; }
  let k = foldAt(END, p, around);
  if (k == NO_FOLD) { touchSide(i, 0u, p, around, PartSet()); return; }
  let distal = body.folds[k].distal;
  touchSide(i, 0u, p, around & ~distal, distal);
  touchSide(i, 1u, p, around & distal, ~distal);
}

/** 布点与一侧形体（own）的接触，每侧各随自己的骨骼移动。other：相对的另一侧，整个人台一起算时为空集 */
fn touchSide(i: u32, side: u32, p: vec3f, own: PartSet, other: PartSet) {
  measure(END, p, own);
  let part = closestPart(own);
  // 没有动的部位不经过坐标变换，免得舍入误差当成移动
  var start = p;
  if (body.primitives[part].moved > 0.0) { start = carry(p, body.primitives[part].joint, START, END); }
  opposite = PartSet();
  let mask = nearby(END, start, params.thickness + REACH);
  if (!meets(mask, own)) { return; }
  opposite = other;
  let d = bodyDistance(END, start, mask);
  let travel = max(length(velocity[i].xyz) * params.h * params.substeps, body.grip);
  if (d - params.thickness > moved(mask) + travel + params.distance + params.slack) { return; }
  let n = bodyNormal(END, start, mask);
  let o = i + side * params.vertexCount;
  touched[i] |= mask;
  plane[o] = vec4f(n, d - dot(n, start));
  sweep[o] = vec4f(start - p, 1.0);
}

fn moved(mask: PartSet) -> f32 {
  var most = 0.0;
  for (var left = mask; !isEmpty(left); left = dropFirst(left)) { most = max(most, body.primitives[firstPart(left)].moved); }
  return most;
}

// 人台顶着布走的部分补进 carried：锚点带着走得不够的，沿外法线补足。自碰撞按预计的位移找接触、限制每步能走多远
// （contactSolve.wgsl）。裙子的锚点在腰上，抬腿时不随腿动，不补的话膝盖推过来时布被限在原地，腿从布里穿过去
fn lead(i: u32, p: vec3f) {
  var led = carried[i].xyz * params.substeps;
  for (var o = i; o < 2u * params.vertexCount; o += params.vertexCount) {
    if (sweep[o].w > 0.0) { led += plane[o].xyz * max(0.0, dot(sweep[o].xyz - led, plane[o].xyz)); }
  }
  carried[i] = vec4f(supportLead(p, led) / params.substeps, 0.0);
}

// 地面、凳面会挡住向下运动的布。给附近的布层连续分配预计位移，避免只有贴到凳面的那一层突然上行、其余层仍随骨盆下落
fn supportLead(p: vec3f, led: vec3f) -> vec3f {
  let y = p.y - params.thickness;
  let rise = params.stoolTo - params.stoolFrom;
  if (y > params.stoolFrom + SUPPORT_RANGE || led.y >= max(0.0, rise)) { return led; }
  let gap = max(abs(y - params.stoolFrom), outsideSeat(p.xz));
  let ground = max(0.0, -led.y) * max(0.0, 1.0 - max(y, 0.0) / SUPPORT_RANGE);
  let seat = max(0.0, rise - led.y) * max(0.0, 1.0 - gap / SUPPORT_RANGE);
  return led + vec3f(0.0, max(ground, seat), 0.0);
}

fn outsideSeat(at: vec2f) -> f32 {
  let offset = at - vec2f(0.0, params.stoolZ);
  if (params.boardRound > 0.0) { return length(max(abs(offset) - vec2f(params.boardX, params.boardZ), vec2f(0.0))); }
  return max(length(offset) - params.stoolRadius, 0.0);
}
