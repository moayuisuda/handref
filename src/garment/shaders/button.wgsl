// 已扣合的纽扣。局部竖槽比布料网格小，按扣眼的实际尺寸解析计算扣脚与孔沿的接触。
// 两片门襟在扣点四周各取三行三列布点：行从下到上，列依次为中线、横向两端
struct Closure {
  eye: array<u32, 9>,
  button: array<u32, 9>,
  slot: vec2f, // 直线段半长、扣脚在圆孔内可移动的半径
}
const CENTER = 3u; // 中间一行的中线，即扣眼中心、钉扣点
// 衬布把扣子的横向拉力摊到四周：正中为 1，隔一行或一列减半
const LINING = array<f32, 9>(0.5, 0.25, 0.25, 1.0, 0.5, 0.5, 0.5, 0.25, 0.25);
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> closures: array<Closure>;

@compute @workgroup_size(64)
fn fastenButtons(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&closures)) { return; }
  let f = closures[id.x];
  let along = normalize(x[f.eye[CENTER + 3u]].xyz - x[f.eye[CENTER - 3u]].xyz);
  let normal = normalize(cross(x[f.eye[CENTER + 2u]].xyz - x[f.eye[CENTER + 1u]].xyz, along));
  let delta = x[f.button[CENTER]].xyz - x[f.eye[CENTER]].xyz;
  let height = dot(delta, normal);
  let onAxis = clamp(dot(delta, along), -f.slot.x, f.slot.x);
  let radial = delta - height * normal - onAxis * along;
  // 扣脚能在竖槽里滑动，抵到边缘才传力。整件衣服的横向拉力都经过扣点，只压在一个布点上会把它
  // 从门襟里拽出去，所以由衬布带着四周一起承担。两侧的权重相同，总动量不变。
  let across = radial * max(0.0, 1.0 - f.slot.y / max(length(radial), 1e-9)) * params.button;
  // 扣面限制分离，只在扣点处压紧，留下局部的凹窝。靠得过近由布面自碰撞处理。
  let press = normal * min(0.0, height + params.shankLength) * params.button;
  for (var k = 0u; k < 9u; k++) {
    let share = LINING[k] * across + select(vec3f(0.0), press, k == CENTER);
    pull(f.eye[k], share);
    pull(f.button[k], -share);
  }
}

@group(0) @binding(3) var<storage, read> pulls: array<vec4u>;
@group(0) @binding(4) var<uniform> substep: vec4u;
@group(0) @binding(5) var<storage, read> velocity: array<vec4f>;
/** 没有弹力时各点到子步末的位置，见 motion.wgsl */
@group(0) @binding(6) var<storage, read_write> goal: array<vec4f>;

// 一次拨开动作，沿两片门襟的局部横向施加一对反向力，位移仍由布料的弹力和碰撞决定。
@compute @workgroup_size(64)
fn releaseButtons(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&pulls)) { return; }
  let pair = pulls[id.x];
  let eye = x[pair.x];
  let button = x[pair.y];
  let axis = (eye.xyz - x[pair.z].xyz) - (button.xyz - x[pair.w].xyz);
  let phase = (params.releaseStep + f32(substep.x) - 0.5) / params.releaseSteps;
  // 两片已经随手移动时减小拉力，避免宽松衣身被甩到两侧。
  let direction = axis / max(length(axis), 1e-9);
  let speed = dot(velocity[pair.x].xyz - velocity[pair.y].xyz, direction);
  let force = direction * params.releaseForce * sin(3.14159265 * phase) * clamp(1.0 - speed / 0.65, 0.0, 1.0);
  let displacement = force * params.h * params.h;
  goal[pair.x] += vec4f(displacement * eye.w, 0.0);
  goal[pair.y] -= vec4f(displacement * button.w, 0.0);
}
