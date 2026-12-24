// 已扣合的纽扣。局部竖槽比布料网格小，按扣眼的实际尺寸解析计算扣脚与孔沿的接触。
struct Closure {
  ends: vec4u,   // 钉扣点、扣眼中心、横向两端
  axis: vec2u,   // 扣眼的下、上邻点
  slot: vec2f,   // 直线段半长、扣脚在圆孔内可移动的半径
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> closures: array<Closure>;

@compute @workgroup_size(64)
fn solveButtons(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&closures)) { return; }
  let f = closures[id.x];
  let button = x[f.ends.x];
  let eye = x[f.ends.y];
  let along = normalize(x[f.axis.y].xyz - x[f.axis.x].xyz);
  let normal = normalize(cross(x[f.ends.w].xyz - x[f.ends.z].xyz, along));
  let delta = button.xyz - eye.xyz;
  let height = dot(delta, normal);
  let onAxis = clamp(dot(delta, along), -f.slot.x, f.slot.x);
  let radial = delta - height * normal - onAxis * along;
  // 扣脚能在竖槽里滑动，抵到边缘才传力。扣面限制分离，靠得过近由布面自碰撞处理。
  let pull = radial * max(0.0, 1.0 - f.slot.y / max(length(radial), 1e-9))
           + normal * min(0.0, height + params.shankLength);
  let correction = pull / (button.w + eye.w + params.tension);
  x[f.ends.x] = vec4f(button.xyz - correction * button.w, button.w);
  x[f.ends.y] = vec4f(eye.xyz + correction * eye.w, eye.w);
}

@group(0) @binding(3) var<storage, read> pulls: array<vec4u>;
@group(0) @binding(4) var<uniform> substep: vec4u;
@group(0) @binding(5) var<storage, read> velocity: array<vec4f>;

// 一次拨开动作，沿两片门襟的局部横向施加一对反向力，积分后仍由布料和碰撞约束限制位移。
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
  x[pair.x] = vec4f(eye.xyz + displacement * eye.w, eye.w);
  x[pair.y] = vec4f(button.xyz - displacement * button.w, button.w);
}
