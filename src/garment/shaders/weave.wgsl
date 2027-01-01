// 纸样上的单位横纹、直纹被映射为三维向量 u、v。约束它们的长度及内积，
// 允许纱线之间剪切，不让三角网格的斜边代替第三组纱线。
struct Element {
  // 三个 vec3 的对齐空位存当前子步的累计乘子，不增加单元步幅。
  ids: vec3u, lambdaU: f32,
  du: vec3f, lambdaV: f32,
  dv: vec3f, lambdaS: f32,
  alpha: vec4f, // 柔度 / (纸样面积 × 子步长²)，依次为纬、经、剪切、受压
}
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(0) var<uniform> ranges: ConstraintBatch;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> elements: array<Element>;

@compute @workgroup_size(BATCH_WIDTH)
fn solveWeave(@builtin(global_invocation_id) id: vec3u) {
  for (var i = 0u; i < ranges[0].groups; i++) {
    if (i > 0u) { storageBarrier(); }
    let g = ranges[i];
    if (id.x < g.count) { projectWeave(g.start + id.x, g.first); }
  }
}

fn projectWeave(k: u32, first: u32) {
  let e = elements[k];
  let prev = select(vec3f(e.lambdaU, e.lambdaV, e.lambdaS), vec3f(0.0), first != 0u);
  let a = x[e.ids.x];
  let b = x[e.ids.y];
  let c = x[e.ids.z];
  let w = vec3f(a.w, b.w, c.w);
  let u = (b.xyz - a.xyz) * e.du.y + (c.xyz - a.xyz) * e.du.z;
  let v = (b.xyz - a.xyz) * e.dv.y + (c.xyz - a.xyz) * e.dv.z;
  let l = max(vec2f(length(u), length(v)), vec2f(1e-7));
  let s = dot(u, v);

  // 小步 XPBD 同时解三个约束。J M⁻¹ Jᵀ 的各项只需三个质量加权的梯度内积。
  let uu = dot(e.du * w, e.du);
  let vv = dot(e.dv * w, e.dv);
  let uv = dot(e.du * w, e.dv);
  let uvEntry = uv * s / (l.x * l.y);
  let us = uu * s / l.x + uv * l.x;
  let vs = vv * s / l.y + uv * l.y;
  let ss = uu * l.y * l.y + vv * l.x * l.x + 2.0 * uv * s;
  // (J M⁻¹ Jᵀ + α) λ新 = −C + J M⁻¹ Jᵀ λ旧。消去剪切后按张力方向选拉伸或压缩柔度。
  let g = mat3x3f(vec3f(uu, uvEntry, us), vec3f(uvEntry, vv, vs), vec3f(us, vs, ss));
  let rhs = vec3f(vec2f(1.0) - l, -s) + g * prev;
  let coupling = vec2f(us, vs);
  let z = ss + e.alpha.z;
  let diag = vec2f(uu, vv) - coupling * coupling / z;
  let off = uvEntry - us * vs / z;
  let f = rhs.xy - coupling * (rhs.z / z);
  // 令某一方向的乘子为零，解另一方向。剩余力的符号决定前者受拉还是受压。
  let compression = vec2f(e.alpha.w, e.alpha.w * params.warpCompression);
  let trial = f / (diag + select(compression, e.alpha.xy, f < vec2f(0.0)));
  let tension = f - off * trial.yx < vec2f(0.0);
  let d = diag + select(compression, e.alpha.xy, tension);
  let yarn = (f * d.yx - off * f.yx) / (d.x * d.y - off * off);
  let total = vec3f(yarn, (rhs.z - dot(coupling, yarn)) / z);
  elements[k].lambdaU = total.x;
  elements[k].lambdaV = total.y;
  elements[k].lambdaS = total.z;
  let lambda = total - prev;
  let du = u * (lambda.x / l.x) + v * lambda.z;
  let dv = v * (lambda.y / l.y) + u * lambda.z;
  // 同组可共享固定点，禁止写回这些点。
  if (a.w > 0.0) { x[e.ids.x] += vec4f((du * e.du.x + dv * e.dv.x) * a.w, 0.0); }
  if (b.w > 0.0) { x[e.ids.y] += vec4f((du * e.du.y + dv * e.dv.y) * b.w, 0.0); }
  if (c.w > 0.0) { x[e.ids.z] += vec4f((du * e.du.z + dv * e.dv.z) * c.w, 0.0); }
}
