// 沿边的约束：拉伸与内阻尼。一次处理一组互不共用顶点的边

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> range: Range;
/** solveStretch 处理位置，dampInternal 处理速度，transport 处理预测位移 */
@group(0) @binding(2) var<storage, read_write> value: array<vec4f>;
/** 两端的顶点 */
@group(0) @binding(3) var<storage, read> edges: array<vec2u>;
/** 静止长度、两端的质量倒数、抗压的倍数（衬布撑着，不会一压就塌） */
@group(0) @binding(4) var<storage, read> edgeRest: array<vec4f>;

// XPBD，拉格朗日乘子每次从 0 开始
@compute @workgroup_size(64)
fn solveStretch(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= range.count) { return; }
  projectEdge(range.start + id.x, false);
}

// 对近似不可伸长的面料，额外消除集中外力造成的过伸。单边约束不抵消起褶的压缩。
@compute @workgroup_size(64)
fn limitStretch(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= range.count) { return; }
  projectEdge(range.start + id.x, true);
}

fn projectEdge(c: u32, limitOnly: bool) {
  let e = edges[c];
  let r = edgeRest[c];
  let d = value[e.x].xyz - value[e.y].xyz;
  let l = length(d);
  // 最后一轮仅消除超过两个端点单步相对行程的残差。普通抗拉仍用纸样原长。
  let rest = select(r.x, r.x + 2.0 * params.gripTravelLimit, limitOnly);
  if (l < 1e-9 || (limitOnly && l <= rest)) { return; }
  let s = d * ((rest - l) / (l * (r.y + r.z + select(max(params.compression / r.w, params.tension), params.tension, l > r.x))));
  if (r.y > 0.0) { value[e.x] += vec4f(s * r.y, 0.0); }
  if (r.z > 0.0) { value[e.y] -= vec4f(s * r.z, 0.0); }
}

@group(0) @binding(7) var<uniform> ranges: ConstraintBatch;

// 消去两端相对速度的一部分，按质量分摊
@compute @workgroup_size(BATCH_WIDTH)
fn dampInternal(@builtin(global_invocation_id) id: vec3u) {
  for (var i = 0u; i < ranges[0].groups; i++) {
    if (i > 0u) { storageBarrier(); }
    let g = ranges[i];
    if (id.x < g.count) { dampEdge(g.start + id.x); }
  }
}

fn dampEdge(c: u32) {
  let e = edges[c];
  let r = edgeRest[c];
  let s = (value[e.x].xyz - value[e.y].xyz) * (params.internalDamping / (r.y + r.z));
  if (r.y > 0.0) { value[e.x] -= vec4f(s * r.y, 0.0); }
  if (r.z > 0.0) { value[e.y] += vec4f(s * r.z, 0.0); }
}

/** 按相反的分组顺序另解一份的位置 */
@group(0) @binding(6) var<storage, read_write> mirrored: array<vec4f>;

@compute @workgroup_size(64)
fn forkStretch(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < params.vertexCount) { mirrored[id.x] = value[id.x]; }
}

// 后解的一组总是更接近原长。正反两种顺序各解一份再平均，抵消这个偏差；
// 逐子步交替顺序也能抵消，但布会在两个解之间来回跳，速度降不下来
@compute @workgroup_size(64)
fn mergeStretch(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < params.vertexCount) { value[id.x] = (value[id.x] + mirrored[id.x]) / 2.0; }
}

@group(0) @binding(5) var<storage, read> x: array<vec4f>;

// 抓点带着相邻的布走。预测时允许松弛的边拉直，拉紧后把沿边的相对位移按质量分给两端。
// 只改接触预测，不给真实位置或速度额外施力。实际伸长仍由面料约束求解。
@compute @workgroup_size(64)
fn transport(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= range.count) { return; }
  let c = range.start + id.x;
  let e = edges[c];
  let r = edgeRest[c];
  let edge = x[e.x].xyz - x[e.y].xyz;
  let next = edge + value[e.x].xyz - value[e.y].xyz;
  let l = length(next);
  let extra = l - max(length(edge), r.x);
  if (extra <= 0.0) { return; }
  let correction = next * (extra / (l * (r.y + r.z)));
  // 同一组边可以共用固定点，固定点只能读，避免多条边并发写同一地址。
  if (r.y > 0.0) { value[e.x] -= vec4f(correction * r.y, 0.0); }
  if (r.z > 0.0) { value[e.y] += vec4f(correction * r.z, 0.0); }
}
