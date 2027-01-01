// 弯曲：相邻两个三角形的二面角趋向裁片的静止角。一次处理一组互不共用顶点的铰链

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<uniform> ranges: ConstraintBatch;
@group(0) @binding(2) var<storage, read_write> x: array<vec4f>;
/** 公共边的两端、两侧的对角顶点 */
@group(0) @binding(3) var<storage, read> hinges: array<vec4u>;
/** 柔度与抗弯刚度之比，屈服角的倍数（衬了衬布的部位更大），不受力时的角度（展平为 0，向外凸为负） */
@group(0) @binding(4) var<storage, read> hingeWeight: array<vec4f>;

const TAU = 6.283185307179586;

@compute @workgroup_size(BATCH_WIDTH)
fn solveBends(@builtin(global_invocation_id) id: vec3u) {
  solveHinge(id.x, false);
}

@compute @workgroup_size(BATCH_WIDTH)
fn solveElasticBends(@builtin(global_invocation_id) id: vec3u) {
  solveHinge(id.x, true);
}

// 两个入口分别编译，避免回弹模型的三角函数分支影响留痕面料的浮点运算。
fn solveHinge(index: u32, elastic: bool) {
  for (var i = 0u; i < ranges[0].groups; i++) {
    if (i > 0u) { storageBarrier(); }
    let g = ranges[i];
    if (index < g.count) { projectHinge(g.start + index, elastic); }
  }
}

fn projectHinge(c: u32, elastic: bool) {
  let q = hinges[c];
  let a = x[q.x];
  let b = x[q.y];
  let p = x[q.z];
  let r = x[q.w];
  let e = b.xyz - a.xyz;
  let l = length(e);
  let n0 = cross(p.xyz - a.xyz, p.xyz - b.xyz);
  let n1 = cross(r.xyz - b.xyz, r.xyz - a.xyz);
  // 单精度下面积的平方可能接近最小的规格化数：先各自归一化再算
  let l0 = length(n0);
  let l1 = length(n1);
  if (l0 < 1e-12 || l1 < 1e-12 || l < 1e-9) { return; }
  let u0 = n0 / l0;
  let u1 = n1 / l1;
  let axis = e / l;
  let turned = atan2(dot(cross(u1, u0), axis), dot(u0, u1)) - hingeWeight[c].z;
  // 熨到两面相向的褶翻向另一侧时，最短转角会继续把布压穿。先展开再沿原方向折回。
  // 领子按预成型的初始形状比较，仍允许静止角跨过 ±π。
  let closedFold = abs(hingeWeight[c].z) > TAU * 0.25 && all(q < vec4u(params.collarStart));
  let angle = select(turned - TAU * round(turned / TAU), turned, closedFold);
  // 对角顶点沿各自面法线移动改变角度，杠杆为它到公共边的距离；公共边两端按对角顶点的投影位置分担
  let g2 = u0 * (l / l0);
  let g3 = u1 * (l / l1);
  let g0 = u0 * (dot(p.xyz - b.xyz, axis) / l0) + u1 * (dot(r.xyz - b.xyz, axis) / l1);
  let g1 = u0 * (-dot(p.xyz - a.xyz, axis) / l0) + u1 * (-dot(r.xyz - a.xyz, axis) / l1);
  var correction = angle;
  var softness = 1.0;
  if (!elastic) {
    // 留痕面料：弯矩在屈服角处最大，之后与角度成反比。
    let yielded = max(1.0, abs(angle) / (params.crease * hingeWeight[c].y));
    softness = yielded * yielded;
  } else if (params.sharpness < 1.0) {
    // 回弹面料：C = mix(2 tan(θ/2), θ, 锐度)。小弯折时两者一致，急弯时曲率项阻止折角集中到一条边。
    // XPBD 分子、分母同除以 C'²，用 C/C' 与柔度/C'²。先乘 cos²(θ/2)，避免接近对折时计算无穷大的正切。
    let cos2 = 0.5 * (1.0 + cos(angle));
    let slope = mix(1.0, cos2, params.sharpness);
    correction = mix(sin(angle), angle * cos2, params.sharpness) / slope;
    softness = (cos2 / slope) * (cos2 / slope);
  }
  let denominator = a.w * dot(g0, g0) + b.w * dot(g1, g1) + p.w * dot(g2, g2) + r.w * dot(g3, g3) + hingeWeight[c].x * params.bendScale * softness;
  let s = -correction / denominator;
  // 同一颜色的铰链可共享固定点，不能并发写回它们。
  if (a.w > 0.0) { x[q.x] = vec4f(a.xyz + g0 * (a.w * s), a.w); }
  if (b.w > 0.0) { x[q.y] = vec4f(b.xyz + g1 * (b.w * s), b.w); }
  if (p.w > 0.0) { x[q.z] = vec4f(p.xyz + g2 * (p.w * s), p.w); }
  if (r.w > 0.0) { x[q.w] = vec4f(r.xyz + g3 * (r.w * s), r.w); }
}
