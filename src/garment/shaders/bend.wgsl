// 弯曲：相邻两个三角形的二面角趋向裁片的静止角

/** 公共边的两端、两侧的对角顶点 */
@group(0) @binding(4) var<storage, read> hinges: array<vec4u>;
/** 与面料抗弯刚度的比值，屈服角的倍数（衬了衬布的部位更大），不受力时的角度（展平为 0，向外凸为负） */
@group(0) @binding(5) var<storage, read> hingeWeight: array<vec4f>;

const TAU = 6.283185307179586;

/** 对折到这么紧（半角余弦的平方）之后弯矩不再增大，免得接近对折时趋于无穷 */
const TIGHTEST = 0.1;

/** 弯矩与抗弯刚度之比 */
fn bendingMoment(angle: f32, lining: f32) -> f32 {
  if (params.elastic > 0.0) {
    // 能量 ½C²，C = mix(2 tan(θ/2), θ, 锐度)。小弯折时两者一致，急弯时曲率项阻止折角集中到一条边
    let cos2 = max(0.5 * (1.0 + cos(angle)), TIGHTEST);
    let bow = mix(2.0 * sign(angle) * sqrt((1.0 - cos2) / cos2), angle, params.sharpness);
    return bow * mix(1.0 / cos2, 1.0, params.sharpness);
  }
  // 留折痕的面料刚度随角度的平方变小：弯矩在屈服角处最大，之后与角度成反比
  let yielded = max(1.0, abs(angle) / (params.crease * lining));
  return angle / (yielded * yielded);
}

fn bend(h: u32) {
  let q = hinges[h];
  let weight = hingeWeight[h];
  let a = x[q.x].xyz;
  let b = x[q.y].xyz;
  let p = x[q.z].xyz;
  let r = x[q.w].xyz;
  let e = b - a;
  let l = length(e);
  let n0 = cross(p - a, p - b);
  let n1 = cross(r - b, r - a);
  // 单精度下面积的平方可能接近最小的规格化数：先各自归一化再算
  let l0 = length(n0);
  let l1 = length(n1);
  if (l0 < 1e-12 || l1 < 1e-12 || l < 1e-9) { return; }
  let u0 = n0 / l0;
  let u1 = n1 / l1;
  let axis = e / l;
  let turned = atan2(dot(cross(u1, u0), axis), dot(u0, u1)) - weight.z;
  // 熨到两面相向的褶翻向另一侧时，最短转角会继续把布压穿。先展开再沿原方向折回。
  // 领子按预成型的初始形状比较，仍允许静止角跨过 ±π。
  let closedFold = abs(weight.z) > TAU * 0.25 && all(q < vec4u(params.collarStart));
  let angle = select(turned - TAU * round(turned / TAU), turned, closedFold);
  let moment = bendingMoment(angle, weight.y) * weight.x * params.bendScale;
  // 对角顶点沿各自面法线移动改变角度，杠杆为它到公共边的距离；公共边两端按对角顶点的投影位置分担
  let f0 = u0 * (moment / l0);
  let f1 = u1 * (moment / l1);
  pull(q.x, -f0 * dot(p - b, axis) - f1 * dot(r - b, axis));
  pull(q.y, f0 * dot(p - a, axis) + f1 * dot(r - a, axis));
  pull(q.z, -f0 * l);
  pull(q.w, -f1 * l);
}

/** 布自身的弹性：先是各三角形的拉伸，再是各条边的弯曲。力都累加进 force，与次序无关，合在一次派发里 */
@compute @workgroup_size(64)
fn deform(@builtin(global_invocation_id) id: vec3u) {
  let faceCount = arrayLength(&elements);
  if (id.x < faceCount) { stretch(id.x); }
  else if (id.x < faceCount + arrayLength(&hinges)) { bend(id.x - faceCount); }
}
