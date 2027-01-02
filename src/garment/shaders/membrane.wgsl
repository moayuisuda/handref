// 布面内的弹性。纸样上的单位横纹、直纹被映射为三维向量 u、v，由它们的长度和夹角得到拉伸、剪切。
// 布几乎拉不长，但一压就塌成小于网格的细褶，所以受压时的刚度小得多

struct Element {
  ids: vec3u,
  area: f32,
  /** 形函数沿横纹、直纹的梯度；w 为受拉时的刚度（牛 / 米） */
  weft: vec4f,
  warp: vec4f,
  /** 剪切刚度，横纹、直纹方向受压时的刚度 */
  shear: f32,
  press: vec2f,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> previous: array<vec4f>;
@group(0) @binding(3) var<storage, read> elements: array<Element>;

/** 纱线大致被拉直时的伸长率。在这之前拉直的是纱线的弯曲，很软；之后拉的是纱线本身 */
const STRAIGHTENED = 0.05;
/** 纱线本身比它的弯曲硬多少倍 */
const YARN = 10.0;

/** 伸长到 l 倍时的应力 ÷ l */
fn stress(l: f32, tension: f32, press: f32) -> f32 {
  let strain = l - 1.0;
  let taut = strain * strain / (strain * strain + STRAIGHTENED * STRAIGHTENED);
  return select(press, tension * mix(1.0, YARN, taut), strain > 0.0) * strain / max(l, 1e-6);
}

fn stretch(t: u32) {
  let e = elements[t];
  let p = mat3x4f(x[e.ids.x], x[e.ids.y], x[e.ids.z]);
  let ab = p[1].xyz - p[0].xyz;
  let ac = p[2].xyz - p[0].xyz;
  let u = ab * e.weft.y + ac * e.weft.z;
  let v = ab * e.warp.y + ac * e.warp.z;
  let uu = dot(u, u);
  let vv = dot(v, v);
  let uv = dot(u, v);
  // 对称的二阶应力：横纹、直纹、两者之间
  let s = vec3f(stress(sqrt(uu), e.weft.w, e.press.x), stress(sqrt(vv), e.warp.w, e.press.y), e.shear * uv);
  let alongWeft = (u * s.x + v * s.z) * e.area;
  let alongWarp = (u * s.z + v * s.y) * e.area;
  // 纱线之间的摩擦消去相邻两点的相对运动，整块布一起的摆动不受影响。每条边由两侧的三角形各担一半
  let moved = mat3x3f(p[0].xyz - previous[e.ids.x].xyz, p[1].xyz - previous[e.ids.y].xyz, p[2].xyz - previous[e.ids.z].xyz);
  for (var k = 0u; k < 3u; k++) {
    let next = (k + 1u) % 3u;
    let last = (k + 2u) % 3u;
    let rub = drag(p[k].w, p[next].w) * (moved[next] - moved[k]) + drag(p[k].w, p[last].w) * (moved[last] - moved[k]);
    pull(e.ids[k], rub - alongWeft * e.weft[k] - alongWarp * e.warp[k]);
  }
}

fn drag(a: f32, b: f32) -> f32 {
  if (a + b == 0.0) { return 0.0; }
  return 0.5 * params.internalDamping / ((a + b) * params.h * params.h);
}
