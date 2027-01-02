// 点面、边边两种接触的几何。接触的四个顶点：点面为 (p, a, b, c)，边边为 (a, b, p, q)；第一个顶点的最高位标出是边边

const EDGE_EDGE = 0x80000000u;
/** 近似平行的两条边（夹角正弦小于它）没有确定的公垂线，由点面的接触处理 */
const PARALLEL = 0.05;

/** 一对接触的间隙：公共法线（单位向量）、沿它的有符号距离、四个点的权重；投影没有重叠时 valid 为 false */
struct Gap {
  normal: vec3f,
  distance: f32,
  weight: vec4f,
  valid: bool,
}

/** 点 p 到三角形所在平面。inside：要求投影在三角形内 */
fn faceGap(p: vec3f, a: vec3f, b: vec3f, c: vec3f, inside: bool) -> Gap {
  var out: Gap;
  let u = b - a;
  let v = c - a;
  let w = p - a;
  let n = cross(u, v);
  let l = length(n);
  if (l < 1e-9) { return out; }
  out.normal = n / l;
  let beta = dot(cross(w, v), out.normal) / l;
  let gamma = dot(cross(u, w), out.normal) / l;
  out.weight = vec4f(1.0, beta + gamma - 1.0, -beta, -gamma);
  out.distance = dot(w, out.normal);
  out.valid = !inside || (beta >= 0.0 && gamma >= 0.0 && beta + gamma <= 1.0);
  return out;
}

/** 边 ab 与边 pq 的公垂线。inside：要求垂足在两条边上 */
fn edgeGap(a: vec3f, b: vec3f, p: vec3f, q: vec3f, inside: bool) -> Gap {
  var out: Gap;
  let u = b - a;
  let v = q - p;
  let r = a - p;
  let uu = dot(u, u);
  let vv = dot(v, v);
  let uv = dot(u, v);
  let n = cross(u, v);
  let n2 = dot(n, n);
  if (n2 <= PARALLEL * PARALLEL * uu * vv) { return out; }
  let s = (uv * dot(v, r) - vv * dot(u, r)) / n2;
  let t = (uu * dot(v, r) - uv * dot(u, r)) / n2;
  out.normal = n / sqrt(n2);
  out.distance = dot(r, out.normal);
  out.weight = vec4f(1.0 - s, s, t - 1.0, -t);
  out.valid = !inside || (s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0);
  return out;
}

/** 线段 ab、pq 上最近的两点在 b、q 端的权重（Ericson「Real-Time Collision Detection」5.1.9） */
fn closestOnEdges(a: vec3f, b: vec3f, p: vec3f, q: vec3f) -> vec2f {
  let u = b - a;
  let v = q - p;
  let r = a - p;
  let uu = dot(u, u);
  let vv = dot(v, v);
  let uv = dot(u, v);
  let ur = dot(u, r);
  let vr = dot(v, r);
  let n2 = uu * vv - uv * uv;
  var s = 0.0;
  if (n2 > 1e-6 * uu * vv) { s = clamp((uv * vr - ur * vv) / n2, 0.0, 1.0); }
  var t = (uv * s + vr) / vv;
  if (t < 0.0 || t > 1.0) {
    t = clamp(t, 0.0, 1.0);
    s = clamp((uv * t - ur) / uu, 0.0, 1.0);
  }
  return vec2f(s, t);
}

/** 线段 ab、pq 之间的距离 */
fn segmentDistance(a: vec3f, b: vec3f, p: vec3f, q: vec3f) -> f32 {
  let at = closestOnEdges(a, b, p, q);
  return distance(mix(a, b, at.x), mix(p, q, at.y));
}

fn pointSegmentDistance(p: vec3f, a: vec3f, b: vec3f) -> f32 {
  let u = b - a;
  return length(p - a - u * clamp(dot(p - a, u) / dot(u, u), 0.0, 1.0));
}

/** 线段 ab 上离 p 最近的点在 b 端的权重 */
fn nearestOnSegment(p: vec3f, a: vec3f, b: vec3f) -> f32 {
  let u = b - a;
  return clamp(dot(p - a, u) / dot(u, u), 0.0, 1.0);
}

/** 三角形上离 p 最近的点的重心坐标 */
fn nearestOnTriangle(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
  let g = faceGap(p, a, b, c, true);
  if (g.valid) { return -g.weight.yzw; }
  let s = vec3f(nearestOnSegment(p, a, b), nearestOnSegment(p, b, c), nearestOnSegment(p, c, a));
  let d = vec3f(distance(p, mix(a, b, s.x)), distance(p, mix(b, c, s.y)), distance(p, mix(c, a, s.z)));
  if (d.x <= d.y && d.x <= d.z) { return vec3f(1.0 - s.x, s.x, 0.0); }
  if (d.y <= d.z) { return vec3f(0.0, 1.0 - s.y, s.y); }
  return vec3f(s.z, 0.0, 1.0 - s.z);
}

/** 点到三角形的距离 */
fn triangleDistance(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> f32 {
  let g = faceGap(p, a, b, c, true);
  if (g.valid) { return abs(g.distance); }
  return min(pointSegmentDistance(p, a, b), min(pointSegmentDistance(p, b, c), pointSegmentDistance(p, c, a)));
}

/** 线段 ab 穿过三角形 pqr 的地方：三角形的法线、在线段上的位置、在三角形中的重心坐标；没有穿过时 valid 为 false */
struct Hit {
  normal: vec3f,
  s: f32,
  weight: vec3f,
  valid: bool,
}

fn pierce(a: vec3f, b: vec3f, p: vec3f, q: vec3f, r: vec3f) -> Hit {
  var out: Hit;
  let u = q - p;
  let v = r - p;
  let n = cross(u, v);
  let l = length(n);
  if (l < 1e-9) { return out; }
  out.normal = n / l;
  let da = dot(out.normal, a - p);
  let db = dot(out.normal, b - p);
  if (da * db >= 0.0) { return out; }
  out.s = da / (da - db);
  let w = mix(a, b, out.s) - p;
  let kq = dot(cross(w, v), out.normal) / l;
  let kr = dot(cross(u, w), out.normal) / l;
  out.weight = vec3f(1.0 - kq - kr, kq, kr);
  out.valid = kq >= 0.0 && kr >= 0.0 && kq + kr <= 1.0;
  return out;
}
