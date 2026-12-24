import { add, sub, cross, dot, length, scale, xyz, w } from './vector';

// contactGeometry.wgsl 中两种接触共用四个索引，首位标明边边。
const EDGE_EDGE: u32 = 0x80000000;
import { boardCorrection, collect, FIXED, project } from './project';
@inline function clamp01(s: f32): f32 { return min<f32>(1, max<f32>(0, s)); }
@inline function pointSegment(p: v128, a: v128, b: v128): f32 {
  const u = sub(b, a), d = sub(p, a);
  return length(sub(d, scale(u, clamp01(dot(d, u) / dot(u, u)))));
}

// 分离距离是到有限图元的距离，带符号间隙是到所在平面或公垂线的投影。
function face(p: v128, a: v128, b: v128, c: v128, gap: usize, weights: usize = 0): f32 {
  const u = sub(b, a), v = sub(c, a), d = sub(p, a);
  const n = cross(u, v), l = length(n);
  if (l >= 1e-9) {
    const normal = scale(n, 1 / l);
    const beta = dot(cross(d, v), normal) / l, gamma = dot(cross(u, d), normal) / l;
    const distance = dot(d, normal);
    v128.store(gap, f32x4.replace_lane(normal, 3, distance));
    if (beta >= 0 && gamma >= 0 && beta + gamma <= 1) {
      if (weights) v128.store(weights, f32x4(1, beta + gamma - 1, -beta, -gamma));
      return abs(distance);
    }
  } else {
    v128.store(gap, f32x4.splat(0));
  }
  if (weights) return -1;
  return min(pointSegment(p, a, b), min(pointSegment(p, b, c), pointSegment(p, c, a)));
}

function edges(a: v128, b: v128, p: v128, q: v128, gap: usize, weights: usize = 0): f32 {
  const u = sub(b, a), v = sub(q, p), r = sub(a, p);
  const uu = dot(u,u), vv = dot(v,v), uv = dot(u,v), ur = dot(u,r), vr = dot(v,r);
  const n = cross(u,v), n2 = dot(n,n);
  let normal = f32x4.splat(0);
  if (n2 > f32(0.05) * f32(0.05) * uu * vv) normal = scale(n, 1 / sqrt(n2));
  v128.store(gap, f32x4.replace_lane(normal, 3, dot(r, normal)));
  if (weights) {
    if (n2 <= f32(0.05) * f32(0.05) * uu * vv) return -1;
    const s = (uv * vr - vv * ur) / n2, t = (uu * vr - uv * ur) / n2;
    if (s < 0 || s > 1 || t < 0 || t > 1) return -1;
    v128.store(weights, f32x4(1 - s, s, t - 1, -t));
    return abs(dot(r, normal));
  }
  const det = uu * vv - uv * uv;
  let s: f32 = det > f32(1e-6) * uu * vv ? clamp01((uv * vr - ur * vv) / det) : 0;
  let t = (uv * s + vr) / vv;
  if (t < 0 || t > 1) {
    t = clamp01(t);
    s = clamp01((uv * t - ur) / uu);
  }
  return length(sub(add(r, scale(u, s)), scale(v, t)));
}

export function measure(previous: usize, contacts: usize, count: i32, separation: usize, gaps: usize): void {
  for (let i = 0; i < count; i++) {
    const pair = contacts + i * 16, first = load<u32>(pair), gap = gaps + i * 16;
    const a = v128.load(previous + (first & ~EDGE_EDGE) * 16);
    const b = v128.load(previous + load<u32>(pair, 4) * 16);
    const c = v128.load(previous + load<u32>(pair, 8) * 16);
    const d = v128.load(previous + load<u32>(pair, 12) * 16);
    store<f32>(separation + i * 4, first & EDGE_EDGE ? edges(a,b,c,d,gap) : face(a,b,c,d,gap));
  }
}

@inline function spread(edge: bool, a: v128, b: v128, c: v128, d: v128): f32 {
  const first = max(length(sub(a, c)), length(sub(a, d)));
  return max(first, edge ? max(length(sub(b, c)), length(sub(b, d))) : length(sub(a, b)));
}

// Jacobi 的每轮累积与显卡同样的定点位移，保证不依赖接触列表顺序。
@inline function accumulate(sum: usize, delta: v128): void {
  const units = i32x4.trunc_sat_f32x4_s(f32x4.nearest(scale(delta, FIXED)));
  v128.store(sum, i32x4.add(v128.load(sum), i32x4.replace_lane(units, 3, 1)));
}

export function follow(previous: usize, contacts: usize, count: i32, separation: usize, led: usize,
                       sum: usize, vertices: i32, params: usize, passes: i32): void {
  const floor = load<f32>(params + 11 * 4);
  for (let pass = 0; pass < passes; pass++) {
    for (let i = 0; i < count; i++) {
      const pair = contacts + i * 16, first = load<u32>(pair);
      const a = v128.load(led + (first & ~EDGE_EDGE) * 16);
      const b = v128.load(led + load<u32>(pair, 4) * 16);
      const c = v128.load(led + load<u32>(pair, 8) * 16);
      const d = v128.load(led + load<u32>(pair, 12) * 16);
      const apart = spread((first & EDGE_EDGE) != 0, a,b,c,d);
      const room = load<f32>(separation + i * 4) * f32(0.2);
      if (apart <= room) continue;
      let fixed: f32 = 0, total = f32x4.splat(0);
      for (let k = 0; k < 4; k++) {
        const offset = (load<u32>(pair + k * 4) & ~EDGE_EDGE) * 16;
        if (load<f32>(previous + offset, 12) == 0) {
          fixed += 1;
          total = add(total, v128.load(led + offset));
        }
      }
      const together = fixed > 0 ? scale(total, 1 / fixed) : scale(add(add(add(a,b),c),d), 0.25);
      for (let k = 0; k < 4; k++) {
        const offset = (load<u32>(pair + k * 4) & ~EDGE_EDGE) * 16;
        if (load<f32>(previous + offset, 12) != 0) {
          accumulate(sum + offset, scale(sub(together, v128.load(led + offset)), 1 - room / apart));
        }
      }
    }
    for (let i = 0; i < vertices; i++) {
      const offset = i * 16;
      let move = add(v128.load(led + offset), collect(sum + offset));
      move = add(move, boardCorrection(add(v128.load(previous + offset), move), params));
      const y = max(f32x4.extract_lane(move, 1), floor - load<f32>(previous + offset, 4));
      v128.store(led + offset, f32x4.replace_lane(move, 1, y));
    }
  }
}

function boundMoves(contacts: usize, count: i32, separation: usize, led: usize, bound: usize): void {
  for (let i = 0; i < count; i++) {
    const pair = contacts + i * 16, first = load<u32>(pair);
    const a = v128.load(led + (first & ~EDGE_EDGE) * 16);
    const b = v128.load(led + load<u32>(pair, 4) * 16);
    const c = v128.load(led + load<u32>(pair, 8) * 16);
    const d = v128.load(led + load<u32>(pair, 12) * 16);
    const drift = spread((first & EDGE_EDGE) != 0, a,b,c,d);
    const room = u32(max<f32>(0, load<f32>(separation + i * 4) - drift) * f32(0.9) * f32(0.5) * FIXED);
    for (let k = 0; k < 4; k++) {
      const at = bound + (load<u32>(pair + k * 4) & ~EDGE_EDGE) * 4;
      store<u32>(at, min(room, load<u32>(at)));
    }
  }
}

@inline function sum4(a: v128): f32 {
  return f32x4.extract_lane(a,0) + f32x4.extract_lane(a,1) + f32x4.extract_lane(a,2) + w(a);
}

// 本试点限无门襟、无纽扣的裙装。沿用缝边两侧实际可动权重和纸样间距。
function pushApart(x: usize, rest: usize, contacts: usize, count: i32, led: usize, gaps: usize,
                   sum: usize, touched: usize, scratch: usize, distance: f32, recovery: f32): void {
  for (let i = 0; i < count; i++) {
    const pair = contacts + i * 16, first = load<u32>(pair);
    const ia = (first & ~EDGE_EDGE) * 16, ib = load<u32>(pair,4) * 16;
    const ic = load<u32>(pair,8) * 16, id = load<u32>(pair,12) * 16;
    if (load<u8>(touched + i) == 0 && load<f32>(led + ia,12) + load<f32>(led + ib,12)
        + load<f32>(led + ic,12) + load<f32>(led + id,12) == 4) continue;
    const a = v128.load(x + ia), b = v128.load(x + ib), c = v128.load(x + ic), d = v128.load(x + id);
    const edge = (first & EDGE_EDGE) != 0;
    const weights = scratch + 16;
    if ((edge ? edges(a,b,c,d,scratch,weights) : face(a,b,c,d,scratch,weights)) < 0) continue;
    const before = v128.load(gaps + i * 16);
    if (dot(before,before) == 0) continue;
    let gap = v128.load(scratch);
    if ((dot(gap,before) < 0) != (w(before) < 0)) gap = f32x4.neg(gap);
    const mass = f32x4(w(a), w(b), w(c), w(d)), weight = v128.load(weights);
    const total = sum4(f32x4.mul(mass, f32x4.mul(weight, weight)));
    if (total == 0) continue;
    // 与 contactSolve.wgsl 一致：仅在缝边可撑开的距离低于定点分辨率时衰减投影。
    const movable = min<f32>(1, sum4(v128.and(f32x4.abs(weight), f32x4.gt(mass, f32x4.splat(0)))));
    const mobility = movable * movable;
    let spacing = distance;
    if (mobility < 1) {
      const ra = v128.load(rest + ia), rb = v128.load(rest + ib);
      const rc = v128.load(rest + ic), rd = v128.load(rest + id);
      const initial = edge ? edges(ra,rb,rc,rd,scratch) : face(ra,rb,rc,rd,scratch);
      spacing = min(distance, initial) * (1 - mobility) + distance * mobility;
    }
    const response = min<f32>(1, mobility * distance * FIXED);
    const depth = response * (min(abs(w(before)) + recovery, spacing) - w(gap));
    if (depth <= 0) continue;
    store<u8>(touched + i, 1);
    for (let k = 0; k < 4; k++) {
      const offset = (load<u32>(pair + k * 4) & ~EDGE_EDGE) * 16;
      const inv = load<f32>(x + offset,12);
      if (inv > 0) accumulate(sum + offset, scale(gap, inv * load<f32>(weights + k * 4) * depth / total));
    }
  }
}

export function solveContacts(x: usize, previous: usize, rest: usize, contacts: usize, count: i32,
                              separation: usize, gaps: usize, led: usize, sum: usize, bound: usize, touched: usize,
                              scratch: usize, moves: usize, searched: usize, vertices: i32, params: usize, passes: i32): void {
  memory.fill(bound, 255, vertices * 4);
  memory.fill(touched, 0, count);
  boundMoves(contacts, count, separation, led, bound);
  for (let k = 0; k < passes; k++) {
    pushApart(x, rest, contacts, count, led, gaps, sum, touched, scratch, load<f32>(params + 13*4), load<f32>(params + 15*4));
    project(x, previous, led, sum, bound, moves, searched, vertices, params);
  }
}
