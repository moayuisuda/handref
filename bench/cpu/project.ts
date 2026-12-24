import { add, sub, dot, scale, length, xyz, w } from './vector';

// 投影到以 center 为中心的允许移动范围，避免越过已查找的接触区域。
@inline function within(p: v128, center: v128, radius: f32): v128 {
  const v = sub(p, center);
  return add(center, scale(v, min<f32>(1, radius / max<f32>(length(v), 1e-12))));
}

// 分层投影调用 onBoard 时上一步和当前位置相同，板自身漂移为零，只有法向修正。
function board(p: v128, center: v128, half: v128, round: f32, thickness: f32): v128 {
  const delta = sub(p, center);
  const q = xyz(add(sub(f32x4.abs(delta), half), f32x4.splat(round)));
  const outside = f32x4.max(q, f32x4.splat(0)), d = length(outside);
  const x = f32x4.extract_lane(q, 0), y = f32x4.extract_lane(q, 1), z = f32x4.extract_lane(q, 2);
  const nearest = max(x, max(y,z));
  const depth = thickness + round - d - min<f32>(nearest, 0);
  if (depth <= 0) return p;
  const n = d > 0 ? scale(outside, 1 / d)
    : nearest == x ? f32x4(1,0,0,0) : nearest == z ? f32x4(0,0,1,0) : f32x4(0,1,0,0);
  const zero = f32x4.splat(0);
  const signed = v128.bitselect(n, f32x4.neg(n), f32x4.gt(delta, zero));
  return add(p, scale(v128.and(signed, f32x4.ne(delta, zero)), depth));
}

export const FIXED: f32 = 1e8;

@inline export function collect(sum: usize): v128 {
  const n = load<i32>(sum, 12);
  if (n == 0) return f32x4.splat(0);
  const value = xyz(f32x4.convert_i32x4_s(v128.load(sum)));
  v128.store(sum, i32x4.splat(0));
  return f32x4.div(value, f32x4.splat(FIXED * f32(n)));
}

// 重放最后一个子步的坐板位置，与接触求解中的共同位移和分离位移共用。
@inline export function boardCorrection(p: v128, params: usize): v128 {
  const thickness = load<f32>(params + 9 * 4);
  const top = load<f32>(params + 32 * 4), floor = load<f32>(params + 11 * 4);
  const half = v128.load(params + 39 * 4), ry = f32x4.extract_lane(half, 1);
  const center = f32x4(0, top - ry, load<f32>(params + 28 * 4), 0);
  if (w(half) > 0 && top > floor && abs(f32x4.extract_lane(p, 1) - top + ry) < ry + thickness) {
    return sub(board(p, center, half, w(half), thickness), p);
  }
  return f32x4.splat(0);
}

// 样本来自一帧的最后一个子步，坐板已抵达本帧目标高度。
export function project(x: usize, previous: usize, led: usize, sum: usize, bound: usize,
                        moves: usize, searched: usize, vertices: i32, params: usize): void {
  const interval = load<f32>(params + 18 * 4), steps = load<f32>(params + 27 * 4);
  const share = f32((i32(steps) - 1) % i32(interval) + 1) / interval;
  const slack = load<f32>(params + 14 * 4);
  for (let i = 0; i < vertices; i++) {
    const j = i * 16, current = v128.load(x + j);
    const by = collect(sum + j);
    if (w(current) == 0) continue;
    const start = add(v128.load(searched + j), scale(v128.load(moves + 2*j), share));
    const own = v128.load(moves + 2*j + 16);
    let p = add(current, by);
    p = add(p, boardCorrection(p, params));
    const gone = min(share, max<f32>(0, dot(sub(p, start), own) / max<f32>(dot(own, own), 1e-12)));
    p = within(p, add(start, scale(own, gone)), slack / 2);
    const room = load<u32>(bound + i * 4);
    if (room != 0xffffffff) p = within(p, add(v128.load(previous + j), v128.load(led + j)), f32(room) / FIXED);
    p = f32x4.replace_lane(p, 3, w(current));
    store<f32>(led + j, i32x4.all_true(f32x4.eq(p, current)) ? 1 : 0, 12);
    v128.store(x + j, p);
  }
}
