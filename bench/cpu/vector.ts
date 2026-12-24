// 位置的第 4 个分量是质量倒数，参与位移运算前清掉它。
@inline export function xyz(a: v128): v128 { return f32x4.replace_lane(a, 3, 0); }
@inline export function w(a: v128): f32 { return f32x4.extract_lane(a, 3); }
@inline export function scale(a: v128, k: f32): v128 { return f32x4.mul(a, f32x4.splat(k)); }
@inline export function dot(a: v128, b: v128): f32 {
  const p = f32x4.mul(a, b);
  return f32x4.extract_lane(p, 0) + f32x4.extract_lane(p, 1) + f32x4.extract_lane(p, 2);
}
@inline export function length(a: v128): f32 { return sqrt(dot(a, a)); }
@inline function yzx(a: v128): v128 { return i32x4.shuffle(a, a, 1, 2, 0, 3); }
@inline export function cross(a: v128, b: v128): v128 {
  return yzx(f32x4.sub(f32x4.mul(a, yzx(b)), f32x4.mul(yzx(a), b)));
}
@inline export function add(a: v128, b: v128): v128 { return f32x4.add(a, b); }
@inline export function sub(a: v128, b: v128): v128 { return f32x4.sub(a, b); }
