// AssemblyScript，直接使用 WebGPU 已分组的约束和 vec4 数据布局。热循环内不分配对象。
import { add, sub, cross, dot, length, scale, w, xyz } from './vector';

export function stretch(x: usize, edges: usize, rest: usize, count: i32, tension: f32, compression: f32, backward: bool): void {
  // 同组内可动顶点互不相交，反扫整个数组等价于只反转组的顺序。
  for (let j = 0; j < count; j++) {
    const i = backward ? count - j - 1 : j;
    const pair = edges + i * 8, r = rest + i * 16;
    const a = x + load<u32>(pair) * 16, b = x + load<u32>(pair, 4) * 16;
    const p = v128.load(a), q = v128.load(b);
    const d = xyz(sub(p, q)), l = length(d);
    if (l < 1e-9) continue;
    const target = load<f32>(r);
    const alpha = l > target ? tension : max(tension, compression / load<f32>(r, 12));
    const s = scale(d, (target - l) / (l * (w(p) + w(q) + alpha)));
    v128.store(a, add(p, scale(s, w(p))));
    v128.store(b, sub(q, scale(s, w(q))));
  }
}

export function bend(x: usize, hinges: usize, weights: usize, count: i32, bendScale: f32, crease: f32): void {
  const tau: f32 = 2 * Mathf.PI;
  for (let i = 0; i < count; i++) {
    const h = hinges + i * 16, weight = weights + i * 16;
    const ia = x + load<u32>(h) * 16, ib = x + load<u32>(h, 4) * 16;
    const ip = x + load<u32>(h, 8) * 16, ir = x + load<u32>(h, 12) * 16;
    const a = v128.load(ia), b = v128.load(ib), p = v128.load(ip), r = v128.load(ir);
    const e = sub(b, a), l = length(e);
    const n0 = cross(sub(p, a), sub(p, b)), n1 = cross(sub(r, b), sub(r, a));
    const l0 = length(n0), l1 = length(n1);
    if (l0 < 1e-12 || l1 < 1e-12 || l < 1e-9) continue;
    const u0 = scale(n0, 1 / l0), u1 = scale(n1, 1 / l1), axis = scale(e, 1 / l);
    // 对齐 bend.wgsl 的有符号二面角和熨褶静止角，避免在 ±π 翻转。
    const turned = Mathf.atan2(dot(cross(u1, u0), axis), dot(u0, u1)) - load<f32>(weight, 8);
    const angle = turned - tau * nearest(turned / tau);
    const g2 = scale(u0, l / l0), g3 = scale(u1, l / l1);
    const g0 = add(scale(u0, dot(sub(p, b), axis) / l0), scale(u1, dot(sub(r, b), axis) / l1));
    const g1 = add(scale(u0, -dot(sub(p, a), axis) / l0), scale(u1, -dot(sub(r, a), axis) / l1));
    const yielded = max<f32>(1, abs(angle) / (crease * load<f32>(weight, 4)));
    const denom = w(a)*dot(g0,g0) + w(b)*dot(g1,g1) + w(p)*dot(g2,g2) + w(r)*dot(g3,g3)
      + load<f32>(weight) * bendScale * (yielded * yielded);
    const s = -angle / denom;
    v128.store(ia, add(a, scale(g0, w(a) * s)));
    v128.store(ib, add(b, scale(g1, w(b) * s)));
    v128.store(ip, add(p, scale(g2, w(p) * s)));
    v128.store(ir, add(r, scale(g3, w(r) * s)));
  }
}
export { measure, follow, solveContacts } from './contact';
