// WebAssembly 没有对应指令、又在热循环里用到的 WGSL 内置函数

// Cephes 的 atanf：先折到 |t| ≤ tan(π/8)，再用奇次多项式，误差在单精度的几个末位以内
fn atan2(y: f32, x: f32) -> f32 {
  let ax = abs(x);
  let ay = abs(y);
  let most = max(ax, ay);
  if (most == 0.0) { return 0.0; }
  var t = min(ax, ay) / most;
  var base = 0.0;
  if (t > 0.41421356) {
    t = (t - 1.0) / (t + 1.0);
    base = 0.78539816;
  }
  let z = t * t;
  var angle = base + ((((8.05374449538e-2 * z - 1.38776856032e-1) * z + 1.99777106478e-1) * z - 3.33329491539e-1) * z * t + t);
  if (ay > ax) { angle = 1.57079633 - angle; }
  if (x < 0.0) { angle = 3.14159265 - angle; }
  return select(angle, -angle, y < 0.0);
}
