import { SpatialHash } from '../math/SpatialHash';

/**
 * 布面各点外面有多挤：内切球的曲率（1 ÷ 半径）。内切球在布的外侧与布相切于这一点、又不碰到别处的布（中轴），
 * 各点沿法线鼓起的高度小于它的半径，鼓起后的布就不会互相穿过——折角两侧、相对的两层布、贴在一起的袖子与衣身都是同一条规则。
 * 平整处曲率为 0，随弯折连续变大，所以鼓起的高度也连续变化，不会出现一块块的凹坑
 */
export class Headroom {
  /** 各点内切球的曲率（1/米），没有量的点为 0 */
  readonly curvature: Float32Array;
  private readonly hash: SpatialHash;
  private readonly nearby: Int32Array;

  /** radius：只关心半径不到它的球（米）；spacing：相邻两点的间距（米），离一点这么近的布面由它的切平面代表 */
  constructor(count: number, private readonly radius: number, private readonly spacing: number) {
    this.curvature = new Float32Array(count);
    this.hash = new SpatialHash(count);
    this.nearby = new Int32Array(count);
  }

  /** 量出 wanted 为真的各点的 curvature。x、normals：各点的位置与外法线 */
  measure(x: Float32Array, normals: Float32Array, wanted: (i: number) => boolean): void {
    const { curvature, hash, nearby, radius, spacing } = this;
    // 球上的点离切点不超过直径
    hash.build(x, 2 * radius);
    for (let i = 0; i < curvature.length; i++) {
      curvature[i] = 0;
      if (!wanted(i)) continue;
      const o = i * 3;
      const px = x[o], py = x[o + 1], pz = x[o + 2], nx = normals[o], ny = normals[o + 1], nz = normals[o + 2];
      let sharpest = 0;
      const found = hash.query(px, py, pz, nearby);
      for (let k = 0; k < found; k++) {
        const q = nearby[k] * 3;
        const dx = x[q] - px, dy = x[q + 1] - py, dz = x[q + 2] - pz;
        const up = dx * nx + dy * ny + dz * nz;
        if (up <= 0) continue;
        const d2 = dx * dx + dy * dy + dz * dz;
        // 过切点、又过 q 的球：半径 d² / (2 up)
        sharpest = Math.max(sharpest, (2 * up) / d2);
        // 两层布可能贴得比点的间距还近，球先碰到 q 周围的布面而不是 q：改用与 q 处切平面相切的球。
        // m 为切平面朝向切点一侧的法线；切点在 q 的背面时，q 须在正上方一带，否则是同一片布上的邻点
        const distance = -(dx * normals[q] + dy * normals[q + 1] + dz * normals[q + 2]);
        if (distance < 0 && up * up < OVERHEAD * d2) continue;
        const side = Math.sign(distance);
        const mx = side * normals[q], my = side * normals[q + 1], mz = side * normals[q + 2];
        const facing = nx * mx + ny * my + nz * mz;
        if (distance > 0 && facing >= 0) continue;
        const r = Math.abs(distance) / (1 - facing);
        const tx = r * (nx - mx) - dx, ty = r * (ny - my) - dy, tz = r * (nz - mz) - dz;
        if (tx * tx + ty * ty + tz * tz < spacing * spacing) sharpest = Math.max(sharpest, 1 / r);
      }
      curvature[i] = sharpest;
    }
  }
}

/** q 在切点正上方一带：连线与外法线夹角的余弦平方超过它 */
const OVERHEAD = 0.16;
