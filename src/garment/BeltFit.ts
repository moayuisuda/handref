import { Triangle, Vector3 } from 'three';
import { vertexNormals } from '../math/normals';
import { BELT_ROWS, BELT_STATIONS, type BeltMesh } from './belt';

/** 皮带里面离布至少这么远（米） */
const GAP = 5e-4;
/** 皮革挺，只随布料大致的走向弯：中线、宽度方向沿腰平滑的次数，离布远近平滑的次数 */
const LINE_SMOOTHING = 24;
const PUSH_SMOOTHING = 12;

/**
 * 皮带贴在算出来的布上：版型姿态下记住腰上各处对着布料曲面的哪一点，之后每帧取这些点，平滑成一条带子，
 * 再往外移到整个宽度都不陷进布里，把皮带的各个部件（belt.ts）放上去。
 */
export class BeltFit {
  readonly positions: Float32Array<ArrayBuffer>;
  readonly normals: Float32Array<ArrayBuffer>;
  /** 腰上各处的点在哪个三角形里、三个顶点各占多少 */
  private readonly corners: Uint32Array;
  private readonly shares: Float32Array;
  private readonly stations = Array.from({ length: BELT_STATIONS }, () => ({
    seat: Array.from({ length: BELT_ROWS }, () => new Vector3()),
    center: new Vector3(),
    forward: new Vector3(),
    up: new Vector3(),
    out: new Vector3(),
    /** 从方扣沿皮带走到这里的长度 */
    along: 0,
  }));

  /** surface：版型姿态下的布料曲面 */
  constructor(readonly mesh: BeltMesh, surface: { index: Uint32Array; positions: Float32Array }) {
    this.positions = new Float32Array((mesh.place.length / 4) * 3);
    this.normals = new Float32Array(this.positions.length);
    ({ corners: this.corners, shares: this.shares } = bind(mesh, surface));
    this.update(surface.positions);
  }

  /** 布料曲面变了：重新摆好皮带 */
  update(surface: Float32Array): void {
    const { stations } = this;
    this.seat(surface);
    const at = (k: number) => stations[(k + BELT_STATIONS) % BELT_STATIONS];
    for (const key of ['center', 'up'] as const) relax(stations.map((s) => s[key]));
    stations.forEach(({ forward, up, out }, k) => {
      forward.subVectors(at(k + 1).center, at(k - 1).center).normalize();
      out.crossVectors(forward, up).normalize();
      up.crossVectors(out, forward);
    });
    // 往外移到不陷进布里：平滑时只增不减
    const needed = stations.map(({ seat, center, out }) => GAP + Math.max(...seat.map((p) => point.subVectors(p, center).dot(out))));
    let push = needed;
    for (let i = 0; i < PUSH_SMOOTHING; i++) {
      push = push.map((d, k) => Math.max(needed[k], (push[(k + BELT_STATIONS - 1) % BELT_STATIONS] + 2 * d + push[(k + 1) % BELT_STATIONS]) / 4));
    }
    stations.forEach(({ center, out }, k) => center.addScaledVector(out, push[k]));
    for (let k = 1; k < BELT_STATIONS; k++) stations[k].along = stations[k - 1].along + stations[k].center.distanceTo(stations[k - 1].center);
    this.lay();
  }

  /** 腰上各处此刻的点，中线与从下沿到上沿的方向 */
  private seat(surface: Float32Array): void {
    const { corners, shares } = this;
    this.stations.forEach(({ seat, center, up }, k) => {
      center.setScalar(0);
      seat.forEach((p, j) => {
        p.setScalar(0);
        for (let c = (k * BELT_ROWS + j) * 3, end = c + 3; c < end; c++) p.addScaledVector(point.fromArray(surface, corners[c] * 3), shares[c]);
        center.addScaledVector(p, 1 / BELT_ROWS);
      });
      up.subVectors(seat[BELT_ROWS - 1], seat[0]);
    });
  }

  /** 各部件的顶点按皮带坐标放到腰上 */
  private lay(): void {
    const { stations, positions, mesh: { place, index } } = this;
    const last = stations[BELT_STATIONS - 1];
    const round = last.along + last.center.distanceTo(stations[0].center);
    for (let v = 0; v < place.length / 4; v++) {
      const [at, along, across, up] = place.subarray(v * 4, v * 4 + 4);
      const s = (at - Math.floor(at)) * round;
      let lo = 0, hi = BELT_STATIONS;
      while (hi - lo > 1) {
        const middle = (lo + hi) >> 1;
        if (stations[middle].along <= s) lo = middle;
        else hi = middle;
      }
      const a = stations[lo], b = stations[(lo + 1) % BELT_STATIONS];
      const t = (s - a.along) / ((hi === BELT_STATIONS ? round : b.along) - a.along);
      point.lerpVectors(a.center, b.center, t);
      for (const [key, distance] of [['forward', along], ['up', across], ['out', up]] as const) {
        point.addScaledVector(direction.lerpVectors(a[key], b[key], t).normalize(), distance);
      }
      point.toArray(positions, v * 3);
    }
    vertexNormals(positions, index, this.normals);
  }
}

/** 一圈向量各与两边的平均 */
function relax(ring: Vector3[]): void {
  const before = ring.map((v) => v.clone());
  for (let i = 0; i < LINE_SMOOTHING; i++) {
    ring.forEach((v, k) => before[k].copy(v));
    ring.forEach((v, k) => v.multiplyScalar(2).add(before[(k + ring.length - 1) % ring.length]).add(before[(k + 1) % ring.length]).divideScalar(4));
  }
}

/** 皮带所在的各点对着布料曲面上最近的哪个三角形、三个顶点各占多少 */
function bind({ seat, spec }: BeltMesh, { index, positions }: { index: Uint32Array; positions: Float32Array }): { corners: Uint32Array; shares: Float32Array } {
  // 只看皮带一带高度上的三角形
  const near: number[] = [];
  for (let t = 0; t < index.length; t += 3) if (Math.abs(positions[index[t] * 3 + 1] - spec.height) < spec.width) near.push(t);
  const corners = new Uint32Array(seat.length), shares = new Float32Array(seat.length);
  const triangle = new Triangle(), closest = new Vector3(), share = new Vector3();
  for (let o = 0; o < seat.length; o += 3) {
    const target = new Vector3().fromArray(seat, o);
    let best = Infinity;
    for (const t of near) {
      triangle.a.fromArray(positions, index[t] * 3);
      triangle.b.fromArray(positions, index[t + 1] * 3);
      triangle.c.fromArray(positions, index[t + 2] * 3);
      const d = triangle.closestPointToPoint(target, closest).distanceToSquared(target);
      if (d >= best) continue;
      best = d;
      triangle.getBarycoord(closest, share)!.toArray(shares, o);
      corners.set(index.subarray(t, t + 3), o);
    }
  }
  return { corners, shares };
}

const point = new Vector3();
const direction = new Vector3();
