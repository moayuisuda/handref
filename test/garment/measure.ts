import { Ray, Triangle, Vector3 } from 'three';
import { Buttonholes } from '../../src/garment/Buttonholes';
import { ClothSurface } from '../../src/garment/ClothSurface';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import type { GarmentMesh } from '../../src/garment/pattern';
import { BodyShape } from '../../src/torso/bodyShape';
import { SIDES, limbName, torsoJoint } from '../../src/torso/skeleton';

/** 网格的开口：只属于一个三角形的边连成的环，每个环给出顶点 */
export function openings(index: Uint32Array): number[][] {
  const count = new Map<string, number>();
  for (let t = 0; t < index.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = index[t + k], b = index[t + ((k + 1) % 3)];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      count.set(key, (count.get(key) ?? 0) + 1);
    }
  }
  const next = new Map<number, number[]>();
  for (const [key, n] of count) {
    if (n !== 1) continue;
    const [a, b] = key.split(',').map(Number);
    next.set(a, [...(next.get(a) ?? []), b]);
    next.set(b, [...(next.get(b) ?? []), a]);
  }
  const seen = new Set<number>();
  const loops: number[][] = [];
  for (const start of next.keys()) {
    if (seen.has(start)) continue;
    const loop: number[] = [];
    const stack = [start];
    while (stack.length) {
      const v = stack.pop()!;
      if (seen.has(v)) continue;
      seen.add(v);
      loop.push(v);
      stack.push(...next.get(v)!);
    }
    loops.push(loop);
  }
  return loops;
}

// 把渲染网格按缝线合回布面顶点，保留开孔时新增的孔沿顶点。
export function perforatedIndex(surface: ClothSurface, holes: Buttonholes): Uint32Array {
  const { vertex } = surface.cut;
  const base = surface.positions.length / 3;
  return holes.index.map((v) => v < vertex.length ? vertex[v] : base + v - vertex.length);
}

/** 显示的布面只按碰得到的部位推离人台，远处部位的平滑合并会让整个人台的表面再鼓出一点（米） */
const BLENDED = 2e-4;
/**
 * 显示的网格上进入人台的顶点数。人台取布料碰撞用的形体：
 * 肘窝里、手臂贴着躯干的地方让出了一条缝给夹在中间的布，布在缝里不算穿进去
 */
export function inside({ body, surface: { positions: x } }: ClothSimulation, hidden: (v: number) => boolean = () => false): number {
  let n = 0;
  for (let i = 0; i < x.length; i += 3) if (body.distance(x[i], x[i + 1], x[i + 2]) < -BLENDED && !hidden(i / 3)) n++;
  return n;
}

/** 逐边比较穿着与裁片长度。a、b 是位置数组中的偏移量。 */
export function measureEdges(x: Float32Array, { index, cut }: GarmentMesh, visit: (a: number, b: number, length: number, rest: number) => void) {
  for (let t = 0; t < index.length; t++) {
    const u = t % 3 === 2 ? t - 2 : t + 1;
    const a = index[t] * 3, b = index[u] * 3, p = cut.index[t] * 2, q = cut.index[u] * 2;
    const rest = Math.hypot(cut.uv[p] - cut.uv[q], cut.uv[p + 1] - cut.uv[q + 1]);
    visit(a, b, Math.hypot(x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2]), rest);
  }
}

/** 从人台表面沿观察方向向外发射射线，检查显示用的细分布面能否遮住该点。 */
export function coverageAlong({ positions, index }: ClothSurface, direction: Vector3) {
  const a = new Vector3(), b = new Vector3(), c = new Vector3(), hit = new Vector3();
  const ray = new Ray(new Vector3(), direction);
  return (p: Vector3) => {
    ray.origin.copy(p);
    for (let t = 0; t < index.length; t += 3) {
      a.fromArray(positions, 3 * index[t]);
      b.fromArray(positions, 3 * index[t + 1]);
      c.fromArray(positions, 3 * index[t + 2]);
      if (ray.intersectTriangle(a, b, c, false, hit)) return true;
    }
    return false;
  };
}

/** 站立时衣身正面在高度 y 处的褶子多深（米）：从上方看，布比绷在它外面的一根线最多凹进去多少；光滑的圆筒为 0 */
export function frontFold(x: Float32Array, y: number): number {
  const front: [number, number][] = [];
  for (let o = 0; o < x.length; o += 3) if (Math.abs(x[o + 1] - y) < 0.012 && Math.abs(x[o]) < 0.08 && x[o + 2] > 0) front.push([x[o], x[o + 2]]);
  front.sort((a, b) => a[0] - b[0]);
  const line: [number, number][] = [];
  for (const p of front) {
    const bulges = ([a, b]: [number, number][]) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0;
    while (line.length > 1 && !bulges([line[line.length - 2], line[line.length - 1]])) line.pop();
    line.push(p);
  }
  const over = (at: number) => {
    const k = Math.max(line.findIndex(([u]) => u >= at), 1);
    const [a, b] = [line[k - 1], line[k]];
    return a[1] + ((b[1] - a[1]) * (at - a[0])) / (b[0] - a[0]);
  };
  return Math.max(...front.map(([u, z]) => over(u) - z));
}

/** 腿骨（髋到膝、膝到踝）穿过布的处数：腿从裤腿、裙子里戳出来了。膝盖折到底时骨头有一小截落在膝窝的缝里，布夹在那里不算 */
export function piercedLegs({ pose: { p }, positions: x, body }: ClothSimulation, index: Uint32Array): number {
  const corners = [new Vector3(), new Vector3(), new Vector3()];
  const ray = new Ray(), hit = new Vector3();
  let n = 0;
  for (const side of SIDES) {
    for (const [from, to] of [['hip', 'knee'], ['knee', 'ankle']] as const) {
      const a = p[torsoJoint(limbName(from, side))], b = p[torsoJoint(limbName(to, side))];
      ray.origin.copy(a);
      ray.direction.subVectors(b, a).normalize();
      for (let t = 0; t < index.length; t += 3) {
        corners.forEach((c, k) => c.fromArray(x, index[t + k] * 3));
        if (ray.intersectTriangle(corners[0], corners[1], corners[2], false, hit) && hit.distanceTo(a) < a.distanceTo(b) && body.distance(hit.x, hit.y, hit.z) < 0) n++;
      }
    }
  }
  return n;
}

/** 离地这么高以内是堆在脚边的裙摆（米） */
const HEAPED = 0.05;
/** 布面（各顶点与各边中点）陷进人台最深多少（米）。人台不给布让出缝隙：夹进膝窝里的也算陷进去。堆在脚边的不算 */
export function deepestSink({ positions: x, pose, mesh: { figure } }: ClothSimulation, index: Uint32Array): number {
  const body = new BodyShape(figure).setPose(pose);
  let deepest = 0;
  for (let i = 0; i < index.length; i++) {
    const a = index[i] * 3, b = index[i % 3 === 2 ? i - 2 : i + 1] * 3;
    if (Math.min(x[a + 1], x[b + 1]) < HEAPED) continue;
    deepest = Math.max(deepest, -body.distance(x[a], x[a + 1], x[a + 2]), -body.distance((x[a] + x[b]) / 2, (x[a + 1] + x[b + 1]) / 2, (x[a + 2] + x[b + 2]) / 2));
  }
  return deepest;
}

/** 熨出的折痕里，两侧仍折过 90° 以上、折向也对的记为 1，反向对折记为 -1，其余为 0。 */
export function foldDirections(x: Float32Array, { index, folds }: GarmentMesh) {
  const key = (a: number, b: number) => `${a}-${b}`;
  const third = new Map<string, number>();
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) third.set(key(index[t + k], index[t + ((k + 1) % 3)]), index[t + ((k + 2) % 3)]);
  const at = (v: number) => new Vector3().fromArray(x, v * 3);
  return folds.map(({ a, b, angle }) => {
    const p = at(a), q = at(b), c = at(third.get(key(a, b))!), d = at(third.get(key(b, a))!);
    const n = new Triangle(p, q, c).getNormal(new Vector3()), m = new Triangle(q, p, d).getNormal(new Vector3());
    // 另一侧在这一侧的背面：向外凸
    const convex = n.dot(d.sub(p)) < 0;
    if (n.dot(m) >= 0) return 0;
    return convex === (angle > 0) ? 1 : -1;
  });
}

// 在版型的指定高度区间量相邻两段折痕的转角。取分位数，允许局部自然弯折，拦住逐格反复拐弯的锯齿。
export function creaseTurn({ mesh, positions }: ClothSimulation, bottom: number, top: number, quantile: number): number {
  const next = new Map(mesh.folds.map(({ a, b }) => [a, b]));
  const point = (v: number) => new Vector3().fromArray(positions, 3 * v);
  const turns: number[] = [];
  for (const { a, b } of mesh.folds) {
    const c = next.get(b);
    const y = mesh.positions[3 * a + 1];
    if (c === undefined || y > top || y < bottom) continue;
    turns.push(point(b).sub(point(a)).angleTo(point(c).sub(point(b))));
  }
  turns.sort((a, b) => a - b);
  return turns[Math.min(turns.length - 1, Math.floor(turns.length * quantile))];
}
