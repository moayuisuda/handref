import { Vector3 } from 'three';
import type { BodyShape } from '../torso/bodyShape';

/**
 * 衣服曲面的参数化（「坐标图」）：二维参数 (a, b) ↔ 曲面上的点。a 是绕轴的角度（弧度，周期 2π），b 是沿轴的长度（米）。
 * 版片的轮廓、缝线都先画在坐标图上（draft.ts），再映射成曲面上的点；版片的网格先在坐标图里粗剖、展平，再在展平的裁片上均匀地剖分（pattern.ts）。
 */
export interface Chart {
  /** 参数 (a, b) 处曲面上的点 */
  point(a: number, b: number, out: Vector3): Vector3;
  /** 曲面上（或附近）一点的参数，a 在 [-π, π) 或 [0, 2π) 中（调用方按连续性展开） */
  coords(p: Vector3): [number, number];
  /** 沿轴 b 处绕轴一圈的平均半径：a × 半径近似为曲面上的弧长，用于在参数平面里近似等距地剖分 */
  readonly radius: (b: number) => number;
}

/** 有符号距离场（内部为负） */
export type Field = (x: number, y: number, z: number) => number;

/**
 * 躯干的坐标图：从竖直轴（x = 0、z = TORSO_AXIS_Z）水平向外的射线与衣身外形的最外交点；
 * 高于 TORSO_TOP 的部分改从胸口上方的一点 (0, TORSO_TOP, TORSO_AXIS_Z) 斜向上发出射线，仰角 = (b − TORSO_TOP) / TORSO_TOP_RADIUS，
 * 这样肩上、颈根（水平射线擦过的地方）也有正常的参数，前片、后片、育克、领座都在这一张图上。
 * a = 0 为正前方，向人的左侧（+X）为正。
 */
export class TorsoChart implements Chart {
  readonly radius = tabulate((b) =>
    meanOverTurn((a) => {
      this.point(a, b, scratch3);
      return Math.hypot(scratch3.x, scratch3.z - TORSO_AXIS_Z);
    }),
  );

  constructor(readonly field: Field) {}

  point(a: number, b: number, out: Vector3): Vector3 {
    const elevation = b > TORSO_TOP ? (b - TORSO_TOP) / TORSO_TOP_RADIUS : 0;
    const oy = Math.min(b, TORSO_TOP);
    const c = Math.cos(elevation);
    const dx = Math.sin(a) * c, dy = Math.sin(elevation), dz = Math.cos(a) * c;
    const r = traceInward(this.field, 0, oy, TORSO_AXIS_Z, dx, dy, dz);
    return out.set(dx * r, oy + dy * r, TORSO_AXIS_Z + dz * r);
  }

  coords(p: Vector3): [number, number] {
    const a = Math.atan2(p.x, p.z - TORSO_AXIS_Z);
    if (p.y <= TORSO_TOP) return [a, p.y];
    const elevation = Math.atan2(p.y - TORSO_TOP, Math.hypot(p.x, p.z - TORSO_AXIS_Z));
    return [a, TORSO_TOP + elevation * TORSO_TOP_RADIUS];
  }
}

/** 躯干坐标图的竖直轴（z）、改用斜射线的高度与仰角对应的半径（米） */
export const TORSO_AXIS_Z = -0.01;
export const TORSO_TOP = 1.33;
export const TORSO_TOP_RADIUS = 0.17;
const RADIUS_SAMPLES = 48;

/** 袖子的外形：一圈袖窿上的点（沿袖子的坐标图）与从上臂到袖口的圆锥 */
export interface SleeveProfile {
  /** 袖窿一圈（曲面上的点，袖窿底在第一个） */
  armhole: readonly Vector3[];
  /** 上臂最粗处（离肩关节 BICEP_AT）的半径与袖口的半径（米） */
  bicep: number;
  end: number;
  /** 袖子到袖口（袖头的上沿）沿轴的长度：袖头另成一片，在这之外半径保持 end */
  length: number;
  /** 离它裹着的手臂（基本形的位掩码）至少这么远 */
  arm: number;
  gap: number;
}

/**
 * 袖子的坐标图：绕手臂轴（肩关节 → 肘或手腕）的放射面，a = ψ 绕轴的角度（0 在袖窿底，即袖底缝），b = t 沿轴离肩关节的距离。
 * 袖窿处（t = 袖窿在这一角度的 t）就是袖窿上的点；往下 BLEND 以内过渡到从上臂到袖口收细的圆锥，再往外是袖头的圆筒。
 * 途中若切进手臂（三角肌、肘部）就沿射线退到它外面 gap 处。袖窿的形状决定了袖山：袖窿顶在肩点、底在腋下，
 * 袖子的版片展平后自然是中间高两边低的袖山弧线。
 */
export class SleeveChart implements Chart {
  private readonly axis: Vector3;
  private readonly d0 = new Vector3();
  private readonly d1 = new Vector3();
  /** 袖窿按 ψ 从小到大：各点的 ψ、t、离轴的距离 */
  private readonly loop: { psi: Float64Array; t: Float64Array; r: Float64Array };
  readonly radius = tabulate((t) =>
    meanOverTurn((psi) => {
      const q = this.point(psi, Math.max(t, this.armholeAt(psi)[0]), scratch3).sub(this.shoulder);
      return q.addScaledVector(this.axis, -q.dot(this.axis)).length();
    }),
  );

  constructor(
    private readonly body: BodyShape,
    private readonly shoulder: Vector3,
    axisEnd: Vector3,
    private readonly profile: SleeveProfile,
  ) {
    this.axis = axisEnd.clone().sub(shoulder).normalize();
    const v = profile.armhole[0].clone().sub(shoulder);
    this.d0.copy(v).addScaledVector(this.axis, -v.dot(this.axis)).normalize();
    this.d1.crossVectors(this.axis, this.d0);
    const samples = profile.armhole
      .map((p) => {
        const q = p.clone().sub(shoulder);
        const t = q.dot(this.axis);
        const [psi] = this.coords(p);
        return { psi, t, r: q.addScaledVector(this.axis, -t).length() };
      })
      .sort((x, y) => x.psi - y.psi);
    this.loop = {
      psi: Float64Array.from(samples, (s) => s.psi),
      t: Float64Array.from(samples, (s) => s.t),
      r: Float64Array.from(samples, (s) => s.r),
    };
  }

  /** ψ 处袖窿离肩关节沿轴的距离与离轴的距离（相邻两个袖窿点之间线性插值，周期） */
  armholeAt(psi: number): [number, number] {
    const { psi: ps, t, r } = this.loop;
    const n = ps.length;
    const a = ((psi % TAU) + TAU) % TAU;
    let hi = 0;
    while (hi < n && ps[hi] < a) hi++;
    const lo = (hi + n - 1) % n;
    hi %= n;
    const span = (((ps[hi] - ps[lo]) % TAU) + TAU) % TAU || TAU;
    const w = ((((a - ps[lo]) % TAU) + TAU) % TAU) / span;
    return [t[lo] + (t[hi] - t[lo]) * w, r[lo] + (r[hi] - r[lo]) * w];
  }

  point(psi: number, t: number, out: Vector3): Vector3 {
    const [tA, rA] = this.armholeAt(psi);
    const dir = this.direction(psi, scratch);
    // 过渡段之外：圆锥（或袖头的圆筒）
    const w = smoothstep((t - tA) / BLEND);
    const free = rA + (this.coneRadius(t) - rA) * w;
    // 切进手臂、三角肌处退到它外面；袖窿本身在衣身的外形上，从那里起逐渐让开
    const r = Math.max(free, this.exit(t, dir) + this.profile.gap * smoothstep((t - tA) / GAP_BLEND));
    return out.copy(this.shoulder).addScaledVector(this.axis, t).addScaledVector(dir, r);
  }

  coords(p: Vector3): [number, number] {
    const q = scratch2.copy(p).sub(this.shoulder);
    const t = q.dot(this.axis);
    const psi = Math.atan2(q.dot(this.d1), q.dot(this.d0));
    return [psi < 0 ? psi + TAU : psi, t];
  }

  private direction(psi: number, out: Vector3): Vector3 {
    return out.copy(this.d0).multiplyScalar(Math.cos(psi)).addScaledVector(this.d1, Math.sin(psi));
  }

  /** 上臂最粗处以下线性收细到袖口；袖头（length 之外）是圆筒 */
  private coneRadius(t: number): number {
    const { bicep, end, length } = this.profile;
    const w = Math.min(Math.max((t - BICEP_AT) / (length - BICEP_AT), 0), 1);
    return bicep + (end - bicep) * w;
  }

  /** 从手臂轴沿 dir 向外，第一次离开手臂的距离（轴上不在手臂里时为 0） */
  private exit(t: number, dir: Vector3): number {
    const o = scratch4.copy(this.shoulder).addScaledVector(this.axis, t);
    const inside = (r: number) => this.body.distance(o.x + dir.x * r, o.y + dir.y * r, o.z + dir.z * r, this.profile.arm) < 0;
    if (!inside(0)) return 0;
    let r = 0;
    while (inside(r + EXIT_STEP)) r += EXIT_STEP;
    let lo = r, hi = r + EXIT_STEP;
    for (let k = 0; k < 12; k++) {
      const mid = (lo + hi) / 2;
      if (inside(mid)) lo = mid;
      else hi = mid;
    }
    return hi;
  }
}

/**
 * 裤腿的坐标图：绕腿轴（髋关节 → 脚踝，往上延伸到腰）的放射面，a 为绕轴的角度（0 为正前方，向人的右侧为正），b 为沿轴离髋关节的距离（腰在负的一端）。
 * 从轴上垂直于轴向外的射线与外形的最外交点。外形由调用方在人的中线处切开，所以横裆以上正好是半个骨盆
 */
export class LegChart implements Chart {
  private readonly axis: Vector3;
  private readonly d0: Vector3;
  private readonly d1: Vector3;
  readonly radius = tabulate((b) =>
    meanOverTurn((a) => {
      const q = this.point(a, b, scratch3).sub(this.hip);
      return q.addScaledVector(this.axis, -b).length();
    }),
  );

  constructor(
    readonly field: Field,
    private readonly hip: Vector3,
    ankle: Vector3,
  ) {
    this.axis = ankle.clone().sub(hip).normalize();
    this.d0 = new Vector3(0, 0, 1).addScaledVector(this.axis, -this.axis.z).normalize();
    this.d1 = new Vector3().crossVectors(this.axis, this.d0);
  }

  point(a: number, b: number, out: Vector3): Vector3 {
    const o = scratch.copy(this.hip).addScaledVector(this.axis, b);
    const d = scratch2.copy(this.d0).multiplyScalar(Math.cos(a)).addScaledVector(this.d1, Math.sin(a));
    return out.copy(d).multiplyScalar(traceInward(this.field, o.x, o.y, o.z, d.x, d.y, d.z)).add(o);
  }

  coords(p: Vector3): [number, number] {
    const q = scratch2.copy(p).sub(this.hip);
    return [Math.atan2(q.dot(this.d1), q.dot(this.d0)), q.dot(this.axis)];
  }
}

/** 袖窿到圆锥的过渡长度、上臂最粗处离肩关节的距离（米） */
const BLEND = 0.09;
/** 从袖窿起走这么远（米），袖子离手臂的间隙由无到足 */
const GAP_BLEND = 0.02;
export const BICEP_AT = 0.1;
const EXIT_STEP = 0.003;
const TAU = 2 * Math.PI;

const smoothstep = (x: number) => {
  const t = Math.min(Math.max(x, 0), 1);
  return t * t * (3 - 2 * t);
};

/**
 * 从 origin + dir·REACH 沿 −dir 向原点步进（球面追踪：每步走当前点的距离值，距离场是表面距离的下界，不会越过表面），
 * 返回最外一个交点离原点的距离。原点在外形里面，射线必有交点
 */
function traceInward(field: Field, ox: number, oy: number, oz: number, dx: number, dy: number, dz: number): number {
  let r = REACH;
  for (let k = 0; k < 200; k++) {
    const d = field(ox + dx * r, oy + dy * r, oz + dz * r);
    if (Math.abs(d) < 1e-6) return r;
    r -= d;
  }
  return r;
}

/** f 绕轴一圈的平均 */
function meanOverTurn(f: (a: number) => number): number {
  let sum = 0;
  for (let k = 0; k < RADIUS_SAMPLES; k++) sum += f((TAU * k) / RADIUS_SAMPLES);
  return sum / RADIUS_SAMPLES;
}

/** 把 f 按 1cm 间隔制表（用到时才算），中间线性插值 */
function tabulate(f: (x: number) => number): (x: number) => number {
  const table = new Map<number, number>();
  const entry = (k: number) => {
    let v = table.get(k);
    if (v === undefined) table.set(k, (v = f(k / 100)));
    return v;
  };
  return (x) => {
    const k = Math.floor(x * 100);
    return entry(k) + (entry(k + 1) - entry(k)) * (x * 100 - k);
  };
}

/** 射线的起点离原点的距离（米）：大于衣服离轴最远处 */
const REACH = 0.6;

const scratch = new Vector3();
const scratch2 = new Vector3();
const scratch3 = new Vector3();
const scratch4 = new Vector3();
