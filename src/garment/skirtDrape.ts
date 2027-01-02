import { MathUtils, Vector3 } from 'three';
import { BOARD, BOARD_FRONT, STOOL } from '../torso/stool';
import type { BodyShape } from '../torso/bodyShape';
import { JOINT_SIDE, PELVIS, type TorsoFrames } from '../torso/skeleton';

/** 版型的锥面坐标。折回去的布与外层共用同一条母线，用 lift 区分层次。 */
interface Ruling {
  waist: Vector3;
  radial: Vector3;
}
interface SkirtPoint extends Ruling {
  share: number;
  out: number;
  drop: number;
  lift: number;
}

/** 裙身相对纸样可伸长的比例。长程约束和重铺释放预拉伸共用这份余量。 */
export const SKIRT_STRETCH = 0.03;

interface PleatProfile {
  stack: number;
  hip: { out: number; drop: number };
  hem: { out: number; drop: number };
}

export interface Ring {
  readonly length: number;
  at(share: number, out: Vector3): Vector3;
  outward(share: number, out: Vector3): Vector3;
}

/** 绕腰均匀采样，同一方向的褶面和褶底必须一起翻转。 */
const SAMPLES = 96;
const STEP = 2 * Math.PI / SAMPLES;
/** 展开角绕腰平滑的半窗（采样点数）和与原锥面衔接的半宽（弧度）。 */
const WINDOW = 5;
const BLEND = 0.1;
/** 重铺时手把裙摆往外掀多远（腰围等效半径的倍数） */
const LIFT_STROKE = 1.5;
const ruling = (ring: Ring, share: number): Ruling => ({
  waist: ring.at(share, new Vector3()),
  radial: ring.outward(share, new Vector3()),
});

/** 将腿脚碰撞体变回腰头坐标。圆锥台由两端球支撑，椭球取横截面的较大半径。 */
function legBalls(bind: TorsoFrames, pose: TorsoFrames) {
  const inverse = pose.q[PELVIS].clone().invert();
  const balls: { center: Vector3; radius: number }[] = [];
  for (const { joint, shape } of pose.figure.primitives) {
    if (!JOINT_SIDE[joint]) continue;
    const add = (p: Vector3, radius: number) => {
      const center = p.clone().sub(pose.figure.rest[joint]).applyQuaternion(pose.q[joint]).add(pose.p[joint]);
      center.sub(pose.p[PELVIS]).applyQuaternion(inverse).add(bind.p[PELVIS]);
      balls.push({ center, radius });
    };
    if (shape.kind === 'cone') {
      add(shape.a, shape.r1);
      add(shape.b, shape.r2);
    } else add(shape.c, Math.max(shape.r.x, shape.r.z));
  }
  return balls;
}

/** 腰到胯、胯到裙摆是两段不同斜率的直线。球心到两条线的有向距离都足够时，
 * 腿脚已在裙内，不把胯部所需的张角继续延伸到裙摆。 */
function insidePleats({ hip, hem }: PleatProfile) {
  const segment = (x: number, y: number, dx: number, dy: number) => {
    const len = Math.hypot(dx, dy);
    return (along: number, down: number, radius: number) => (along - x) * dy - (down - y) * dx + radius * len <= 0;
  };
  const upper = segment(0, 0, hip.out, hip.drop);
  const lower = segment(hip.out, hip.drop, hem.out - hip.out, hem.drop - hip.drop);
  return (along: number, down: number, radius: number) => upper(along, down, radius) && lower(along, down, radius);
}

/** 从腰头往外看，求盖过腿脚、裙摆离开地面的最小张角。 */
function opening(samples: Ruling[], bind: TorsoFrames, pose: TorsoFrames, hem: number, cell: number, pleats?: PleatProfile) {
  const balls = legBalls(bind, pose);
  const origin = pose.p[PELVIS];
  const inverse = pose.q[PELVIS].clone().invert();
  const up = new Vector3(0, 1, 0).applyQuaternion(inverse);
  // 将板面四个圆角的球心投到腰头平面，再加圆角半径，与 onBoard 的圆角盒一致。
  // 直接使用水平矩形的对角线，会把骨盆倾角和尖角的误差带入裙摆张角。
  let edge = 0;
  if (pose.board) {
    const half = BOARD.width / 2 - BOARD.round;
    for (const x of [-half, half]) {
      for (const z of [BOARD.z - BOARD.depth / 2 + BOARD.round, BOARD_FRONT - BOARD.round]) {
        const corner = new Vector3(x, pose.stool - BOARD.round, z).sub(origin).applyQuaternion(inverse);
        edge = Math.max(edge, Math.hypot(corner.x, corner.z) + BOARD.round);
      }
    }
  }
  const inside = pleats && insidePleats(pleats);
  const supports = samples.map(({ waist, radial }) => {
    // 无障碍处沿用纸样自身的张角，不强行把整圈裙摆拉开。
    let angle = 0, reach = 0;
    for (const { center, radius } of balls) {
      const along = radial.dot(center) - radial.dot(waist);
      reach = Math.max(reach, along + radius + cell);
      // 深屈髋时腿根可能紧贴裙腰。限制切点的仰角，避免把裙子翻到腰头内侧。
      const down = Math.max(0.055, waist.y - center.y);
      if (inside?.(along, down, radius + cell)) continue;
      const tangent = Math.atan2(along, down) + Math.asin(Math.min(1, (radius + cell) / Math.hypot(along, down)));
      angle = Math.max(angle, Math.min(1.86, tangent));
    }
    const tilt = up.dot(radial);
    const height = origin.y + up.dot(waist) - up.dot(bind.p[PELVIS]) - cell;
    // 骨盆倾斜时，每条母线和重力的夹角不同。预留一格高度给裙摆下落。
    const vertical = Math.hypot(up.y, tilt);
    const lean = Math.atan2(tilt, up.y);
    if (height < hem * vertical) {
      angle = Math.max(angle, Math.acos(height / (hem * vertical)) - lean);
    }
    if (pose.board) {
      const reachToEdge = edge - (radial.dot(waist) - radial.dot(bind.p[PELVIS])) + cell;
      reach = Math.max(reach, reachToEdge);
      const down = height - pose.stool;
      // 局部径向走 reachToEdge、沿腰轴下落 drop 时，世界垂距为 drop * up.y - reachToEdge * tilt。
      angle = Math.max(angle, Math.atan2(reachToEdge * up.y, down + reachToEdge * tilt));
    }
    return { angle, reach };
  });
  // 向两侧扩散膝盖撑出的高度，限制相邻母线的角差，避免细长三角形刺穿同一褶的另一层。
  const spread = supports.map((_, i) => {
    let peak = 0;
    for (let j = 0; j < SAMPLES; j++) {
      const gap = Math.abs(i - j);
      peak = Math.max(peak, supports[j].angle - 0.72 * STEP * Math.min(gap, SAMPLES - gap));
    }
    return peak;
  });
  const result = spread.map((_, i) => {
    let sum = 0;
    for (let k = -WINDOW; k <= WINDOW; k++) sum += spread[(i + k + SAMPLES) % SAMPLES];
    return { angle: sum / (2 * WINDOW + 1), reach: supports[i].reach };
  });
  return { supports: result, up };
}

/** 屈髋很深时，大腿会顶到原来固定的腰头。量出容纳第一排褶子所缺的空间，
 * 铺开时先把这一段腰头和裙身一起抬高，随后腰头回到固定位置。 */
function waistSupport(samples: Ruling[], bind: TorsoFrames, body: BodyShape, cell: number) {
  const { pose, parts: { limb } } = body;
  const pressure: { at: Vector3; lift: number }[] = [];
  const p = new Vector3();
  for (const { waist, radial } of samples) {
    p.copy(waist).addScaledVector(radial, cell).sub(bind.p[PELVIS]).applyQuaternion(pose.q[PELVIS]).add(pose.p[PELVIS]);
    const gap = body.distance(p.x, p.y, p.z, limb.left | limb.right);
    if (gap < cell) pressure.push({ at: waist, lift: cell - gap });
  }
  return (x: number, z: number) => {
    let lift = 0;
    for (const point of pressure) {
      const d = Math.hypot(point.at.x - x, point.at.z - z);
      lift = Math.max(lift, point.lift * (1 - MathUtils.smoothstep(d, 0, 0.2)));
    }
    return lift;
  };
}

/** 随纸样保存母线坐标。重铺只重排顶点，版型、折痕和求解约束均不变。 */
export class SkirtDrape {
  private readonly samples: Ruling[];
  private readonly points: SkirtPoint[] = [];

  private readonly pivot: number;

  constructor(private readonly ring: Ring, private readonly hem: number, private readonly pleats?: PleatProfile) {
    this.pivot = pleats?.stack ?? 0;
    this.samples = Array.from({ length: SAMPLES }, (_, i) => ruling(ring, i / SAMPLES));
  }

  get waistLength(): number {
    return this.ring.length;
  }

  /** 绕腰走到 share、沿母线往外 out 往下 drop、离里层 lift 处的位置 */
  locate(share: number, { out, drop }: { out: number; drop: number }, lift: number): Vector3 {
    const { waist, radial } = ruling(this.ring, share);
    const p = waist.addScaledVector(radial, out + lift);
    p.y -= drop;
    return p;
  }

  point(vertex: number, share: number, { out, drop }: { out: number; drop: number }, lift: number): Vector3 {
    this.points[vertex] = { ...ruling(this.ring, share), share, out, drop, lift };
    return this.locate(share, { out, drop }, lift);
  }

  /** 把当前裙摆绕腰缝向外、向上掀。沿每条母线取当前力臂，垂下的部分向外，
   * 已铺在腿上的部分向上。只给初速度，不指定释放位置，也不把翻起的布拉回去。 */
  lift(bind: TorsoFrames, pose: TorsoFrames, x: Float32Array, pinned: Uint8Array, velocity: Float32Array, speed: number): number {
    const root = new Vector3(), arm = new Vector3(), outward = new Vector3();
    this.points.forEach(({ waist, radial }, v) => {
      if (pinned[v]) return;
      root.copy(waist).sub(bind.p[PELVIS]).applyQuaternion(pose.q[PELVIS]).add(pose.p[PELVIS]);
      arm.fromArray(x, 3 * v).sub(root);
      outward.copy(radial).applyQuaternion(pose.q[PELVIS]).setY(0).normalize();
      const rise = Math.max(0, outward.dot(arm));
      outward.multiplyScalar(Math.max(0, -arm.y)).setY(rise).multiplyScalar(speed / this.hem).toArray(velocity, 3 * v);
    });
    // 手向外掀 LIFT_STROKE 个腰围等效半径。长短裙的行程相同，实际张角由布长与接触决定。
    return LIFT_STROKE * this.waistLength / (2 * Math.PI * speed);
  }

  place(bind: TorsoFrames, body: BodyShape, positions: Float32Array, pinned: Uint8Array, cell: number): void {
    const { pose } = body;
    const liftWaist = waistSupport(this.samples, bind, body, cell + this.pivot);
    const { supports, up } = opening(this.samples, bind, pose, this.hem, cell, this.pleats);
    const radius = this.ring.length / (2 * Math.PI);
    const p = new Vector3();
    for (let v = 0; v < pinned.length; v++) {
      const o = 3 * v;
      if (pinned[v]) p.fromArray(positions, o);
      else {
        const { waist, radial, share, out, drop, lift } = this.points[v];
        const at = share * SAMPLES, i = Math.floor(at);
        const a = supports[i % SAMPLES], b = supports[(i + 1) % SAMPLES];
        const angle = MathUtils.lerp(a.angle, b.angle, at - i);
        const reach = MathUtils.lerp(a.reach, b.reach, at - i);
        const diff = angle - Math.atan2(out, drop);
        // 原版型与被腿顶起的区域平滑衔接，不能在褶底折出一道硬棱。
        const delta = Math.abs(diff) < BLEND ? (diff + BLEND) ** 2 / (4 * BLEND) : Math.max(0, diff);
        // 圆裙保持每圈半径。百褶裙有折入的布量，固定半径会把长褶压扁，
        // 先按等面积圆台求近似初值 scale × (2R + scale × span) = 2R + out，再解实际布面约束。
        const sin = Math.sin(delta), cos = Math.cos(delta);
        const span = out * cos + drop * sin;
        const scale = this.pleats
          ? (2 * radius + out) / (radius + Math.sqrt(radius ** 2 + span * (2 * radius + out)))
          : out / span;
        // 百褶裙绕过坐板和腿脚后，剩下的母线转向下方，避免继续横向拉长褶底。
        // 越过支撑点的部分保持长度，沿世界竖直方向下垂，不能随骨盆倾斜。
        const excess = this.pleats && pose.board ? Math.max(0, span * scale - reach) : 0;
        // 绕腰头外缘转动，褶底和褶面仍保持原有的间距。
        p.copy(waist).addScaledVector(radial, span * scale - excess + this.pivot + (lift - this.pivot) * cos);
        const tail = excess > 0 ? excess / span : 0;
        p.y += (lift - this.pivot) * sin + (out * sin - drop * cos) * (scale - tail);
        if (tail > 0) p.addScaledVector(up, -tail * Math.hypot(out, drop));
      }
      // 腰头本身直接用版型位置，裙身按缝合处一起移动。
      const root = this.points[v]?.waist ?? p;
      const rise = liftWaist(root.x, root.z);
      p.y += rise;
      p.sub(bind.p[PELVIS]).applyQuaternion(pose.q[PELVIS]).add(pose.p[PELVIS]).toArray(positions, o);
    }
  }

  /** 凳前先顺下向后张开的裙摆。按纸样母线收拢，同一条褶的每层平移相同距离，保留层间隙。 */
  gather(start: TorsoFrames, x: Float32Array): void {
    const room = start.p[PELVIS].z - BOARD_FRONT - STOOL.round;
    this.points.forEach(({ waist, radial, out, drop }, v) => {
      const excess = -radial.z * (out + this.pivot) - waist.z - room;
      if (excess <= 0) return;
      const back = -radial.z * out;
      x[3 * v + 2] += excess;
      x[3 * v + 1] -= Math.sqrt(drop * drop + excess * (2 * back - excess)) - drop;
    });
  }
}

/** 入座时沿大腿后侧把裙摆向膝窝顺拢。用有阻尼的推力，臀部坐实前松手，避免钉住布料。 */
export function smoothSkirt({ p, figure }: TorsoFrames, { positions: x, velocity, push }: {
  positions: Float32Array; velocity: Float32Array; push: Float32Array;
}): void {
  const release = MathUtils.smoothstep(p[PELVIS].z - figure.rest[PELVIS].z, 0, STOOL.round);
  const edge = Math.max(BOARD_FRONT + 2 * STOOL.round, p[PELVIS].z + STOOL.radius);
  for (let o = 0; o < x.length; o += 3) {
    const gap = edge - x[o + 2];
    const drop = p[PELVIS].y - x[o + 1];
    if (gap <= 0 || drop < 0.12 || drop > 0.35) continue;
    const across = 1 - MathUtils.smoothstep(Math.abs(x[o]), 0.12, 0.22);
    const below = MathUtils.smoothstep(drop, 0.12, 0.205);
    // 只在手掌接触的范围发力，长裙下半段由重力和布面张力带动。
    const limit = MathUtils.lerp(280, 0, MathUtils.smoothstep(drop, 0.27, 0.35));
    const pressure = MathUtils.clamp(2400 * gap - 75 * velocity[o + 2], 0, limit);
    push[o + 2] += release * across * below * pressure;
  }
}
