import { Box3, MathUtils, Vector3 } from 'three';
import type { Cut } from '../math/clip';
import { angleBetween } from '../math/rotation';
import { roundCone, smoothUnion } from '../math/sdf';
import type { HandSide } from '../hand/skeleton';
import { HIP_CUT, perFigure, type Cone, type Ellipsoid, type Figure, type Primitive } from './figures';
import { JOINT_SIDE, LEG_JOINTS, SIDES, TORSO_JOINT_COUNT, limbName, baseName, copyFrames, createFrames, torsoJoint, type LimbJoint, type TorsoFrames } from './skeleton';
import { MAX_PARTS, PART, common, firstPart, meets, without, type PartSet } from './partSet';

/**
 * 人台的形体：由体型的数据（figures.ts）得到距离场。人台网格、衣服的版型（在人台外加放松量）、布料模拟的碰撞都由这一个距离场得到。
 *
 * 形体由若干基本形平滑合并而成：躯干是几个椭球（骨盆、腰、胸廓、胸部），肩、颈、手臂是圆锥台。
 * 每个基本形刚性跟随一根骨骼，写在静止姿态的人体空间中（figures.ts）；任意姿态下的距离场 =
 * 各基本形按所在骨骼的位姿变换后平滑合并——关节处的过渡随姿态自然变化，不需要蒙皮。
 * 人台的平切只切所属的基本形（颈、大腿根、肋骨），举过头顶的手臂、垂到胯下的手不受影响。
 *
 * 肘弯得深时，上臂与前臂在肘窝里互相重叠，膝窝同理。皮肉互相压平（pressedDistance），布分别碰到两侧（见 Fold）：
 * 夹不夹得住、拽不拽得出来，都由两侧的接触和摩擦决定。
 * 前臂贴着躯干、另一条手臂时（叉腰），两条腿贴着时，在两者正中间让出同样宽的一条缝（见 Press）。
 */

/** 一根骨骼上的形体（静止姿态的人体空间）：平切之前的距离场、包围盒与平切 */
interface JointShape {
  distance(x: number, y: number, z: number): number;
  bounds: Box3;
  cut: Cut | null;
}

/**
 * 一根骨骼上各基本形平滑合并的形体；骨骼上没有基本形时为 null。一根骨骼至多有一个切面，同一骨骼上的其他基本形都在它的里侧。
 * 各骨骼的形体刚性跟随骨骼，它们的并集总在整个人台（各骨骼之间也平滑合并）的里面或表面上：平滑合并只会让形体向外长
 */
export function jointShape({ primitives }: Figure, joint: number): JointShape | null {
  const parts = primitives.filter((p) => p.joint === joint);
  if (parts.length === 0) return null;
  const bounds = new Box3();
  for (const p of parts) bounds.union(new Box3().setFromCenterAndSize(p.center, new Vector3().setScalar(2 * p.radius)));
  return {
    distance(x, y, z) {
      let d = Infinity;
      for (const p of parts) {
        const pd = shapeDistance(p.shape, x, y, z);
        d = d === Infinity ? pd : smoothUnion(d, pd, p.blend);
      }
      return d;
    },
    bounds,
    cut: parts.find((p) => p.cut)?.cut ?? null,
  };
}

/** 手臂（上臂、前臂的圆锥台与手；三角肌属于肩）、腿与脚：上衣的版型只在躯干外加放松量，袖子另按成衣尺寸给出 */
const isLimb = ({ joint, shape }: Primitive) => {
  const name = baseName(joint);
  return name === 'elbow' || name === 'wrist' || (LEG_JOINTS as readonly string[]).includes(name) || (name === 'shoulder' && shape.kind === 'cone');
};

/** 一种体型的各部位 */
export interface BodyParts {
  all: PartSet;
  /** 躯干与肩（不含手臂、腿） */
  trunk: PartSet;
  /** 躯干去掉三角肌：不随手臂转动的部分 */
  core: PartSet;
  /** 各侧的肢体（limbJoints）：上臂、前臂，或腿 */
  limb: Record<HandSide, PartSet>;
  /** 各侧整条手臂，连同三角肌：袖子裹着的部分。没有手臂的人台为空 */
  arm: Record<HandSide, PartSet>;
  presses: readonly Press[];
  /** 能弯到两段相对的关节：手肘、膝盖 */
  joints: readonly Joint[];
}

/** 肢体从根到末端的三个关节：弯曲处是中间一个 */
type Chain = [root: number, bend: number, end: number];
const chain = (names: readonly [LimbJoint, LimbJoint, LimbJoint], side: HandSide) => names.map((name) => torsoJoint(limbName(name, side))) as Chain;
const armJoints = (side: HandSide) => chain(['shoulder', 'elbow', 'wrist'], side);
const legJoints = (side: HandSide) => chain(['hip', 'knee', 'ankle'], side);
/** 这个人台从躯干伸出去的肢体：有手臂的为手臂，否则为腿 */
export const limbJoints = ({ arms }: Figure, side: HandSide): Chain => (arms ? armJoints(side) : legJoints(side));

/** 满足 match 的基本形 */
export const partsOf = ({ primitives }: Figure, match: (p: Primitive) => boolean): PartSet => primitives.reduce((set, p, i) => (match(p) ? set + PART[i] : set), 0);

export const bodyParts = perFigure((figure): BodyParts => {
  if (figure.primitives.length > MAX_PARTS) throw new Error('人台的基本形太多');
  const all = partsOf(figure, () => true), trunk = partsOf(figure, (p) => !isLimb(p));
  const arm = (side: HandSide) => {
    return figure.arms ? partsOf(figure, (p) => (armJoints(side) as number[]).includes(p.joint)) : 0;
  };
  const leg = (side: HandSide) => partsOf(figure, (p) => (legJoints(side) as number[]).includes(p.joint));
  const presses: Press[] = figure.arms
    ? SIDES.map((side) => {
        const [, elbow, wrist] = armJoints(side);
        return { one: partsOf(figure, (p) => p.joint === elbow || p.joint === wrist), other: without(all, arm(side)), joined: 0 };
      })
    : [];
  if (figure.grounded) presses.push({ one: leg('right'), other: leg('left'), joined: trunk });
  // 腿完全折起时，脚跟贴着臀：脚算小腿一侧，骨盆（above）算大腿一侧
  const bent = ([root, bend, end]: Chain, above: PartSet = 0): Joint => ({
    root,
    bend,
    end,
    proximal: above + partsOf(figure, (p) => p.joint === root && p.shape.kind === 'cone'),
    distal: partsOf(figure, (p) => (p.joint === bend && p.shape.kind === 'cone') || (above > 0 && p.joint === end)),
  });
  const limb = (side: HandSide) => partsOf(figure, (p) => isLimb(p) && limbJoints(figure, side).includes(p.joint));
  return {
    limb: { left: limb('left'), right: limb('right') },
    arm: { left: arm('left'), right: arm('right') },
    all,
    trunk,
    core: partsOf(figure, (p) => JOINT_SIDE[p.joint] === null),
    presses,
    joints: SIDES.flatMap((side) => [...(figure.arms ? [bent(armJoints(side))] : []), ...(figure.grounded ? [bent(legJoints(side), trunk)] : [])]),
  };
});

/** 人台给穿在上面的布让出的地方，由那件衣服决定。求解器与显示的人台共用 */
export interface ClothRoom {
  /** 共用根部但被布分别包裹的肢体。 */
  wrapped?: PartSet;
  /** 身体两部分挤到一起时，每一侧给夹在中间的布最多让出多宽（米）；0 为不让 */
  crevice: number;
  /** 膝、小腿、脚背贴地时离地留出的高度（米），压在下面的布都要放得下 */
  underfoot: number;
}
const NO_ROOM: ClothRoom = { crevice: 0, underfoot: 0 };

/**
 * 弯起的手肘、膝盖：上臂和前臂（大腿和小腿）相对的一侧，两段各是各的形体，布分别碰到它们。
 * 两段的皮肉贴到一起时互相压平，见 pressedDistance
 */
interface Joint {
  root: number;
  bend: number;
  end: number;
  /** 关节两侧的碰撞体 */
  proximal: PartSet;
  distal: PartSet;
}
export interface Fold extends Joint {
  /** 当前姿态下：关节的位置、两段夹角的平分方向；弯到两段相对（超过直角）时 closed 为真 */
  at: Vector3;
  into: Vector3;
  /** 分别指向关节两端的单位向量。 */
  upper: Vector3;
  fore: Vector3;
  closed: boolean;
}

/**
 * 可能互相贴上的两部分：前臂连同手与躯干、另一条手臂（同侧的上臂由 Fold 处理），两条腿。
 * joined：两部分都长在它上面（骨盆），缝到那里为止
 */
interface Press {
  one: PartSet;
  other: PartSet;
  joined: PartSet;
}

const conesOn = ({ primitives }: Figure, joints: readonly number[]) =>
  primitives.flatMap(({ joint, shape }): { joint: number; shape: Cone }[] => (shape.kind === 'cone' && joints.includes(joint) ? [{ joint, shape }] : []));
/** 两侧手臂上的圆台：上臂、前臂与手指。没有手臂的人台为空 */
export const armCones = perFigure((figure) => (figure.arms ? conesOn(figure, SIDES.flatMap(armJoints)) : []));
const legCones = perFigure((figure) => (figure.grounded ? conesOn(figure, SIDES.flatMap(legJoints)) : []));
/** 布面不能被它们穿过的圆台：手臂和腿 */
export const limbCones = perFigure((figure) => [...armCones(figure), ...legCones(figure)]);

/** 形体上的平切。上半身人台的胯只在显示时平切：真人那里连着大腿，碰撞用的形体留着圆头，否则长过胯的衣摆荡进切口下面，会被硬边钩住 */
export const solidCut = ({ cut }: Primitive): Cut | null | undefined => (cut === HIP_CUT ? null : cut);

/** 各基本形（连同它的平切）的距离（静止姿态的人体空间中的点） */
function primitiveDistance(p: Primitive, x: number, y: number, z: number): number {
  const d = shapeDistance(p.shape, x, y, z), cut = solidCut(p);
  if (!cut) return d;
  const { point, normal } = cut;
  return Math.max(d, (x - point.x) * normal.x + (y - point.y) * normal.y + (z - point.z) * normal.z);
}

function shapeDistance(s: Ellipsoid | Cone, x: number, y: number, z: number): number {
  if (s.kind === 'cone') return roundCone(x, y, z, s.a, s.b, s.r1, s.r2);
  // 椭球的距离近似（Inigo Quilez）：在表面附近准确，远处偏小，作为距离场的下界是安全的
  const px = (x - s.c.x) / s.r.x, py = (y - s.c.y) / s.r.y, pz = (z - s.c.z) / s.r.z;
  const qx = px / s.r.x, qy = py / s.r.y, qz = pz / s.r.z;
  // Math.hypot 比直接开方慢一个数量级，这里每帧要算几十万次
  const k0 = Math.sqrt(px * px + py * py + pz * pz);
  const k1 = Math.sqrt(qx * qx + qy * qy + qz * qz);
  const distance = k1 > 0 ? (k0 * (k0 - 1)) / k1 : -Math.min(s.r.x, s.r.y, s.r.z);
  if (distance <= 0) return distance;
  // 扁椭球（如前掌）的远场近似会严重低估距离。包围盒也是距离下界，
  // 取两者中更紧的一个，避免脚踝经过另一只脚上方时被提前挡住。
  const dx = Math.max(0, Math.abs(x - s.c.x) - s.r.x);
  const dy = Math.max(0, Math.abs(y - s.c.y) - s.r.y);
  const dz = Math.max(0, Math.abs(z - s.c.z) - s.r.z);
  return Math.max(distance, Math.sqrt(dx * dx + dy * dy + dz * dz));
}

/**
 * 某一姿态下的人台距离场。setPose 之后，distance 给出人体空间中任一点到人台表面的有符号距离（内部为负）。
 * 每根骨骼存一个把当前姿态的点变换回静止姿态的刚体变换，各基本形在静止姿态中求值。
 */
export class BodyShape {
  /** 每根骨骼 12 个数：3×3 旋转（行优先）与平移，rest = M·p + t */
  readonly toRest = new Float64Array(TORSO_JOINT_COUNT * 12);
  /** 当前的骨骼位姿；setPose 之前为 null */
  private posed: TorsoFrames | null = null;
  /** 上一次 setPose 的位姿；第一次与当前相同，当作没有移动 */
  private readonly before: TorsoFrames;
  /** 各基本形的世界球心 xyz 和扩大到当前搜索范围后的半径平方。 */
  private readonly spheres: Float64Array;
  private sphereReach = -1;
  /** 各基本形上的点在这一次 setPose 中移动距离的上界（米）；第一次为无穷大 */
  readonly motion: Float64Array;
  readonly folds: readonly Fold[];
  /** 各部位，供 distance 等只算其中一部分 */
  readonly parts: BodyParts;

  constructor(private readonly figure: Figure, readonly room = NO_ROOM) {
    this.parts = bodyParts(figure);
    this.folds = this.parts.joints.map((joint) => {
      // 包在同一层布里的各个体积随骨骼一起受压。若只分出圆台，肌肉椭球会被误算到对面。
      const distal = meets(joint.distal, room.wrapped ?? 0)
        ? joint.distal + partsOf(figure, (p) => p.joint === joint.bend && p.shape.kind !== 'cone')
        : joint.distal;
      return { ...joint, distal, at: new Vector3(), into: new Vector3(), upper: new Vector3(), fore: new Vector3(), closed: false };
    });
    this.spheres = new Float64Array(figure.primitives.length * 4);
    this.motion = new Float64Array(figure.primitives.length).fill(Infinity);
    this.before = createFrames(figure);
  }

  setPose(frames: TorsoFrames): this {
    const { figure: { primitives, rest: joints }, posed } = this;
    if (posed) primitives.forEach((p, i) => (this.motion[i] = this.travel(p, posed, frames)));
    copyFrames(posed ?? frames, this.before);
    this.posed = copyFrames(frames, posed ?? createFrames(this.figure));
    for (let j = 0; j < TORSO_JOINT_COUNT; j++) {
      // 骨骼的位姿：p_world = R (p_rest - rest_j) + P_j，逆变换 p_rest = Rᵀ (p_world - P_j) + rest_j
      const { x, y, z, w } = frames.q[j];
      const m = [
        1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
        2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
        2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
      ];
      const P = frames.p[j], rest = joints[j];
      const o = j * 12;
      for (let r = 0; r < 3; r++) {
        this.toRest[o + r * 3] = m[r * 3];
        this.toRest[o + r * 3 + 1] = m[r * 3 + 1];
        this.toRest[o + r * 3 + 2] = m[r * 3 + 2];
        this.toRest[o + 9 + r] = rest.getComponent(r) - (m[r * 3] * P.x + m[r * 3 + 1] * P.y + m[r * 3 + 2] * P.z);
      }
    }
    primitives.forEach((p, i) => toWorld(this.figure, frames, p.joint, p.center, center).toArray(this.spheres, i * 4));
    for (const fold of this.folds) bendFold(fold, frames);
    return this;
  }

  /** 当前的骨骼位姿 */
  get pose(): TorsoFrames {
    if (!this.posed) throw new Error('BodyShape 还没有设置姿态');
    return this.posed;
  }

  /** 上一次 setPose 的位姿：人台这一帧从那里走到 pose */
  get last(): TorsoFrames {
    return this.before;
  }

  /**
   * 从 from（默认当前姿态）换到 frames，人台上的点大约移动多远（米），用来定换姿势的快慢。
   * 有意估得比 travel 宽松，给布留出滑开的时间。腿折起时关节与脚尖会朝相反方向走，所以下身按包围球心计算
   */
  travelTo(frames: TorsoFrames, from = this.pose): number {
    const { figure } = this;
    return figure.primitives.reduce((max, { joint, center: at, radius }) => {
      const turn = angleBetween(from.q[joint], frames.q[joint]);
      if (!figure.grounded) return Math.max(max, frames.p[joint].distanceTo(from.p[joint]) + turn * (at.distanceTo(figure.rest[joint]) + radius));
      return Math.max(max, toWorld(figure, frames, joint, at, center).distanceTo(toWorld(figure, from, joint, at, facing)) + turn * radius);
    }, 0);
  }

  /**
   * 跪着时，显示网格的膝盖和小腿抬起一点，给垫在下面的布让出地方，否则皮肉会从布里顶出来。脚常露在外面，保持原来的形状。
   */
  makeRoomUnderShins(rest: ArrayLike<number>, posed: Float32Array): void {
    if (!this.figure.grounded) return;
    for (const side of SIDES) {
      const [, bend, end] = legJoints(side), knee = this.figure.rest[bend], length = knee.distanceTo(this.figure.rest[end]);
      for (let i = 0; i < posed.length; i += 3) {
        if (rest[i] * knee.x < 0) continue;
        const covered = 1 - MathUtils.smoothstep((knee.y - rest[i + 1]) / length, 0.8, 1);
        posed[i + 1] += Math.max(this.room.underfoot + INSET - posed[i + 1], 0) * covered;
      }
    }
  }

  /** 蒙皮不会压扁相贴的软组织。让关节两侧的皮肤遵守与布料相同的接触面。
   * 两面已经重叠时不能按最近距离分侧，否则会把皮肤推向对面的肢体。 */
  pressSkin(posed: Float32Array, weights: readonly { side: Float32Array }[], mobility: Float32Array | undefined): void {
    const { wrapped, crevice } = this.room;
    if (!wrapped || !mobility || !this.folds.some((fold) => fold.closed && meets(fold.distal, wrapped))) return;
    for (let i = 0; i < posed.length; i += 3) {
      const x = posed[i], y = posed[i + 1], z = posed[i + 2];
      const mask = this.nearby(x, y, z, 0);
      const fold = this.foldAt(x, y, z, mask);
      if (!fold || !meets(fold.distal, wrapped)) continue;
      const weight = weights[this.folds.indexOf(fold)].side[i / 3];
      if (!weight) continue;
      const distal = weight > 0;
      const [one, other] = this.sides(fold, mask);
      const own = distal ? other : one, opposite = distal ? one : other;
      // 两层布占据中面两侧的间隙，即使裸露的皮肤还没碰到，也可能已隔着布受压。
      if (layerDistance(own, opposite, crevice) <= Math.max(own, -INSET)) continue;

      // 两段骨骼互相挤压时沿夹角平分面的法线分开。折内的距离场很扁，直接按距离值移动会留在缝中。
      const axis = distal ? fold.fore : fold.upper;
      slope.subVectors(axis, distal ? fold.upper : fold.fore).normalize();
      // 最多退到自身骨轴所在的平面，避免在关节根部越过骨骼。二分只保留满足间隙的最小位移。
      const radial = facing.set(x, y, z).sub(fold.at);
      radial.addScaledVector(axis, -radial.dot(axis));
      let lo = 0, hi = -radial.dot(slope);
      if (hi <= 0) continue;
      while (hi - lo > INSET / 4) {
        const mid = (lo + hi) / 2;
        this.measure(x + mid * slope.x, y + mid * slope.y, z + mid * slope.z, mask);
        const [a, b] = this.sides(fold, mask);
        const gap = distal ? layerDistance(b, a, crevice) : layerDistance(a, b, crevice);
        if (gap > -INSET) lo = mid;
        else hi = mid;
      }
      hi *= Math.abs(weight) * mobility[i / 3];
      posed[i] += slope.x * hi;
      posed[i + 1] += slope.y * hi;
      posed[i + 2] += slope.z * hi;
      // 受压的皮肤已经服从两层布之间的接触约束，后续贴合不能再把它向外撑回去。
      mobility[i / 3] = 0;
    }
  }

  /**
   * 把显示网格贴到碰撞体的表面：碰撞体拟合时宁大勿小，关节处又平滑合并着鼓起，显示的表面陷在里面几毫米到一厘米多，
   * 衣服透明时看着就没挨着身体。各点沿距离场的梯度移到表面下 INSET 处，不顶到布，法线随之改为表面的法线：
   * 网格由几块拼成时，接缝两侧落在同一个表面上，朝向也一致。snug 为各点贴合的程度（0～1）。
   * pieced：网格由互相插着的几块拼成（上半身），否则是一张连着的皮肤。
   * 只处理 loose 中的顶点，返回这次移动了的：没有移动的已经贴着，再走一步时不必重算
   */
  fitSkin(posed: Float32Array, normals: Float32Array, snug: ArrayLike<number>, pieced: boolean, loose: ArrayLike<number>, mobility?: Float32Array): number[] {
    const moved: number[] = [];
    for (let k = 0; k < loose.length; k++) {
      const v = loose[k], i = v * 3;
      const x = posed[i], y = posed[i + 1], z = posed[i + 2];
      const mask = this.nearby(x, y, z, 0);
      const depth = mask ? -this.combine(x, y, z, mask) : 0;
      if (depth <= INSET || depth >= 1.5 * HIDDEN) continue;
      this.gradient(x, y, z, mask, slope);
      const steep = slope.length();
      facing.fromArray(normals, i);
      // 接缝处平滑合并填满的地方，表面与原来的面朝向不同。拼成的几块都要移到那个面上，只在梯度消失、没有该去的表面时不动；
      // 连着的皮肤上那是腋下、并拢的两腿，两面相对着，朝向差得多的不动，免得都往中间挤、互相穿过
      const agree = pieced ? MathUtils.smoothstep(steep, 0.3, 0.7) : MathUtils.smoothstep(facing.dot(slope), 0.6, 0.95);
      // 藏在身体里面的面不该露出来
      const share = snug[v] * (mobility ? mobility[v] : 1) * agree * (1 - MathUtils.smoothstep(depth, HIDDEN, 1.5 * HIDDEN));
      if (share === 0) continue;
      const move = (share * (depth - INSET)) / (steep * steep);
      facing.lerp(slope.divideScalar(steep), share).normalize().toArray(normals, i);
      posed[i] += slope.x * steep * move;
      posed[i + 1] += slope.y * steep * move;
      posed[i + 2] += slope.z * steep * move;
      moved.push(v);
    }
    return moved;
  }

  /**
   * 手臂、腿的圆台（limbCones）在这一次 setPose 前后的位置与半径，每个 16 个数：前两端、后两端，各为球心与半径。
   * 弯起后皮肉给夹着的布让了位，半径相应减小：布点停在凹处，按原来的粗细推会和它们相争
   */
  sweptLimbs(): Float32Array<ArrayBuffer> {
    const { figure, folds, room, last, pose } = this, limbs = limbCones(figure);
    const out = new Float32Array(limbs.length * 16);
    limbs.forEach(({ joint, shape: { a, b, r1, r2 } }, i) => {
      const bent = folds.find(({ root, bend, end }) => [root, bend, end].includes(joint))!;
      const give = bent.closed ? room.crevice : 0;
      const write = (frames: TorsoFrames, end: Vector3, radius: number, o: number) => {
        toWorld(figure, frames, joint, end, center).toArray(out, o);
        out[o + 3] = radius - give;
      };
      [last, pose].forEach((frames, k) => {
        write(frames, a, r1, i * 16 + k * 8);
        write(frames, b, r2, i * 16 + k * 8 + 4);
      });
    });
    return out;
  }

  /**
   * 离一点 reach 以内的基本形：碰撞时每帧先筛一次，子步中只计算这几个。
   * 距离超过 reach + blend 的基本形对 reach 以内的距离没有影响
   */
  private nearby(x: number, y: number, z: number, reach: number): PartSet {
    const { primitives } = this.figure;
    let mask: PartSet = 0;
    const c = this.spheres;
    // 同一批细分顶点的查找范围相同。转动骨骼只改变球心，不改变半径。
    if (reach !== this.sphereReach) {
      this.sphereReach = reach;
      for (let i = 0; i < primitives.length; i++) {
        const p = primitives[i], far = p.radius + reach + p.blend;
        c[4 * i + 3] = far * far;
      }
    }
    for (let i = 0, o = 0; i < primitives.length; i++, o += 4) {
      // 粗筛：离包围球超过 reach + blend 的基本形，到它的距离只会更远
      const dx = x - c[o], dy = y - c[o + 1], dz = z - c[o + 2];
      if (dx * dx + dy * dy + dz * dz > c[o + 3]) continue;
      const p = primitives[i], limit = reach + p.blend;
      this.restPoint(p.joint, x, y, z, rest);
      // 椭球距离已取包围盒距离作下界。任一轴超出范围就无需求完整距离。
      if (p.shape.kind !== 'cone') {
        const { c, r } = p.shape;
        if (Math.abs(rest.x - c.x) - r.x > limit || Math.abs(rest.y - c.y) - r.y > limit || Math.abs(rest.z - c.z) - r.z > limit) continue;
      }
      const d = primitiveDistance(p, rest.x, rest.y, rest.z);
      if (d <= limit) {
        mask += PART[i];
        parts[i] = d;
      }
    }
    return mask;
  }

  /** 人台在这一次 setPose 中没有动 */
  get stationary(): boolean {
    return this.motion.every((travel) => travel === 0);
  }

  /** 整个人台在这一次 setPose 中一起移动的位移：各部位位移范围的正中，相对它各部位走得最少 */
  get drift(): Vector3 {
    const { figure, last, pose } = this, range = new Box3();
    for (const { joint, center: at } of figure.primitives) range.expandByPoint(toWorld(figure, pose, joint, at, center).sub(toWorld(figure, last, joint, at, facing)));
    return range.getCenter(new Vector3());
  }

  /** 除去一起移动的 drift，人台上的点在这一次 setPose 中移动距离的上界（米） */
  strayed(drift: Vector3): number {
    const { figure, last, pose } = this;
    return figure.primitives.reduce((max, p) => Math.max(max, this.travel(p, last, pose, drift)), 0);
  }

  /** 有符号距离。梯度的各次采样沿用原来的集合，保持参与平滑合并的基本形一致。 */
  distance(x: number, y: number, z: number, mask = this.parts.all): number {
    this.measure(x, y, z, mask);
    return this.combine(x, y, z, mask);
  }

  /** 在原位置到细分点的线段上截到接触面。两端用同一组形体，避免在夹层内换到另一侧。 */
  limitInset(x: number, y: number, z: number, dx: number, dy: number, dz: number, thickness: number, reach: number): number {
    const mask = this.nearby(x + dx, y + dy, z + dz, thickness + reach);
    if (!mask) return 1;
    // 关节挤压、夹层和地面只会让人体表面退让。连未受压的表面都碰不到，就无需再分侧。
    const solid = this.union(mask);
    if (solid >= thickness) return 1;
    const end = this.combine(x + dx, y + dy, z + dz, mask, solid);
    if (end >= thickness) return 1;
    const start = this.distance(x, y, z, mask);
    // 原三角形本身已经贴体时，只允许往外移，不能进一步损失布厚。
    if (end >= start) return 1;
    return Math.max(0, (start - thickness) / (start - end));
  }

  /** 点到 mask 中各基本形的距离，记在 parts 里 */
  private measure(x: number, y: number, z: number, mask: PartSet): void {
    const { primitives } = this.figure;
    for (let left = mask, i; left; left -= PART[i]) {
      i = firstPart(left);
      const p = primitives[i];
      this.restPoint(p.joint, x, y, z, rest);
      parts[i] = primitiveDistance(p, rest.x, rest.y, rest.z);
    }
  }

  private union(mask: PartSet): number {
    if (!mask) return Infinity;
    let i = firstPart(mask), d = parts[i];
    for (let left = mask - PART[i]; left; left -= PART[i]) {
      i = firstPart(left);
      d = smoothUnion(d, parts[i], this.figure.primitives[i].blend);
    }
    return d;
  }

  /** 这一点在哪个弯起的关节的两段之间，都不在时为 undefined。同时在两条腿附近时取近的一处 */
  private foldAt(x: number, y: number, z: number, mask: PartSet): Fold | undefined {
    let best: Fold | undefined, least = Infinity;
    for (const fold of this.folds) {
      const { at, into, closed, proximal, distal } = fold;
      if (!closed || (x - at.x) * into.x + (y - at.y) * into.y + (z - at.z) * into.z <= 0) continue;
      if (!meets(mask, proximal) || !meets(mask, distal)) continue;
      const reach = Math.max(nearest(common(mask, proximal)), nearest(common(mask, distal)));
      if (reach < least) [best, least] = [fold, reach];
    }
    return best;
  }

  /** 离皮肉表面的距离：在弯起的两段之间时取两侧中近的一侧 */
  private surface(x: number, y: number, z: number, mask: PartSet, solid: number): number {
    const fold = this.foldAt(x, y, z, mask);
    if (!fold) return solid;
    const [one, other] = this.sides(fold, mask, solid), { crevice } = this.room;
    return Math.min(pressedDistance(one, other, crevice), pressedDistance(other, one, crevice));
  }

  /** 离弯起的关节两侧各多远，连同两侧之间平滑合并的圆角 */
  private sides({ distal }: Fold, mask: PartSet, solid = this.union(mask)): [number, number] {
    const one = this.union(without(mask, distal)), other = this.union(common(mask, distal));
    const fillet = solid - Math.min(one, other);
    return [one + fillet, other + fillet];
  }

  private combine(x: number, y: number, z: number, mask: PartSet, solid = this.union(mask)): number {
    let d = this.surface(x, y, z, mask, solid);
    const { crevice, underfoot } = this.room;
    if (crevice === 0) return d;
    // 膝、脚背贴地时，两面之间仍要容得下布。只裁去碰撞体伸向地面的余量，不抬高整个人台。
    if (this.figure.grounded) d = Math.max(d, underfoot - y);
    for (const { one, other, joined } of this.parts.presses) {
      if (!meets(mask, one) || !meets(mask, other)) continue;
      // 离两者一样远的面是正中间，两侧各让出 crevice
      const apart = Math.abs(nearest(common(mask, one)) - nearest(common(mask, other))) / 2;
      // 两层布在根部汇合，层间的缝须止于连续的连接面，不能切掉基本形之间的圆角。
      const root = common(mask, joined);
      const stop = meets(one, this.room.wrapped ?? 0) ? this.union(root) : nearest(root);
      d = Math.max(d, Math.min(crevice - apart, stop));
    }
    return d;
  }

  /** 距离场的梯度方向（单位向量，指向外侧） */
  normal(x: number, y: number, z: number, mask: PartSet, out: Vector3): Vector3 {
    this.gradient(x, y, z, mask, out);
    return out.normalize();
  }

  /**
   * 距离场的梯度（四面体差分，写入 out），返回该点的距离（四个采样的平均）。
   * 椭球的距离是近似的、平滑合并处距离也被压缩，梯度的长度不总是 1，沿它投影到表面要除以长度的平方
   */
  gradient(x: number, y: number, z: number, mask: PartSet, out: Vector3): number {
    const h = 5e-4;
    const a = this.distance(x + h, y - h, z - h, mask);
    const b = this.distance(x - h, y - h, z + h, mask);
    const c = this.distance(x - h, y + h, z - h, mask);
    const d = this.distance(x + h, y + h, z + h, mask);
    const k = 1 / (4 * h);
    out.set((a - b - c + d) * k, (-a - b + c + d) * k, (-a + b - c + d) * k);
    return (a + b + c + d) / 4;
  }

  /**
   * 一点的蒙皮权重 [关节, 权重]：各骨骼上离这点最近的基本形距离做软最小（与平滑合并同一尺度），
   * 关节处的表面随两侧骨骼平滑过渡。mask 与 distance 一致，只让指定部位参与绑定。
   */
  skin(x: number, y: number, z: number, mask = this.parts.all): [number, number][] {
    const nearest = new Map<number, number>();
    for (const [i, p] of this.figure.primitives.entries()) {
      if (!meets(mask, PART[i])) continue;
      this.restPoint(p.joint, x, y, z, rest);
      const d = primitiveDistance(p, rest.x, rest.y, rest.z);
      nearest.set(p.joint, Math.min(nearest.get(p.joint) ?? Infinity, d));
    }
    const min = Math.min(...nearest.values());
    const weights = [...nearest].map(([joint, d]) => [joint, Math.exp(-(((d - min) / SKIN_FALLOFF) ** 2))] as [number, number]);
    const kept = weights.sort((a, b) => b[1] - a[1]).slice(0, 4).filter(([, w]) => w > 1e-3);
    const sum = kept.reduce((s, [, w]) => s + w, 0);
    return kept.map(([joint, w]) => [joint, w / sum]);
  }

  /**
   * 姿态从 from 到 to，一个基本形上的点除去 drift 后移动距离的上界。圆台是两端两个球的凸包，椭球在包住它的球里：
   * 球心移动的距离 + 骨骼转过的角度 × 球的半径
   */
  private travel({ joint, shape }: Primitive, from: TorsoFrames, to: TorsoFrames, drift = STILL): number {
    const { figure } = this, turn = angleBetween(from.q[joint], to.q[joint]);
    const shift = (at: Vector3) => toWorld(figure, to, joint, at, center).sub(toWorld(figure, from, joint, at, facing)).distanceTo(drift);
    if (shape.kind === 'cone') return Math.max(shift(shape.a), shift(shape.b)) + turn * Math.max(shape.r1, shape.r2);
    return shift(shape.c) + turn * Math.max(shape.r.x, shape.r.y, shape.r.z);
  }

  private restPoint(joint: number, x: number, y: number, z: number, out: Vector3): Vector3 {
    return transform(this.toRest, joint, x, y, z, out);
  }
}

function bendFold(fold: Fold, { p }: TorsoFrames): void {
  const { upper, fore } = fold;
  const at = fold.at.copy(p[fold.bend]);
  upper.subVectors(p[fold.root], at).normalize();
  fore.subVectors(p[fold.end], at).normalize();
  fold.closed = upper.dot(fore) > 0;
  fold.into.addVectors(upper, fore).normalize();
}

/** 以关节两侧等距的中面为界，给包覆每一侧的布留出半个夹层。 */
const layerDistance = (own: number, other: number, give: number) => (own - other) / 2 + give;

/**
 * 离 own 一侧表面的距离。皮肉碰到另一侧（other）就压平，压平的面在两侧正中间；挤得越深，越能凹下去给夹着的布让位，
 * 最多让 give。刚碰到的地方还没有凹，两侧贴紧
 */
const pressedDistance = (own: number, other: number, give: number) => Math.max(own, Math.min(-other, layerDistance(own, other, give)));

/** 静止姿态下固定在骨骼上的一点，在 frames 的姿态下的位置 */
const toWorld = ({ rest }: Figure, { p, q }: TorsoFrames, joint: number, at: Vector3, out: Vector3): Vector3 =>
  out.copy(at).sub(rest[joint]).applyQuaternion(q[joint]).add(p[joint]);

/** 骨骼的刚体变换（12 个数一组：3×3 旋转行优先与平移）作用于一点 */
function transform(m: Float64Array, joint: number, x: number, y: number, z: number, out: Vector3): Vector3 {
  const o = joint * 12;
  return out.set(
    m[o] * x + m[o + 1] * y + m[o + 2] * z + m[o + 9],
    m[o + 3] * x + m[o + 4] * y + m[o + 5] * z + m[o + 10],
    m[o + 6] * x + m[o + 7] * y + m[o + 8] * z + m[o + 11],
  );
}


/** 显示的人台陷在碰撞体里多深（米）：布的格子一两厘米，绷在弯曲的表面上时中间会凹进去一点 */
const INSET = 0.0015;
/** 比碰撞体的表面深过这么多的面藏在身体里面（米）：平滑合并最多把关节处鼓起一厘米多 */
const HIDDEN = 0.02;

/** 蒙皮权重的过渡尺度（米）：与基本形的平滑合并尺度相当 */
const SKIN_FALLOFF = 0.03;

/** distance 中各基本形的距离（每帧要算几十万次，复用同一个数组） */
const parts = new Float64Array(MAX_PARTS);

/** 集合中各基本形的距离（parts）的最小值 */
function nearest(mask: PartSet): number {
  let min = Infinity;
  for (let i; mask; mask -= PART[i]) {
    i = firstPart(mask);
    min = Math.min(min, parts[i]);
  }
  return min;
}

const rest = new Vector3();
const slope = new Vector3(), facing = new Vector3();
const center = new Vector3();
const STILL = new Vector3();
