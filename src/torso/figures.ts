import { Vector3 } from 'three';
import type { Cut } from '../math/clip';
import legs from './legs.json';
import { CENTRAL_JOINTS, JOINT_SIDE, SIDES, TORSO_JOINTS, TORSO_PARENT, limbName, baseName, mirrorX, torsoJoint, type LegJoint, type LimbJoint, type TorsoJointName } from './skeleton';

/**
 * 人台的关节静止位置与形体。姿势、拖动、人台网格、衣服的版型、布料碰撞都由它得到。
 *
 * 坐标为人体空间（米，见 skeleton.ts）。
 * 形体由若干基本形（椭球、圆锥台）平滑合并而成，每个基本形刚性跟随一根骨骼。只写右侧，左侧沿 X 镜像。
 * 分上、下两个人台：上半身（穿上衣）的基本形写在这里，在大腿根处平切，颈部顶端平切（没有头）；
 * 下半身（穿裤子、裙子）有腿和脚，在肋骨下平切，形体与腿部关节按真实人体的网格得到（legs.json）。
 */
export const UPPER_FIGURES = ['male', 'female'] as const;
export type UpperFigure = (typeof UPPER_FIGURES)[number];
export const HALVES = ['upper', 'lower'] as const;
export type Half = (typeof HALVES)[number];

export interface Figure {
  half: Half;
  /** 踩在地上（y = 0）或坐在凳子上：骨盆的高度由姿势得到（stool.ts）。没有腿的人台骨盆固定不动 */
  grounded: boolean;
  /** 显示网格上可能着地的点。每行是静姿坐标，后接关节下标和权重对。 */
  support: readonly number[][];
  /** 放在场景原点的点（人体空间）：取景、旋转都围绕它。上半身为胸口，下半身为膝上 */
  center: Vector3;
  /** 各关节的静止位置 */
  rest: readonly Vector3[];
  /** 各关节相对父关节的静止偏移（根为自身位置） */
  offsets: readonly Vector3[];
  /** 形体：按顺序平滑合并，不超过 31 个（位掩码） */
  primitives: readonly Primitive[];
}

/** 椭球：中心 c、三轴半径 r（静止姿态的人体空间） */
export interface Ellipsoid {
  kind: 'ellipsoid';
  c: Vector3;
  r: Vector3;
}

/** 圆锥台：两端点 a、b，半径 r1、r2 */
export interface Cone {
  kind: 'cone';
  a: Vector3;
  b: Vector3;
  r1: number;
  r2: number;
}

export interface Primitive {
  joint: number;
  shape: Ellipsoid | Cone;
  /** 这个基本形自身的平切（人台的上下边缘，静止姿态的人体空间）；没有为 null */
  cut: Cut | null;
  /** 与此前各基本形平滑合并的过渡尺度（米） */
  blend: number;
  /** 包围球（静止姿态的人体空间）：远离它的点不必计算这个基本形 */
  center: Vector3;
  radius: number;
}

/** 基本形的写法：所在关节（不带左右）、形状、过渡尺度、平切 */
type Part = [TorsoJointName, Ellipsoid | Cone, number, (Cut | undefined)?];

/** 上半身人台：手写的基本形 */
interface UpperSpec {
  /** 右侧（及中线）关节的静止位置。chest 在腰椎处，即胸廓的转动中心 */
  joints: Record<Exclude<TorsoJointName, LegJoint>, [number, number, number]>;
  /** 中线上的、右侧的基本形 */
  central: Part[];
  right: Part[];
}

const v = (x: number, y: number, z: number) => new Vector3(x, y, z);
const ellipsoid = (c: Vector3, r: Vector3): Ellipsoid => ({ kind: 'ellipsoid', c, r });
const cone = (a: Vector3, b: Vector3, r1: number, r2: number): Cone => ({ kind: 'cone', a, b, r1, r2 });

/** 上半身人台的下沿（大腿根）、颈部顶端与下半身人台的上沿（肋骨下）的平切 */
const HIP_CUT: Cut = { point: v(0, 0.74, 0), normal: v(0, -1, 0) };
const NECK_CUT: Cut = { point: v(0, 1.56, -0.01), normal: v(0, 1, 0.15).normalize() };

export const RIB_CUT: Cut = { point: v(0, 1.19, 0), normal: v(0, 1, 0) };

const MALE: UpperSpec = {
  joints: {
    pelvis: [0, 0.97, 0],
    chest: [0, 1.1, -0.01],
    neck: [0, 1.465, -0.03],
    shoulder: [-0.185, 1.395, -0.03],
    elbow: [-0.195, 1.1, -0.04],
    wrist: [-0.195, 0.845, -0.02],
  },
  central: [
    // 骨盆：髋部
    ['pelvis', ellipsoid(v(0, 0.9, -0.01), v(0.162, 0.12, 0.108)), 0],
    // 胸廓带动的腰
    ['chest', ellipsoid(v(0, 1.06, 0), v(0.136, 0.1, 0.094)), 0.05],
    // 肋骨、胸部
    ['chest', ellipsoid(v(0, 1.24, -0.008), v(0.142, 0.17, 0.11)), 0.06],
    ['chest', ellipsoid(v(0, 1.33, 0.018), v(0.158, 0.085, 0.092)), 0.05],
    ['neck', cone(v(0, 1.46, -0.024), v(0, 1.58, -0.008), 0.063, 0.056), 0.035, NECK_CUT],
  ],
  right: [
    // 大腿根：人台在其下方平切
    ['pelvis', cone(v(-0.09, 0.9, 0), v(-0.1, 0.7, 0.01), 0.084, 0.072), 0.04, HIP_CUT],
    // 锁骨下到胸大肌外侧、肩胛：把胸廓接到肩上，腋窝前后是饱满的
    ['chest', ellipsoid(v(-0.098, 1.355, 0.008), v(0.084, 0.068, 0.072)), 0.04],
    ['chest', ellipsoid(v(-0.088, 1.335, -0.06), v(0.084, 0.1, 0.046)), 0.04],
    // 斜方肌到肩峰：从颈侧一路斜下来，颈根处凹成一道弧
    ['chest', cone(v(-0.028, 1.468, -0.038), v(-0.16, 1.386, -0.036), 0.046, 0.041), 0.05],
    // 三角肌、上臂：肩头不高出肩线，最宽处在肩峰下面
    ['shoulder', ellipsoid(v(-0.188, 1.358, -0.03), v(0.05, 0.068, 0.054)), 0.04],
    ['shoulder', cone(v(-0.186, 1.364, -0.03), v(-0.195, 1.11, -0.04), 0.044, 0.037), 0.03],
    // 前臂：肘下最粗，向手腕收细
    ['elbow', cone(v(-0.195, 1.08, -0.04), v(-0.195, 0.852, -0.02), 0.04, 0.026), 0.025],
  ],
};

/** 女性：肩窄、腰细而臀宽，有胸部，颈与四肢更细；前臂自然地略向外撇（提携角） */
const FEMALE: UpperSpec = {
  joints: {
    pelvis: [0, 0.97, 0],
    chest: [0, 1.1, -0.01],
    neck: [0, 1.465, -0.03],
    shoulder: [-0.163, 1.392, -0.03],
    elbow: [-0.174, 1.105, -0.04],
    wrist: [-0.186, 0.865, -0.02],
  },
  central: [
    ['pelvis', ellipsoid(v(0, 0.895, -0.016), v(0.17, 0.125, 0.112)), 0],
    ['chest', ellipsoid(v(0, 1.08, -0.004), v(0.112, 0.1, 0.08)), 0.06],
    ['chest', ellipsoid(v(0, 1.25, -0.014), v(0.122, 0.16, 0.092)), 0.06],
    ['chest', ellipsoid(v(0, 1.345, -0.004), v(0.136, 0.075, 0.076)), 0.05],
    ['neck', cone(v(0, 1.44, -0.028), v(0, 1.58, -0.008), 0.051, 0.045), 0.035, NECK_CUT],
  ],
  right: [
    ['pelvis', cone(v(-0.088, 0.9, 0), v(-0.096, 0.7, 0.01), 0.088, 0.075), 0.04, HIP_CUT],
    // 胸部
    ['chest', ellipsoid(v(-0.066, 1.262, 0.062), v(0.06, 0.062, 0.056)), 0.035],
    ['chest', ellipsoid(v(-0.086, 1.36, 0), v(0.074, 0.06, 0.06)), 0.04],
    ['chest', ellipsoid(v(-0.076, 1.335, -0.056), v(0.074, 0.094, 0.038)), 0.04],
    ['chest', cone(v(-0.024, 1.458, -0.038), v(-0.14, 1.388, -0.036), 0.037, 0.034), 0.05],
    ['shoulder', ellipsoid(v(-0.164, 1.362, -0.03), v(0.041, 0.058, 0.045)), 0.04],
    ['shoulder', cone(v(-0.163, 1.368, -0.03), v(-0.174, 1.115, -0.04), 0.036, 0.031), 0.03],
    ['elbow', cone(v(-0.174, 1.086, -0.04), v(-0.186, 0.872, -0.02), 0.033, 0.022), 0.025],
  ],
};

const CENTERS: Record<Half, Vector3> = { upper: v(0, 1.17, 0), lower: v(0, 0.56, 0) };

function mirrorShape(shape: Ellipsoid | Cone): Ellipsoid | Cone {
  const m = (p: Vector3) => mirrorX(p.clone());
  return shape.kind === 'ellipsoid' ? ellipsoid(m(shape.c), shape.r.clone()) : cone(m(shape.a), m(shape.b), shape.r1, shape.r2);
}

function primitive(joint: number, shape: Ellipsoid | Cone, blend: number, cut: Cut | undefined): Primitive {
  const bounds =
    shape.kind === 'ellipsoid'
      ? { center: shape.c, radius: Math.max(shape.r.x, shape.r.y, shape.r.z) }
      : { center: shape.a.clone().add(shape.b).multiplyScalar(0.5), radius: shape.a.distanceTo(shape.b) / 2 + Math.max(shape.r1, shape.r2) };
  return { joint, shape, blend, cut: cut ?? null, ...bounds };
}

const isCentral = (name: string) => (CENTRAL_JOINTS as readonly string[]).includes(name);

/** 下半身人台的数据（legs.json，由 bench/legs.ts 按真实人体的网格生成）：右侧各关节的静止位置，与拟合网格的基本形 */
export interface LegData {
  joints: Record<LegJoint, number[]>;
  shapes: LegShape[];
}

export interface LegShape {
  joint: 'pelvis' | 'chest' | LegJoint;
  /** 在中线上；否则为右侧的 */
  central: boolean;
  blend: number;
  /** 在肋骨下平切 */
  cut: boolean;
  kind: (Ellipsoid | Cone)['kind'];
  /** 椭球：中心、三轴半径；圆锥台：两端点、两端半径 */
  numbers: number[];
}

/** 下半身人台的腰部弯曲中心。腰头以下随骨盆，上缘随胸廓。 */
export const LOWER_SPINE = v(0, 1.055, 0.055);

export function lowerFigure({ joints, shapes }: LegData, support: number[][] = []): Figure {
  const parts = (central: boolean) =>
    shapes
      .filter((shape) => shape.central === central)
      .map(({ joint, kind, numbers: n, blend, cut }): Part => {
        const [a, b] = [v(n[0], n[1], n[2]), v(n[3], n[4], n[5])];
        return [joint, kind === 'cone' ? cone(a, b, n[6], n[7]) : ellipsoid(a, b), blend, cut ? RIB_CUT : undefined];
      });
  return build('lower', { ...FEMALE.joints, ...joints, chest: LOWER_SPINE.toArray() }, { central: parts(true), right: parts(false) }, support);
}

function build(half: Half, joints: Record<TorsoJointName, number[]>, { central, right }: Pick<UpperSpec, 'central' | 'right'>, support: number[][] = []): Figure {
  const rest = TORSO_JOINTS.map((_, i) => {
    const p = new Vector3().fromArray(joints[baseName(i)]);
    return JOINT_SIDE[i] === 'left' ? mirrorX(p) : p;
  });
  return {
    half,
    grounded: support.length > 0,
    support,
    center: CENTERS[half],
    rest,
    offsets: rest.map((p, i) => (TORSO_PARENT[i] < 0 ? p.clone() : p.clone().sub(rest[TORSO_PARENT[i]]))),
    primitives: [
      ...central.map(([name, shape, blend, cut]) => primitive(torsoJoint(name), shape, blend, cut)),
      ...right.flatMap(([name, shape, blend, cut]) =>
        SIDES.map((side) => {
          const joint = torsoJoint(isCentral(name) ? name : limbName(name as LimbJoint, side));
          // 平切面过中线、法线在中线平面内，左右共用
          return primitive(joint, side === 'left' ? mirrorShape(shape) : shape, blend, cut);
        }),
      ),
    ],
  };
}

const LEGS = legs as LegData & { support: number[][] };
const upperFigure = (spec: UpperSpec) => build('upper', { ...spec.joints, ...LEGS.joints }, spec);
export const FIGURES = {
  upper: { male: upperFigure(MALE), female: upperFigure(FEMALE) },
  lower: lowerFigure(LEGS, LEGS.support),
};

export function figureFor(half: Half, upper: UpperFigure): Figure {
  return half === 'upper' ? FIGURES.upper[upper] : FIGURES.lower;
}

/** 按人台缓存，第一次用到时才算。 */
export function perFigure<T>(make: (figure: Figure) => T): (figure: Figure) => T {
  const made = new Map<Figure, T>();
  return (figure) => {
    let value = made.get(figure);
    if (value === undefined) made.set(figure, (value = make(figure)));
    return value;
  };
}
