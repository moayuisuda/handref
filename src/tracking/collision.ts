import { Vector3 } from 'three';
import type { Girth } from '../hand/girth';
import { CHILD, FINGER_CHAINS, JOINT_COUNT, LANDMARK_JOINTS, LONG_FINGERS, WRIST, jointIndex } from '../hand/skeleton';
import { segmentDistance } from '../math/segments';
import type { HandObservation } from './geometry';

/**
 * 骨段的不穿插约束（单手拟合与双手联合求解共用）。各骨段近似为胶囊体：关节 joint 到其子关节的线段（沿手掌法线错开 layer），
 * 半径取网格量出的粗细；两个胶囊体相交超过 SLACK（软组织可压缩）的部分按 SIGMA 换算为残差。
 */
export interface Capsule {
  joint: number;
  radius: number;
  /** 轴线沿手掌法线的偏移（米），0 为骨骼本身 */
  layer: number;
}

/**
 * 一节骨段的胶囊体。手指、拇指的横截面接近圆，用一个胶囊体，半径取半宽。
 * 手掌是扁的：四指掌骨每根只分到约 1cm 的半宽，手掌半厚却有 1.6~1.8cm。只按半宽，另一只手的手指能陷进手背、掌心近 1cm；
 * 按半厚做成圆的，末端的半球又会凸出指根 1.7cm、填满指缝，十指交叉时对方的手指插不进去。
 * 所以掌骨用手背、掌心两层胶囊体：半径取半宽，两层沿手掌法线各错开（半厚 − 半宽），合起来的厚度等于实测、宽度不变。
 */
export function boneCapsules(girth: readonly Girth[], joint: number): Capsule[] {
  const { start, end, thickness } = girth[joint];
  const radius = (start + end) / 2;
  const layer = PALM_BONES.has(joint) ? Math.max(0, thickness - radius) : 0;
  return layer > 0 ? [{ joint, radius, layer }, { joint, radius, layer: -layer }] : [{ joint, radius, layer: 0 }];
}

/** 整只手的全部胶囊体：各指掌骨（即手掌）与指骨 */
export function handCapsules(girth: readonly Girth[]): Capsule[] {
  const joints = Array.from({ length: JOINT_COUNT }, (_, j) => j).filter((j) => j !== WRIST && CHILD[j] >= 0);
  return joints.flatMap((j) => boneCapsules(girth, j));
}

/** 一只手各胶囊体的轴线端点，由关节位置求出（掌骨的两层沿手掌法线错开；法线的正负不影响，两层对称） */
export class CapsuleAxes {
  readonly from: Vector3[];
  readonly to: Vector3[];
  private readonly normal = new Vector3();

  constructor(readonly capsules: readonly Capsule[]) {
    this.from = capsules.map(() => new Vector3());
    this.to = capsules.map(() => new Vector3());
  }

  update(joints: readonly Vector3[]): this {
    const wrist = joints[WRIST];
    this.normal
      .subVectors(joints[INDEX_KNUCKLE], wrist)
      .cross(v1.subVectors(joints[PINKY_KNUCKLE], wrist))
      .normalize();
    this.capsules.forEach((c, k) => {
      this.from[k].copy(joints[c.joint]).addScaledVector(this.normal, c.layer);
      this.to[k].copy(joints[CHILD[c.joint]]).addScaledVector(this.normal, c.layer);
    });
    return this;
  }
}

/** a 的第 i 个与 b 的第 j 个胶囊体表面之间的距离，相交时为负 */
export function surfaceDistance(a: CapsuleAxes, i: number, b: CapsuleAxes, j: number): number {
  return segmentDistance(a.from[i], a.to[i], b.from[j], b.to[j]) - a.capsules[i].radius - b.capsules[j].radius;
}

/** a 的第 i 个与 b 的第 j 个胶囊体超出 SLACK 的相交深度 / SIGMA，未相交为 0 */
export function penetration(a: CapsuleAxes, i: number, b: CapsuleAxes, j: number): number {
  return Math.max(0, -SLACK - surfaceDistance(a, i, b, j)) / SIGMA;
}

/**
 * 拇指不能穿过其余手指与手掌（拟合用的先验）。
 * 拇指叠在弯曲的手指上时，「拇指在手指外侧」与「拇指穿进手指里」在画面上几乎一样，只能靠深度区分，
 * 而单目深度误差约 2cm，没有这条约束时拟合器常选到后者。
 *
 * 拇指近节、末节分别与四指的掌骨（即手掌）及各节指骨比较。拇指掌骨与食指掌骨之间本就以虎口软组织相连，不参与。
 * 预设手型都满足这条约束（OK、捏取等指腹相贴的手型相交 2mm 以内），见 test/joints.test.ts。
 */
export class ThumbCollision {
  readonly count: number;
  private readonly axes: CapsuleAxes;
  private readonly thumbCount: number;

  constructor(girth: readonly Girth[]) {
    const thumb = FINGER_CHAINS.thumb.slice(1, 3).flatMap((name) => boneCapsules(girth, jointIndex(name)));
    const others = fingerCapsules(girth);
    this.axes = new CapsuleAxes([...thumb, ...others]);
    this.thumbCount = thumb.length;
    this.count = thumb.length * others.length;
  }

  /** 由各关节位置写入残差 out[start, start + count)：拇指的各胶囊体依次与其余胶囊体比较 */
  write(jointP: readonly Vector3[], out: Float64Array, start: number): void {
    const axes = this.axes.update(jointP);
    const others = axes.capsules.length - this.thumbCount;
    for (let i = 0; i < this.thumbCount; i++) {
      for (let j = 0; j < others; j++) out[start + i * others + j] = penetration(axes, i, axes, this.thumbCount + j);
    }
  }
}

/**
 * 拇指末节与自己手掌、四指的接触先验（拟合用）：画面中拇指末节压在手掌或其余手指上时，实际上常贴着它们。
 * 拇指收在掌前（敬礼、并拢）时，「贴着手掌」与「悬在掌前」在画面上几乎一样：敬礼录制中把拇指从悬空 7mm 压到贴住，
 * 其余各项的总代价只差约 1，单靠它们分不出来；姿态先验只看关节角度，也不知道拇指离手掌多远。
 * 能分出来的是真实的手怎样放：InterHand2.6M、FreiHAND 的真实手势从随机视角看，末节在画面中与其余骨段重叠时，
 * 要么贴住（间隙不到 2mm，约四成），要么明显隔开（15~30mm），悬在 4~10mm 处的最少。
 * 与双手的接触先验（HandInteraction）同一做法、同一残差：间隙取画面中压着的骨段里最近者；重尾，
 * 画面与深度明确显示隔开时拉力很弱；穿插仍由 ThumbCollision 约束。
 * 只取末节：近节紧挨虎口，画面中常与手掌重叠而实际隔着约 12mm，不能当作接触的证据。
 * 相贴的骨段按观测（画面中的关键点）在每次求解开始时选出，求解过程中不变，目标函数保持连续。
 */
export class ThumbContact {
  readonly count = 1;
  /** 拇指末节（下标 0）与四指的掌骨、各节指骨 */
  private readonly axes: CapsuleAxes;
  /** 各胶囊体轴线两端对应的关键点（掌骨起点没有关键点，取手腕关键点） */
  private readonly ends: [number, number][];
  /** 画面中与拇指末节相贴的胶囊体（axes 中的下标） */
  private partners: number[] = [];

  constructor(girth: readonly Girth[]) {
    this.axes = new CapsuleAxes([...boneCapsules(girth, jointIndex(FINGER_CHAINS.thumb[2])), ...fingerCapsules(girth)]);
    const landmark = (joint: number) => Math.max(0, LANDMARK_JOINTS.indexOf(joint));
    this.ends = this.axes.capsules.map((c) => [landmark(c.joint), landmark(CHILD[c.joint])]);
  }

  /** 按观测选出画面中相贴的骨段：两骨段（关键点连线）在画面中的间距换算到手的远近处，减去两者半径后不超过 THUMB_CONTACT_REACH */
  select({ points, depth }: HandObservation): void {
    const at = (lm: number, out: Vector3) => out.set(points[lm].x * depth, points[lm].y * depth, 0);
    const [thumb, ...others] = this.axes.capsules;
    const [t0, t1] = this.ends[0];
    this.partners = others.flatMap((other, k) => {
      const [b0, b1] = this.ends[k + 1];
      const apart = segmentDistance(at(t0, v1), at(t1, v2), at(b0, v3), at(b1, v4)) - thumb.radius - other.radius;
      return apart <= THUMB_CONTACT_REACH ? [k + 1] : [];
    });
  }

  /** 由各关节位置写入残差 out[start]：拇指末节与画面中相贴的骨段中最近者的间隙 */
  write(jointP: readonly Vector3[], out: Float64Array, start: number): void {
    const axes = this.axes.update(jointP);
    out[start] = this.partners.length > 0 ? contactResidual(Math.min(...this.partners.map((k) => surfaceDistance(axes, 0, axes, k)))) : 0;
  }
}

/**
 * 接触先验的残差：平方为表面间隙 gap（米，相交按 0，交给碰撞约束）按柯西分布的 −2·ln p（差一个常数），
 * 与关键点残差、姿态先验同一尺度，一处接触计一次。
 */
export const contactResidual = (gap: number) => Math.sqrt(2 * Math.log1p((Math.max(0, gap) / CONTACT_SCALE) ** 2));

/**
 * 画面中拇指末节与手掌、手指表面的间距不超过此值（米）视为相贴。取两侧关键点画面误差（各约 4mm，landmarks.ts）合成后的 1.5 倍：
 * 拇指全程贴着手掌的真实录制中，画面间距就在 0~8mm 之间浮动，门槛取小了接触时有时无，拇指随之翘起又落下
 */
const THUMB_CONTACT_REACH = 0.008;
/** 画面中两只手的骨段表面间距不超过此值（米）视为相贴。比单手的小：两手相近而不相贴很常见，放宽会把分开的指尖拉到一起 */
export const HANDS_CONTACT_REACH = 0.004;
/** 接触先验的尺度（米）：相贴部位的间隙约为软组织压缩量，与真实手势中画面重叠时真实间隙的极大似然估计（FreiHAND 5mm、InterHand2.6M 6.5mm）一致 */
const CONTACT_SCALE = 0.005;

/** 四指的掌骨（即手掌）与各节指骨 */
const fingerCapsules = (girth: readonly Girth[]): Capsule[] =>
  LONG_FINGERS.flatMap((f) => FINGER_CHAINS[f].slice(0, 4)).flatMap((name) => boneCapsules(girth, jointIndex(name)));

/** 四指掌骨（手掌）与确定手掌法线的两个指根关节 */
const PALM_BONES = new Set(LONG_FINGERS.map((f) => jointIndex(FINGER_CHAINS[f][0])));
const INDEX_KNUCKLE = jointIndex(FINGER_CHAINS.index[1]);
const PINKY_KNUCKLE = jointIndex(FINGER_CHAINS.pinky[1]);
const v1 = new Vector3();
const v2 = new Vector3();
const v3 = new Vector3();
const v4 = new Vector3();

/** 允许的相交深度（米）：手指相贴、手掌相压时软组织被压扁的量 */
const SLACK = 0.005;
/** 相交深度的尺度（米）：远小于关键点的误差尺度，穿插的解几乎不可能被选中 */
const SIGMA = 0.001;
