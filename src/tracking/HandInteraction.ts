import { Vector3 } from 'three';
import type { Girth } from '../hand/girth';
import { CENTER_JOINTS, CENTER_RATIO, FINGERS, FINGER_CHAINS, JOINT_COUNT, jointIndex } from '../hand/skeleton';
import { solveLeastSquares, type LeastSquaresProblem } from '../math/leastSquares';
import { segmentDistance } from '../math/segments';
import { HANDS_CONTACT_REACH, CapsuleAxes, contactResidual, handCapsules, penetration, surfaceDistance, type Capsule } from './collision';
import { RECHECK_INTERVAL, type HandFitter } from './HandFitter';
import { TRANSLATION_SPEED, frameInterval } from './handPrior';

/** 接触时的两种假设：两手交错在一起（从两手原位出发），或一前一后（从完全错开出发） */
type Hypothesis = 'interlaced' | 'separated';

/** 参与联合求解的一只手：已求解的拟合器；mirrored 为真实左手（拟合器在右手空间求解，换回相机空间沿 X 镜像） */
export interface InteractingHand {
  fitter: HandFitter;
  mirrored: boolean;
}

/**
 * 双手的联合求解（最大后验）。每只手先由各自的拟合器单独求解；两手之间还有两件单手看不到的事：
 *   - 两手的前后关系：拟合器按模型尺寸、由画面中手的大小与形状推算远近，每只手各有误差。
 *     每只手引入一个沿视线的移动 s（中心位置缩放 e^s，画面位置不变），代价为单手远近的拟合误差（DEPTH_FIT_SPREAD），
 *     加上时序先验（远近差相对上一帧只能变化有限的量）。使用者手掌比模型大或小时两只手一起偏远或偏近，不影响前后关系，不在此求；
 *   - 两只手是实体，不能互相穿过（collision.ts，两手全部骨段两两比较）；
 *   - 画面中相贴或重叠的部位，实际上多半也贴在一起（接触先验）：单目远近误差（约 3cm）比手指还粗，
 *     只靠前两条，画面上交错的手指会被各自的远近误差拉开成一前一后（十指交叉被还原成两只手叠着）。
 *     进一步，平行叠放、手指在画面上恰好错开的两只手，相邻手指隔着一整根手指的厚度（约 1cm 以上），
 *     而十指交叉的相邻手指侧面相贴——这条先验正是区分两者的依据。
 *     画面中相贴的骨段对在求解开始时选出（沿视线移动不改变画面位置，手指的调整也很小）。
 *     每节在画面中压着另一只手的骨段各是一条证据（间隙取它与另一只手最近的一处），按柯西分布（重尾）计代价，
 *     间隙越大拉力越弱。证据须按骨段累加而不是整体只算一次：真实摄像头下，十指交叉时 MediaPipe 的关键点
 *     略偏向两手一前一后，整体只算一次的接触证据压不过它（录制重放见 test/data/interlace-recording.json）。
 *     代价是隔空交叠、或叠放时悬空的手指也会被往一起拉：两手贴得更拢，远近差偏小；
 *   - 画面中两只手的指尖碰在一起（比心的拇指、四指指尖相抵），实际上是指尖相抵、在同一远近（指尖先验）。
 *     上一条对它不够：两节指尖侧面相贴（一前一后错开、或交错越过对方）同样满足「相贴」，而相碰处 MediaPipe 的指尖关键点
 *     误差大（渲染的比心中，相碰手指末三个关键点的误差是单独一只手时的约 3 倍），画面上常重叠几毫米，
 *     化解碰撞最省的方式正是沿深度错开（单目深度误差大，几乎不增加画面误差）。
 *     真正交错的手指在画面中沿手指重叠几厘米，指尖并不碰着对方的指尖，不受这条影响。
 * 两手不接触且画面中不相贴时，后两条不起作用，只需求远近。接触时（交叠、十指交叉、合掌、指尖相碰……）两只手的全部参数与远近一起求解：
 * 碰撞由代价最低的方式化解——单目深度误差大，手指沿深度弯一点、侧向分开一点都几乎不增加画面误差，
 * 所以十指交叉时手指各自滑进指缝，而不是把整只手推到另一只手前面。
 * 「交错在一起」与「一前一后」是不同的峰：分别从两手原位与两手刚好贴上（前后次序按远近证据）出发求解，取代价更低者；
 * 持续接触时只沿用上一帧选中的峰，定期（RECHECK_INTERVAL，与单手拟合器的多起点复查相同）两个都求。
 */
export class HandInteraction {
  private readonly capsules: Capsule[];
  /** 各手指末节的胶囊体下标（FINGERS 顺序） */
  private readonly distal: number[];
  /** 上一帧的解（帧时刻与两手对数远近差），时序先验的参照 */
  private last: { time: number; difference: number } | null = null;
  /** 接触时选中的假设（未接触为 null）与上次两个假设都求解的时刻（毫秒） */
  private hypothesis: Hypothesis | null = null;
  /** 一前一后时哪只手在后（对数远近差 a − b 的符号：正为 a 在后）；接触期间不变 */
  private behind: 1 | -1 | null = null;
  private lastRecheck = -Infinity;

  constructor(girth: readonly Girth[]) {
    this.capsules = handCapsules(girth);
    this.distal = FINGERS.map((f) => {
      const chain = FINGER_CHAINS[f];
      const joint = jointIndex(chain[chain.length - 2]);
      return this.capsules.findIndex((c) => c.joint === joint);
    });
  }

  /** 本帧不是两只手时调用：两手的时序关系中断 */
  reset(): void {
    this.last = null;
    this.hypothesis = null;
  }

  /**
   * 联合求解两只手：接触时会改动两个拟合器的解（随后 commit）。
   * 返回各手沿视线的远近缩放（手部中心位置乘以它，画面位置不变）。time 为帧时刻（毫秒）。
   */
  solve(hands: readonly [InteractingHand, InteractingHand], time: number): [number, number] {
    const reference = this.last && time > this.last.time ? this.last : null;

    const capsules = this.capsules;
    const [a, b] = hands.map((h) => new HandBlock(h, capsules));
    const shift = a.size + b.size;
    const x = new Float64Array(shift + 2);
    x.set(a.hand.fitter.solution, 0);
    x.set(b.hand.fitter.solution, a.size);
    a.evaluate(x.subarray(0, a.size));
    b.evaluate(x.subarray(a.size, shift));

    const meanDepth = (-a.center.z - b.center.z) / 2;
    const observed = Math.log(-a.center.z) - Math.log(-b.center.z);
    const temporalSigma = reference && (Math.SQRT2 * TRANSLATION_SPEED * frameInterval((time - reference.time) / 1000)) / meanDepth;
    const contacts = contactGroups(touchingInImage(a.axes, b.axes));
    const tips = tipsTouchingInImage(a.axes, b.axes, this.distal);
    const contactStart = a.residualCount + b.residualCount + 3;
    const tipStart = contactStart + contacts.length;
    const collisionStart = tipStart + tips.length;
    const offsetA = new Vector3();
    const offsetB = new Vector3();
    /** 碰撞残差的权重：交错假设由 0 逐步升到 1（见下） */
    let collisionWeight = 1;

    /** 全部残差：两只手各自的目标函数、两手远近的拟合误差与时序先验、画面中相贴部位的接触先验、两手的碰撞 */
    const residuals = (x: Float64Array, out: Float64Array) => {
      a.evaluate(x.subarray(0, a.size));
      b.evaluate(x.subarray(a.size, shift));
      out.set(a.residuals, 0);
      out.set(b.residuals, a.residualCount);
      const sa = x[shift];
      const sb = x[shift + 1];
      const difference = observed + sa - sb;
      let k = a.residualCount + b.residualCount;
      out[k++] = sa / DEPTH_FIT_SPREAD;
      out[k++] = sb / DEPTH_FIT_SPREAD;
      out[k++] = reference ? (difference - reference.difference) / temporalSigma! : 0;

      // 沿视线移动：各关节平移 (e^s − 1)·中心
      offsetA.copy(a.center).multiplyScalar(Math.expm1(sa));
      offsetB.copy(b.center).multiplyScalar(Math.expm1(sb));
      a.place(offsetA);
      b.place(offsetB);
      for (const { bone, partners, fromA } of contacts) {
        const gap = Math.min(...partners.map((p) => (fromA ? surfaceDistance(a.placed, bone, b.placed, p) : surfaceDistance(a.placed, p, b.placed, bone))));
        // 两只手各自的骨段都计一次（同一处接触从两边各看一次），代价减半
        out[k++] = contactResidual(gap) / Math.SQRT2;
      }
      for (const [i, j] of tips) out[k++] = tipResidual(a.placed.to[i].z - b.placed.to[j].z);

      // 碰撞：包围球不相交的骨段对直接记 0
      out.fill(0, collisionStart);
      const t = v1.copy(a.center).add(offsetA).sub(b.center).sub(offsetB);
      if (t.length() > a.extent + b.extent) return;
      const between = v2.subVectors(offsetA, offsetB);
      for (let i = 0; i < capsules.length; i++) {
        for (let j = 0; j < capsules.length; j++, k++) {
          if (v3.copy(between).add(a.boneCenters[i]).sub(b.boneCenters[j]).length() > a.boneBounds[i] + b.boneBounds[j]) continue;
          out[k] = collisionWeight * penetration(a.placed, i, b.placed, j);
        }
      }
    };

    const residualCount = collisionStart + capsules.length ** 2;
    const buffer = new Float64Array(residualCount);
    const touching = (x: Float64Array) => {
      residuals(x, buffer);
      return buffer.some((r, k) => k >= collisionStart && r > 0);
    };

    // 只求远近（两手参数不动）：从对数远近差 start 出发
    const placement: LeastSquaresProblem = {
      lower: Float64Array.of(-MAX_SHIFT, -MAX_SHIFT),
      upper: Float64Array.of(MAX_SHIFT, MAX_SHIFT),
      residualCount,
      residuals: (s, out) => {
        x.set(s, shift);
        residuals(x, out);
      },
    };
    const place = (start: number, weight = 1, iterations = PLACEMENT_ITERATIONS): Float64Array => {
      const s = Float64Array.of((start - observed) / 2, -(start - observed) / 2);
      collisionWeight = weight;
      if (iterations > 0) solveLeastSquares(placement, s, iterations);
      collisionWeight = 1;
      const solved = x.slice();
      solved.set(s, shift);
      return solved;
    };

    let best = place(observed);
    // 接触（两手相碰，或画面中指尖相碰：指尖的远近由各手手指的形状决定，只移动整只手对不齐）：
    // 两手全部参数与远近联合求解，两个假设各自求解后取代价低者
    if (touching(best) || tips.length > 0) {
      const apart = (a.extent + b.extent) / meanDepth;
      const joint: LeastSquaresProblem = {
        lower: concat(a.hand.fitter.objective.lower, b.hand.fitter.objective.lower, -MAX_SHIFT),
        upper: concat(a.hand.fitter.objective.upper, b.hand.fitter.objective.upper, MAX_SHIFT),
        residualCount,
        residuals,
      };
      /**
       * 交错：先不管碰撞，按接触先验让两手在相贴处到同一远近（手指互相穿插），再把碰撞权重逐步升到 1（延拓法）。
       * 碰撞的尺度只有 1mm，从一前一后到交错要让手指穿过彼此，迭代越不过这道墙；
       * 权重小时碰撞由代价最低的局部调整化解——手指侧向挪进对方指缝，而不是整只手退到另一只手后面。
       */
      const interlaced = () => {
        const solved = place(observed, 0);
        for (const weight of COLLISION_CONTINUATION) {
          collisionWeight = weight;
          solveLeastSquares(joint, solved, CONTINUATION_ITERATIONS);
        }
        collisionWeight = 1;
        return { x: solved, cost: solveLeastSquares(joint, solved, CONTINUATION_ITERATIONS) };
      };
      /**
       * 次序为 behind 时两手刚好贴上的对数远近差：从完全错开（apart）往回找第一次相碰的位置（先按 TOUCH_STEPS 等分粗找，再二分）。
       * 从这里出发求解，而不是从完全错开：那里两手还没碰到，碰撞不起作用，接触先验的拉力会让第一步直接越过碰撞墙、两手前后对调。
       */
      const justTouching = (behind: 1 | -1, apart: number) => {
        const collides = (difference: number) => touching(place(difference, 1, 0));
        let free = apart;
        let hit = 0;
        for (let k = TOUCH_STEPS - 1; k >= 0; k--) {
          const t = (apart * k) / TOUCH_STEPS;
          if (collides(behind * t)) {
            hit = t;
            break;
          }
          free = t;
        }
        for (let k = 0; k < TOUCH_BISECTIONS; k++) {
          const mid = (free + hit) / 2;
          if (collides(behind * mid)) hit = mid;
          else free = mid;
        }
        return behind * free;
      };
      /**
       * 一前一后：从两手刚好贴上出发，前后次序按远近证据（各手单独拟合的远近）。
       * 不按代价在两种次序间挑：接触先验偏好贴得更拢的一侧，而贴得拢只取决于两只手的形状，与谁在前无关
       * （隔空交叠的两只手会因此被判反前后）。已是一前一后时沿用原来的次序：两手在画面中交叠时不可能互换前后（要互相穿过）。
       */
      const separated = () => {
        const behind = this.hypothesis === 'separated' && this.behind !== null ? this.behind : observed >= 0 ? 1 : -1;
        const solved = place(justTouching(behind, apart));
        return { x: solved, cost: solveLeastSquares(joint, solved, JOINT_ITERATIONS), behind };
      };
      // 持续接触时只沿用上一帧选中的假设，定期（或刚接触时）两个都求，取代价低者（与单手拟合器的多起点复查同一做法）
      const recheck = this.hypothesis === null || time - this.lastRecheck >= RECHECK_INTERVAL;
      if (recheck) this.lastRecheck = time;
      const results: { hypothesis: Hypothesis; x: Float64Array; cost: number; behind?: 1 | -1 }[] = [];
      if (recheck || this.hypothesis === 'interlaced') results.push({ hypothesis: 'interlaced', ...interlaced() });
      if (recheck || this.hypothesis === 'separated') results.push({ hypothesis: 'separated', ...separated() });
      const chosen = results.reduce((p, q) => (q.cost < p.cost ? q : p));
      this.hypothesis = chosen.hypothesis;
      this.behind = chosen.behind ?? null;
      best = chosen.x;
      a.hand.fitter.solution.set(best.subarray(0, a.size));
      b.hand.fitter.solution.set(best.subarray(a.size, shift));
      a.hand.fitter.commit();
      b.hand.fitter.commit();
    } else this.hypothesis = null;

    this.last = { time, difference: observed + best[shift] - best[shift + 1] };
    return [Math.exp(best[shift]), Math.exp(best[shift + 1])];
  }
}

/**
 * 一只手在联合求解中的部分：拟合器的目标函数、相机空间（真实左右）中的关节，以及粗筛用的各骨段包围球。
 * 差分雅可比每次只扰动一个参数，另一只手的参数不变，按参数缓存避免重算。
 */
class HandBlock {
  readonly size: number;
  readonly residualCount: number;
  readonly residuals: Float64Array;
  /** 相机空间中的各关节位置与胶囊体轴线，以及沿视线移动后的轴线 */
  readonly joints = Array.from({ length: JOINT_COUNT }, () => new Vector3());
  readonly axes: CapsuleAxes;
  readonly placed: CapsuleAxes;
  readonly center = new Vector3();
  /** 各骨段包围球（骨段中点、半长 + 半径）与整只手的包围半径（相对 center） */
  readonly boneCenters: Vector3[];
  readonly boneBounds: Float64Array;
  extent = 0;
  private readonly params: Float64Array;

  constructor(readonly hand: InteractingHand, capsules: readonly Capsule[]) {
    this.axes = new CapsuleAxes(capsules);
    this.placed = new CapsuleAxes(capsules);
    this.size = hand.fitter.solution.length;
    this.residualCount = hand.fitter.objective.residualCount;
    this.residuals = new Float64Array(this.residualCount);
    this.params = new Float64Array(this.size).fill(NaN);
    this.boneCenters = capsules.map(() => new Vector3());
    this.boneBounds = new Float64Array(capsules.length);
  }

  evaluate(p: Float64Array): void {
    if (p.every((v, i) => v === this.params[i])) return;
    this.params.set(p);
    const fitter = this.hand.fitter;
    fitter.objective.residuals(p, this.residuals);
    fitter.cameraJoints(p, this.joints);
    if (this.hand.mirrored) for (const j of this.joints) j.x = -j.x;
    const [a, b] = CENTER_JOINTS;
    this.center.lerpVectors(this.joints[a], this.joints[b], CENTER_RATIO);
    this.axes.update(this.joints);
    this.extent = 0;
    this.axes.capsules.forEach((c, k) => {
      const from = this.axes.from[k];
      const to = this.axes.to[k];
      this.boneCenters[k].addVectors(from, to).multiplyScalar(0.5);
      this.boneBounds[k] = from.distanceTo(to) / 2 + c.radius;
      this.extent = Math.max(this.extent, this.boneCenters[k].distanceTo(this.center) + this.boneBounds[k]);
    });
  }

  /** 各胶囊体轴线平移 offset 后写入 placed */
  place(offset: Vector3): void {
    this.axes.from.forEach((p, k) => this.placed.from[k].addVectors(p, offset));
    this.axes.to.forEach((p, k) => this.placed.to[k].addVectors(p, offset));
  }
}

/**
 * 画面中相贴或重叠的骨段对 [a 的骨段, b 的骨段]：把两节骨段投影到画面（归一化像平面），轴线间距按两者的平均远近换回米，
 * 减去两者半径后不超过 HANDS_CONTACT_REACH。
 */
function touchingInImage(a: CapsuleAxes, b: CapsuleAxes): [number, number][] {
  const project = (p: Vector3, out: Vector3) => out.set(p.x / -p.z, p.y / -p.z, 0);
  const pairs: [number, number][] = [];
  a.capsules.forEach((ca, i) => {
    const [a0, a1] = [project(a.from[i], p1), project(a.to[i], q1)];
    const depthA = -(a.from[i].z + a.to[i].z) / 2;
    b.capsules.forEach((cb, j) => {
      const depth = (depthA - (b.from[j].z + b.to[j].z) / 2) / 2;
      const apart = segmentDistance(a0, a1, project(b.from[j], p2), project(b.to[j], q2)) * depth;
      if (apart - ca.radius - cb.radius <= HANDS_CONTACT_REACH) pairs.push([i, j]);
    });
  });
  return pairs;
}

/**
 * 画面中指尖相抵的手指对 [a 的末节胶囊体, b 的末节胶囊体]（distal 为各手指末节的胶囊体下标，轴线终点即指尖关节）：
 * 两指尖关节投影到画面后相距不到 FINGERTIP_TOUCH（按两者的平均远近换回米），且两节末节在画面中不平行（方向夹角超过 45°）。
 * 指尖要端对端相抵，两根手指须从不同方向伸向相碰处；几乎平行而指尖叠在一起的（一只手叠在另一只手上），一前一后是真的，
 * 拉到同一远近会让两手互相穿插（真实录制的掌上手枪中最深穿插由 1.5cm 增到 2.3cm）。
 * 实测两类分得很开：比心相抵的拇指夹角 110°~150°、四指 70°~100°，叠放的指尖 20° 以内；阈值取两者之间的 45°，
 * 25°~65° 之间取任何值，各录制的结果相差不超过 3mm。没触发时与没有这条先验一样，按原来的方式求解。
 */
function tipsTouchingInImage(a: CapsuleAxes, b: CapsuleAxes, distal: readonly number[]): [number, number][] {
  const project = (p: Vector3, out: Vector3) => out.set(p.x / -p.z, p.y / -p.z, 0);
  const pairs: [number, number][] = [];
  for (const i of distal) {
    const [a0, a1] = [project(a.from[i], p1), project(a.to[i], q1)];
    for (const j of distal) {
      const [b0, b1] = [project(b.from[j], p2), project(b.to[j], q2)];
      const depth = -(a.to[i].z + b.to[j].z) / 2;
      const da = v1.subVectors(a1, a0).normalize();
      const db = v2.subVectors(b1, b0).normalize();
      if (da.dot(db) < MAX_PARALLEL && a1.distanceTo(b1) * depth < FINGERTIP_TOUCH) pairs.push([i, j]);
    }
  }
  return pairs;
}

/** 指尖先验的残差：相抵的两个指尖关节的远近差（米）按 TIP_DEPTH_SCALE 归一化 */
const tipResidual = (difference: number) => difference / TIP_DEPTH_SCALE;

/** 一只手上画面中与另一只手相贴的一节骨段（fromA：属于 a 还是 b），及另一只手上与它在画面中相贴的各骨段 */
interface ContactGroup {
  bone: number;
  partners: number[];
  fromA: boolean;
}

/**
 * 按骨段归组：每节在画面中与另一只手相贴的骨段，是「这节骨段贴着另一只手」的一条证据，间隙取它与那些骨段中最近者。
 * 取最近者而不是逐对计：骨段在画面中常同时压着另一只手的好几层（手背与掌心、相邻手指），只有最近的一层与它相贴。
 */
function contactGroups(pairs: readonly [number, number][]): ContactGroup[] {
  const groups = new Map<string, ContactGroup>();
  const add = (bone: number, partner: number, fromA: boolean) => {
    const key = `${fromA}:${bone}`;
    const group = groups.get(key) ?? { bone, partners: [], fromA };
    group.partners.push(partner);
    groups.set(key, group);
  };
  for (const [i, j] of pairs) {
    add(i, j, true);
    add(j, i, false);
  }
  return [...groups.values()];
}

const concat = (a: Float64Array, b: Float64Array, shift: number) => Float64Array.of(...a, ...b, shift, shift);

/**
 * 单只手远近的拟合误差（对数远近的标准差）：由追踪基准标定（真实 MediaPipe 识别渲染的已知手型，预设与真实手势、
 * 手背与掌心朝镜头的随机视角共约 780 帧，拟合远近相对真值的偏差取稳健标准差 1.4826·MAD ≈ 6.7%）。
 * 注意不能再加「两手离镜头差不多远」的先验：斜着看并排的两只手，远近本就相差几厘米，
 * 基准中这一先验把拟合出的远近差压掉七成，十指交叉的两只手被还原成一前一后。
 */
const DEPTH_FIT_SPREAD = 0.067;
/** 沿视线移动的上限（对数距离）：远近最多变为 e^±1 倍 */
const MAX_SHIFT = 1;
/** 两只手的指尖关节在画面中相距不到此值（米）视为指尖相碰：相抵的指尖关节真实相距约 1~2cm */
const FINGERTIP_TOUCH = 0.025;
/** 指尖相抵的两节末节在画面中方向夹角的余弦上限（45°，见 tipsTouchingInImage） */
const MAX_PARALLEL = Math.SQRT1_2;
/** 指尖先验的尺度（米）：相抵的指尖斜着碰时也有几毫米的远近差 */
const TIP_DEPTH_SCALE = 0.005;
const PLACEMENT_ITERATIONS = 30;
/** 找两手刚好贴上的位置：粗找的等分数与之后的二分次数（完全错开约 0.5，精到约 0.1%，即半毫米） */
const TOUCH_STEPS = 20;
const TOUCH_BISECTIONS = 6;
/** 联合求解的迭代次数：起点已是各手单独的解，只需化解接触 */
const JOINT_ITERATIONS = 10;
/** 交错假设中碰撞权重的递增序列（最后再以权重 1 求解），每级 CONTINUATION_ITERATIONS 次迭代 */
const COLLISION_CONTINUATION = [0.125, 0.25, 0.5];
const CONTINUATION_ITERATIONS = 4;

const p1 = new Vector3();
const q1 = new Vector3();
const p2 = new Vector3();
const q2 = new Vector3();
const v1 = new Vector3();
const v2 = new Vector3();
const v3 = new Vector3();
