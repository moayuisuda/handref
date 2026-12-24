import { ANGLE_COUNT, angleOffset, fingerAngles } from '../hand/joints';
import { FINGER_CHAINS, jointIndex, type Finger } from '../hand/skeleton';
import { GLOBAL_PARAMS, type ParamLayout } from './handParams';
import learned from './posePrior.json';

/**
 * 拟合用的先验：以残差的形式加入最小二乘，与关键点残差一起求解（即最大后验估计）。
 * 关键点能看清的部分由观测决定；被遮挡、深度含糊的部分由先验补上最合理的取值。
 */
export interface Prior {
  readonly count: number;
  /** 把残差写入 out[start, start + count) */
  write(p: Float64Array, out: Float64Array, start: number): void;
}

/**
 * 姿态先验：真实手势在关节角度空间中的分布，由 InterHand2.6M（Moon et al., ECCV 2020，CC BY-NC 4.0）
 * 的多相机 3D 标注学得，拇指另加入 FreiHAND（Zimmermann et al., ICCV 2019，仅限研究用途）；学习脚本见 bench/posePrior.ts
 * （npm run learn-pose-prior）。每根手指一个高斯混合模型（满协方差），
 * 手指内部的联动（同一屈肌腱带动的远端、近端指间关节，环指、小指掌骨随握拳屈曲，拇指各关节的配合……）由数据给出；
 * 四指之间相互独立：刻意摆出的少见组合（握拳只伸小指等）不会因为整只手少见而被拉向常见手势。
 * 拇指取决于四指弯了多少（priorCondition）：四指伸直时拇指多半贴着手掌平面，握拳、抓握时才抬到掌前；
 * 不分四指的状态混在一起学，平摊的手掌前拇指会被抬起 2cm 多。
 *
 * 每根手指的残差的平方和为 −2·ln p(θ)（差一个与 θ 无关的常数），p 为完整的混合密度：
 * 取代价 m_k = |W_k(θ−μ_k)|² + c_k 最小的分量 b，残差为 W_b(θ−μ_b) 与一个标量 √(c_b − 2·ln Σ_k e^{−(m_k−m_b)/2} + 常数)。
 * 不用「只取最近分量」的近似（SMPLify 等的做法）：那样每个分量各成一个坑，分量之间的过渡处代价不连续，
 * 手指会被困在最近分量的坑里（伸直的小指从「微屈」分量附近出发就回不到伸直）；完整的混合密度在分量之间平滑过渡。
 * 关键点残差按观测噪声归一化（landmarks.ts），两者同一尺度，合起来就是最大后验估计，不需要另调权重。
 */
export function posePrior(): Prior {
  if (learned.dimensions !== ANGLE_COUNT) throw new Error('姿态先验与关节自由度不一致，需重新学习：npm run learn-pose-prior');
  const fingers = learned.fingers.map(({ finger, components }) => fingerPrior(finger as Finger, components));
  return {
    count: fingers.reduce((sum, f) => sum + f.count, 0),
    write: (p, out, start) => {
      for (const f of fingers) {
        f.write(p, out, start);
        start += f.count;
      }
    },
  };
}

/** 一根手指的典型姿势：混合模型各分量的均值（该手指的关节角度），作多起点求解的起点 */
export function typicalAngles(finger: Finger): number[][] {
  const conditions = priorCondition(finger, new Float64Array(ANGLE_COUNT)).length;
  return learned.fingers.find((f) => f.finger === finger)!.components.map(({ mean }) => mean.slice(conditions));
}

/** 食指、中指的掌指与两个指间关节：它们的屈曲决定拇指多半在哪里 */
const THUMB_CONDITION_JOINTS = (['index', 'middle'] as const).flatMap((f) => FINGER_CHAINS[f].slice(1, 4).map((j) => angleOffset(jointIndex(j))));

/**
 * 一根手指的先验所取决的量（学习与拟合共用）：拇指为食指、中指的平均弯曲（每根手指各关节屈曲之和，弧度），四指没有。
 * angles 为关节角度数组，从 start 处开始。只用这一个量：在没见过的手上，它对拇指的预测与用上四根手指各自的弯曲一样准
 */
export function priorCondition(finger: Finger, angles: ArrayLike<number>, start = 0): number[] {
  return finger === 'thumb' ? [THUMB_CONDITION_JOINTS.reduce((sum, k) => sum + angles[start + k], 0) / 2] : [];
}

/** 混合模型的一个分量，定义在 [条件, 该手指的关节角度] 的联合空间；whiten 为白化矩阵 W（下三角，行优先），|W(z−μ)|² 为马氏距离 */
interface LearnedComponent {
  weight: number;
  mean: number[];
  whiten: number[];
}

/**
 * 一根手指的先验 p(θ | c)，c 为它的条件（四指没有条件）。
 * 学到的是 (c, θ) 的联合混合密度。c 排在前面，W 又是下三角，所以白化后的前 C 行只含 c，其余行正是给定 c 时 θ 的白化残差：
 * 给定 c 时各分量的权重由前 C 行得到，θ 的条件均值随 c 线性变化，都不必另外存储。
 */
function fingerPrior(finger: Finger, learnedComponents: readonly LearnedComponent[]): Prior {
  const indices = fingerAngles(finger);
  const C = priorCondition(finger, new Float64Array(ANGLE_COUNT)).length;
  const D = indices.length;
  const N = C + D;
  // −2·ln 归一化系数（略去 2π）= −2·ln det W，分条件与关节角度两段
  const logDet = (whiten: number[], from: number, to: number) => {
    let sum = 0;
    for (let i = from; i < to; i++) sum -= 2 * Math.log(whiten[i * N + i]);
    return sum;
  };
  const components = learnedComponents.map(({ weight, mean, whiten }) => ({
    mean: Float64Array.from(mean),
    whiten: Float64Array.from(whiten),
    gate: -2 * Math.log(weight) + logDet(whiten, 0, C),
    offset: logDet(whiten, C, N),
  }));
  // 标量残差的平方 = 最优分量除马氏距离外的代价 − 2·ln S + floor，S = Σ_k e^{−(m_k−m_b)/2} ∈ [1, K]，
  // 分量权重的代价 −2·ln w_k(c) ≥ 0，所以 floor = 2·ln K − min offset 保证非负
  const floor = 2 * Math.log(components.length) - Math.min(...components.map((c) => c.offset));
  const z = new Float64Array(N);
  const whitened = components.map(() => new Float64Array(N));
  const gates = new Float64Array(components.length);
  const costs = new Float64Array(components.length);
  // 上次计算时的自变量与残差：求差分雅可比时每次只扰动一个参数，与这根手指无关的扰动直接沿用
  const lastZ = new Float64Array(N).fill(NaN);
  const last = new Float64Array(D + 1);

  return {
    count: D + 1,
    write: (p, out, start) => {
      z.set(priorCondition(finger, p, GLOBAL_PARAMS));
      for (let j = 0; j < D; j++) z[C + j] = p[GLOBAL_PARAMS + indices[j]];
      if (z.every((v, i) => v === lastZ[i])) {
        out.set(last, start);
        return;
      }
      components.forEach((c, k) => {
        gates[k] = c.gate;
        costs[k] = c.offset;
        for (let i = 0; i < N; i++) {
          let r = 0;
          for (let j = 0; j <= i; j++) r += c.whiten[i * N + j] * (z[j] - c.mean[j]);
          whitened[k][i] = r;
          if (i < C) gates[k] += r * r;
          else costs[k] += r * r;
        }
      });
      // 给定 c 时各分量的权重 w_k(c) = e^{−gate_k/2} / Σ，以 −2·ln w_k(c) 计入代价
      const gateSum = logSumExp(gates);
      let best = 0;
      for (let k = 0; k < costs.length; k++) {
        gates[k] += 2 * gateSum;
        costs[k] += gates[k];
        if (costs[k] < costs[best]) best = k;
      }
      const sum = logSumExp(costs) + costs[best] / 2;
      last.set(whitened[best].subarray(C));
      last[D] = Math.sqrt(components[best].offset + gates[best] - 2 * sum + floor);
      lastZ.set(z);
      out.set(last, start);
    },
  };
}

/** ln Σ_k e^{−cost_k/2}（先提出最小的代价，避免下溢） */
function logSumExp(costs: Float64Array): number {
  const min = Math.min(...costs);
  let sum = 0;
  for (const cost of costs) sum += Math.exp(-(cost - min) / 2);
  return Math.log(sum) - min / 2;
}

/**
 * 时序先验：手在相邻两帧之间只能移动有限的量，解不应离上一帧太远。
 * 每个参数的允许变化量 = 典型运动速度 × 两帧间隔，帧率变化时自动适配。
 * 能压住单帧识别噪声带来的抖动，也能防止深度含糊时手指在两种姿势之间来回跳；
 * 真实的大幅运动会被关键点残差拉过去（只是代价稍高）。刚检测到手时没有上一帧，不启用。
 */
export class TemporalPrior implements Prior {
  readonly count: number;
  private readonly previous: Float64Array;
  private readonly sigma: Float64Array;
  private active = false;

  constructor(private readonly layout: ParamLayout) {
    this.count = layout.size;
    this.previous = new Float64Array(layout.size);
    this.sigma = new Float64Array(layout.size);
  }

  /** 以 params 为上一帧的解（手腕旋转参数为相对上一帧朝向的增量，上一帧即 0），elapsed 为距上一帧的秒数 */
  follow(params: Float64Array, elapsed: number): void {
    const dt = frameInterval(elapsed);
    this.previous.set(params);
    this.previous.fill(0, 0, 3);
    for (let i = 0; i < this.layout.size; i++) {
      const speed = i < 3 ? ROTATION_SPEED : i < GLOBAL_PARAMS ? TRANSLATION_SPEED : JOINT_SPEED;
      this.sigma[i] = speed * dt;
    }
    this.active = true;
  }

  disable(): void {
    this.active = false;
  }

  write(p: Float64Array, out: Float64Array, start: number): void {
    for (let i = 0; i < this.count; i++) out[start + i] = this.active ? (p[i] - this.previous[i]) / this.sigma[i] : 0;
  }
}

// ── 时序先验：典型运动速度（弧度/秒、米/秒）与两帧间隔的取值范围（秒） ──
const ROTATION_SPEED = 6;
export const TRANSLATION_SPEED = 1;
const JOINT_SPEED = 8;
const MIN_INTERVAL = 1 / 60;
const MAX_INTERVAL = 0.2;

/** 时序先验所用的两帧间隔（秒）：限制在合理范围内，丢帧或同一帧重复求解时不至于过松或过紧 */
export const frameInterval = (elapsed: number): number => Math.min(Math.max(elapsed, MIN_INTERVAL), MAX_INTERVAL);
