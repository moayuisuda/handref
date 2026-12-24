import { fingerAngles } from '../../src/hand/joints';
import { FINGERS } from '../../src/hand/skeleton';
import { solveLeastSquares, type LeastSquaresProblem } from '../../src/math/leastSquares';
import type { HandFitter } from '../../src/tracking/HandFitter';
import type { HandObservation } from '../../src/tracking/geometry';
import { GLOBAL_PARAMS } from '../../src/tracking/handParams';
import type { Girth } from '../../src/hand/girth';
import type { Pair } from '../../src/tracking/occlusion/segments';
import { orderConstraint, orderEvidence, supported, type Decide } from '../../src/tracking/occlusion/orderFit';

export interface Choice { finger: number; sign: 1 | -1 }
interface Options {
  decide?: Decide;
  evidence?: 'any' | 'clear' | 'supported';
}

const offsets = FINGERS.map(f => fingerAngles(f).map(i => GLOBAL_PARAMS + i));

// 只为参与交叠的手指求雅可比。每次依旧用整手残差计分，保留手指间的先验和碰撞约束。
function refineFingers(problem: LeastSquaresProblem, full: Float64Array, fingers: Set<number>) {
  const indices = [...fingers].flatMap(i => offsets[i]);
  const select = (v: Float64Array) => Float64Array.from(indices, i => v[i]);
  const insert = (x: Float64Array) => indices.forEach((i, j) => { full[i] = x[j]; });
  const local = select(full);
  solveLeastSquares({
    lower: select(problem.lower), upper: select(problem.upper), residualCount: problem.residualCount,
    residuals(x, out) {
      insert(x);
      problem.residuals(full, out);
    },
  }, local, 12); // 与 HandFitter 的热启动迭代预算相同
  // 最后一次试探可能被拒绝，只写回求解器接受的参数。
  insert(local);
}

// 每条连续轨迹使用一个实例。手动选择只在指定手指仍与拇指交叠期间有效。
export function orderConstraints(widths: Girth[], { decide, evidence = 'any' }: Options = {}) {
  let choice: Choice | undefined;
  let previous = new Map<number, number>();
  return (fit: HandFitter, obs: HandObservation, event?: Choice, imageVote?: (pair: Pair) => number) => {
    if (event) choice = event;
    if (!decide && !choice) return;
    const pairs = orderEvidence(obs, widths, decide);
    if (!pairs.some(p => p.finger === choice?.finger)) choice = undefined;
    if (evidence === 'supported') previous = supported(pairs, previous);
    // 只补充尚未确认的方向，且同指各节的非零近邻票必须一致。
    const confirmed = new Map<number, number>();
    if (imageVote) {
      for (const finger of new Set(pairs.map(p => p.finger))) {
        if (previous.has(finger)) continue;
        const same = pairs.filter(p => p.finger === finger);
        const votes = new Set(same.map(p => p.sign).filter(Boolean));
        if (votes.size !== 1) continue;
        const vote = imageVote(same[0]);
        if (votes.has(vote)) confirmed.set(finger, vote);
      }
    }
    return orderConstraint(fit, obs, pairs, pair => {
      const { finger } = pair;
      const override = choice?.finger === finger ? choice.sign : confirmed.get(finger);
      const sign = override ?? pair.sign;
      if (!sign) return 0;
      if (!override && evidence === 'clear' && !pairs.some(p => p.finger === finger && p.ratio <= 0.5)) return 0;
      if (!override && evidence === 'supported' && previous.get(finger) !== sign) return 0;
      return sign;
    });
  };
}

// 离线对照保留旧的两步求解，便于用同一组遮挡判断复现局部修正造成的姿态跳变。
export function orderRefiner(widths: Girth[], { local, ...options }: Options & { local?: boolean } = {}) {
  const constraints = orderConstraints(widths, options);
  return (fit: HandFitter, obs: HandObservation, event?: Choice) => {
    const order = constraints(fit, obs, event);
    if (!order) return;
    const problem = order.applyConstraint(fit.objective);
    if (local) refineFingers(problem, fit.solution, new Set([0, ...order.active.map(r => r.finger)]));
    else solveLeastSquares(problem, fit.solution, 60);
    fit.commit();
  };
}
