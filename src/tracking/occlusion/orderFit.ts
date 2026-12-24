import { Vector3 } from 'three';
import { JOINT_COUNT, LANDMARK_JOINTS } from '../../hand/skeleton';
import type { FitConstraint, HandFitter } from '../HandFitter';
import type { HandObservation } from '../geometry';
import { LANDMARK_NOISE } from '../landmarks';
import type { Girth } from '../../hand/girth';
import { at, segmentPairs, type Pair } from './segments';

export type Decide = (obs: HandObservation, pair: Pair) => number;

const planeNoise = (i: number) => LANDMARK_NOISE[i].plane;

// 两段上的插值点各自带有定位误差。近似端点误差独立，沿画面每轴传播方差。
function projectionNoise({ b, t, s }: Pair) {
  return Math.hypot((1 - t) * planeNoise(3), t * planeNoise(4), (1 - s) * planeNoise(b), s * planeNoise(b + 1));
}

type Observation = Pair & { sign: number; sigma: number };

export function orderEvidence(obs: HandObservation, widths: Girth[], decide?: Decide) {
  return segmentPairs(obs, widths).filter(p => p.ratio < 1).map(p => ({
    ...p, sign: decide?.(obs, p) ?? 0, sigma: projectionNoise(p),
  }));
}

// 骨段中心线相交或至少两段同向、重叠量超过各自定位噪声时才启动。
// 连续帧仍须有同向投票，分开或失去证据后清除记忆。
export function supported(pairs: Observation[], previous: Map<number, number>) {
  const next = new Map<number, number>();
  for (const p of pairs) {
    if (!p.sign || next.has(p.finger)) continue;
    const same = pairs.filter(q => q.finger === p.finger && q.sign === p.sign);
    if (previous.get(p.finger) === p.sign || same.some(q => q.ratio === 0)
      || same.filter(q => q.width * (1 - q.ratio) > q.sigma).length >= 2) {
      next.set(p.finger, p.sign);
    }
  }
  return next;
}

export function orderConstraint(
  fit: HandFitter, obs: HandObservation, pairs: Observation[], direction: (pair: Observation) => number,
) {
  const active = pairs.flatMap(pair => {
    const { b, t, s, ratio, width, finger, sigma } = pair;
    const sign = direction(pair);
    if (!sign) return [];
    // 相切所需的最小深度差。画面内保留交叠点的相对位置，防止挪开指尖来消除重叠。
    const dz = width * Math.sqrt(1 - ratio ** 2);
    const delta = at(obs.points, 3, t).sub(at(obs.points, b, s)).multiplyScalar(obs.depth);
    return [{ b, t, s, finger, dz, sign, delta, sigma }];
  });
  if (!active.length) return;
  const joints = Array.from({ length: JOINT_COUNT }, () => new Vector3());
  const applyConstraint: FitConstraint = core => {
    const n = core.residualCount;
    const a = new Vector3(), c = new Vector3();
    return {
      lower: core.lower, upper: core.upper, residualCount: n + 3 * active.length,
      residuals(p, out) {
        core.residuals(p, out.subarray(0, n));
        fit.cameraJoints(p, joints);
        for (const [i, r] of active.entries()) {
          const j = n + 3 * i;
          a.lerpVectors(joints[LANDMARK_JOINTS[3]], joints[LANDMARK_JOINTS[4]], r.t);
          c.lerpVectors(joints[LANDMARK_JOINTS[r.b]], joints[LANDMARK_JOINTS[r.b + 1]], r.s);
          out[j] = Math.max(0, r.dz - r.sign * (a.z - c.z)) / 0.001;
          out[j + 1] = ((c.x / c.z - a.x / a.z) * obs.depth - r.delta.x) / r.sigma;
          out[j + 2] = ((c.y / c.z - a.y / a.z) * obs.depth - r.delta.y) / r.sigma;
        }
      },
    };
  };
  return { applyConstraint, active };
}
