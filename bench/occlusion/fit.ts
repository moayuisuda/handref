import { Vector3 } from 'three';
import { measureGirth } from '../../src/hand/girth';
import { createPose } from '../../src/hand/pose';
import { CENTER_JOINTS, CENTER_RATIO, JOINT_COUNT, LANDMARK_JOINTS } from '../../src/hand/skeleton';
import { solveLeastSquares, type LeastSquaresProblem } from '../../src/math/leastSquares';
import { palmSpan, type HandObservation } from '../../src/tracking/geometry';
import { restLandmarks } from '../../src/tracking/landmarks';
import { HandFitter } from '../../src/tracking/HandFitter';
import { loadTestAsset } from '../../test/assets';

export { at, type Pair } from '../../src/tracking/occlusion/segments';
import { segmentPairs, type Pair } from '../../src/tracking/occlusion/segments';

export const asset = await loadTestAsset();
export const span = palmSpan(restLandmarks(asset.rig));
export const widths = measureGirth(asset);

// 保持原评测口径，每根长指只计投影最接近的一段。
export function overlaps(o: HandObservation) {
  return segmentPairs(o, widths).filter((p, i, all) => all.findIndex(q => q.finger === p.finger) === i);
}

const joints = Array.from({ length: JOINT_COUNT }, () => new Vector3());
// 拟合器采用朝镜头为正的 z 轴。两候选和基线都在同一对指段、同一比例处读数。
export function depth(fit: HandFitter, p: Float64Array, { b, t, s }: Pair) {
  fit.cameraJoints(p, joints);
  const z = (i: number, u: number) => (1 - u) * joints[LANDMARK_JOINTS[i]].z + u * joints[LANDMARK_JOINTS[i + 1]].z;
  return z(3, t) - z(b, s);
}

// 先记录原拟合器的结果，分别从这个解出发，保持现有的关节范围、姿态先验和不穿插项。
export function candidates(fit: HandFitter, pair: Pair) {
  const { width } = pair;
  const problem = fit.objective;
  const residual = new Float64Array(problem.residualCount);
  const start = fit.solution.slice();
  problem.residuals(start, residual);
  const baseline = depth(fit, start, pair);
  // 同一起点、同样迭代预算、同样的原始拟合项。仅改变重叠处的前后顺序。
  function solve(sign: number) {
    const order: LeastSquaresProblem = {
      lower: problem.lower, upper: problem.upper, residualCount: residual.length + 1,
      residuals(p, out) {
        problem.residuals(p, out.subarray(0, residual.length));
        out[residual.length] = Math.max(0, width - sign * depth(fit, p, pair)) / 0.001;
      },
    };
    const p = start.slice();
    solveLeastSquares(order, p, 60);
    problem.residuals(p, residual);
    const dz = depth(fit, p, pair);
    const cost = residual.reduce((sum, x) => sum + x * x, 0);
    // 记录姿势与相机位置，图像打分可在同一批候选上重复运行。
    fit.solution.set(p);
    const pose = fit.pose(createPose(asset.rig)).map(q => q.toArray());
    fit.solution.set(start);
    const [lo, hi] = CENTER_JOINTS;
    const position = new Vector3().lerpVectors(joints[lo], joints[hi], CENTER_RATIO).toArray();
    return { dz, cost, pose, position };
  }
  return { baseline, front: solve(1), back: solve(-1) };
}
