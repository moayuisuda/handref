import { ANGLE_COUNT, ANGLE_LOWER, ANGLE_UPPER, JOINT_DOFS, angleOffset, type JointDofs } from '../hand/joints';

/**
 * 拟合参数向量的布局与取值范围：[手腕旋转向量(3), 手腕关键点位置(3), 关节角度…]。
 * 关节角度部分即 joints.ts 的关节角度（自由度与活动范围与预设、手动微调共用），整体平移 GLOBAL_PARAMS 位。
 */

/** 全局参数：手腕旋转向量 3 + 手腕关键点（landmarks.ts）位置 3 */
export const GLOBAL_PARAMS = 6;
/** 手腕关键点离镜头的最近距离（米） */
const MIN_DEPTH = 0.05;

export interface ParamLayout {
  /** 各关节的自由度，offset 为在参数向量中的下标 */
  readonly dofs: readonly JointDofs[];
  /** 参数总数 */
  readonly size: number;
  readonly lower: Float64Array;
  readonly upper: Float64Array;
  /** 关节第一个自由度在参数向量中的下标 */
  offsetOf(joint: number): number;
}

export function buildParamLayout(): ParamLayout {
  const size = GLOBAL_PARAMS + ANGLE_COUNT;
  const lower = new Float64Array(size).fill(-Infinity);
  const upper = new Float64Array(size).fill(Infinity);
  // 手腕旋转向量各分量 ±180°；手腕须在镜头前方（相机朝 -Z）
  lower.fill(-Math.PI, 0, 3);
  upper.fill(Math.PI, 0, 3);
  upper[5] = -MIN_DEPTH;
  lower.set(ANGLE_LOWER, GLOBAL_PARAMS);
  upper.set(ANGLE_UPPER, GLOBAL_PARAMS);

  return {
    dofs: JOINT_DOFS.map((d) => ({ ...d, offset: d.offset + GLOBAL_PARAMS })),
    size,
    lower,
    upper,
    offsetOf: (joint) => angleOffset(joint) + GLOBAL_PARAMS,
  };
}
