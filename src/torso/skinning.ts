import { Matrix4, Vector3 } from 'three';
import type { Subdivision } from '../math/subdivide';
import { TORSO_JOINT_COUNT, type TorsoFrames } from './skeleton';

const offset = new Vector3();

/** 由下装网格提取的支撑点与接触点，静姿坐标后依次为关节编号及权重。 */
export function skinPoint({ figure, q, p }: TorsoFrames, point: number[], out: Vector3): Vector3 {
  out.set(0, 0, 0);
  for (let k = 3; k < point.length; k += 2) {
    const joint = point[k];
    offset.fromArray(point).sub(figure.rest[joint]).applyQuaternion(q[joint]).add(p[joint]);
    out.addScaledVector(offset, point[k + 1]);
  }
  return out;
}

/** 每个点的蒙皮关节与权重个数 */
export const INFLUENCES = 4;

/**
 * 线性混合蒙皮：绑定姿态下的点按各自的骨骼权重（每点 INFLUENCES 个）跟随当前姿态。
 * 人台网格与衣服共用（两者都绑定在版型姿态上）
 */
export class LinearBlendSkin {
  private readonly inverse: Matrix4[];
  private readonly matrices = Array.from({ length: TORSO_JOINT_COUNT }, () => new Matrix4());
  /** 各骨骼从上一次 setPose 到这一次的移动 */
  private readonly steps = Array.from({ length: TORSO_JOINT_COUNT }, () => new Matrix4());

  constructor(
    bind: TorsoFrames,
    private readonly joints: ArrayLike<number>,
    private readonly weights: ArrayLike<number>,
  ) {
    this.inverse = bind.q.map((q, j) => new Matrix4().compose(bind.p[j], q, ONE).invert());
  }

  /** 蒙皮矩阵 = 当前位姿 × 绑定位姿的逆 */
  setPose(frames: TorsoFrames): this {
    for (let j = 0; j < TORSO_JOINT_COUNT; j++) {
      const from = this.steps[j].copy(this.matrices[j]).invert();
      this.matrices[j].compose(frames.p[j], frames.q[j], ONE).multiply(this.inverse[j]);
      from.premultiply(this.matrices[j]);
    }
    return this;
  }

  /**
   * 第 i 个点在绑定姿态下的 (x, y, z) 变换到当前姿态，写入 out[o..o+2]。
   * direction 为真时按方向变换（只旋转、不平移，结果未归一化），用于法线
   */
  apply(i: number, x: number, y: number, z: number, direction: boolean, out: Float32Array, o: number): void {
    this.blend(this.matrices, i, x, y, z, direction ? 0 : 1, out, o);
  }

  /** 第 i 个点上一姿态时在 (x, y, z)，随骨骼移动到当前姿态的位移，写入 out[o..o+2] */
  carry(i: number, x: number, y: number, z: number, out: Float32Array, o: number): void {
    this.blend(this.steps, i, x, y, z, 1, out, o);
    out[o] -= x;
    out[o + 1] -= y;
    out[o + 2] -= z;
  }

  private blend(matrices: Matrix4[], i: number, x: number, y: number, z: number, t: number, out: Float32Array, o: number): void {
    let ox = 0, oy = 0, oz = 0;
    for (let k = 0; k < INFLUENCES; k++) {
      const w = this.weights[i * INFLUENCES + k];
      if (w === 0) continue;
      const e = matrices[this.joints[i * INFLUENCES + k]].elements;
      ox += w * (e[0] * x + e[4] * y + e[8] * z + t * e[12]);
      oy += w * (e[1] * x + e[5] * y + e[9] * z + t * e[13]);
      oz += w * (e[2] * x + e[6] * y + e[10] * z + t * e[14]);
    }
    out[o] = ox;
    out[o + 1] = oy;
    out[o + 2] = oz;
  }
}

/** 各点的蒙皮关节与权重（每点 INFLUENCES 个） */
export interface SkinWeights {
  joints: Uint16Array;
  weights: Float32Array;
}

/** 网格细分后各点的蒙皮：原顶点的权重按细分表加权，保留最大的 INFLUENCES 个 */
export function refineSkin({ count, start, source, weight }: Subdivision, { joints, weights }: SkinWeights): SkinWeights {
  const out = { joints: new Uint16Array(count * INFLUENCES), weights: new Float32Array(count * INFLUENCES) };
  const total = new Float64Array(TORSO_JOINT_COUNT);
  for (let v = 0; v < count; v++) {
    total.fill(0);
    for (let k = start[v]; k < start[v + 1]; k++) {
      for (let i = source[k] * INFLUENCES; i < (source[k] + 1) * INFLUENCES; i++) total[joints[i]] += weight[k] * weights[i];
    }
    const kept = [...total.keys()].sort((a, b) => total[b] - total[a]).slice(0, INFLUENCES);
    const sum = kept.reduce((s, j) => s + total[j], 0);
    kept.forEach((j, k) => {
      out.joints[v * INFLUENCES + k] = j;
      out.weights[v * INFLUENCES + k] = total[j] / sum;
    });
  }
  return out;
}

const ONE = new Vector3(1, 1, 1);
