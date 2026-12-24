import { Vector3 } from 'three';
import { DEPTH_REFERENCE, LANDMARK_NOISE } from '../src/tracking/landmarks';

/** 生成一帧中各关键点的识别误差（米）：x、y 为画面两轴，z 为深度 */
export type LandmarkNoise = () => Vector3[];

/**
 * 固定种子的高斯噪声生成器：各关键点按标定的观测噪声（landmarks.ts，即真实识别的误差量级）取值。
 * 深度误差与识别一样成片偏：标定的是相对参照点（DEPTH_REFERENCE）的误差，沿参照点逐个累积（参照点下标更小，先生成）。
 */
export function noiseSource(seed: number): { random: () => number; noise: LandmarkNoise } {
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const gauss = () => Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
  const noise = () => {
    const errors: Vector3[] = [];
    LANDMARK_NOISE.forEach(({ plane, depth }, i) => {
      const inherited = i === 0 ? 0 : errors[DEPTH_REFERENCE[i]].z;
      errors.push(new Vector3(gauss() * plane, gauss() * plane, inherited + gauss() * depth));
    });
    return errors;
  };
  return { random, noise };
}
