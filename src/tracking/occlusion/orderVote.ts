import { Vector3 } from 'three';
import type { HandObservation } from '../geometry';
import type { Pair } from './segments';

// 只比较两段指骨的相对形状。消去平移和画面内旋转，不输入手势、指名和照片编号。
export function feature({ points, depth }: HandObservation, { b }: Pair) {
  const up = points[9].clone().sub(points[0]);
  const length = Math.hypot(up.x, up.y);
  if (!length) return null;
  const tips = [points[3], points[4], points[b], points[b + 1]];
  const center = tips.reduce((sum, p) => sum.add(p), new Vector3()).divideScalar(tips.length);
  return tips.flatMap(p => {
    const { x, y, z } = p.clone().sub(center);
    return [(up.y * x - up.x * y) * depth / length, (up.x * x + up.y * y) * depth / length, z];
  });
}

export interface OrderModel {
  scale: number[];
  weights: number[][];
  signs: number[];
}

export function orderVote({ scale, weights, signs }: OrderModel) {
  const k = 5;
  // 仅保留最近 k 个，等距时保留训练集顺序。避免每个交点都给整个样本库排序。
  const distances = new Float64Array(k);
  const votes = new Int8Array(k);
  return (obs: HandObservation, pair: Pair) => {
    const x = feature(obs, pair);
    if (!x) return 0;
    for (let i = 0; i < x.length; i++) x[i] *= scale[i];
    distances.fill(Infinity);
    for (let i = 0; i < weights.length; i++) {
      const row = weights[i];
      let d = 0;
      for (let j = 0; j < x.length && d < distances[k - 1]; j++) d += (row[j] - x[j]) ** 2;
      if (d >= distances[k - 1]) continue;
      let at = k - 1;
      while (at > 0 && d < distances[at - 1]) {
        distances[at] = distances[at - 1];
        votes[at] = votes[at - 1];
        at--;
      }
      distances[at] = d;
      votes[at] = signs[i];
    }
    return votes.every(v => v === votes[0]) ? votes[0] : 0;
  };
}
