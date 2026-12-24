import { readFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { Vector3 } from 'three';
import { mirrorObservation, observeHand } from '../../src/tracking/geometry';
import { parseRecording } from '../../src/tracking/TrackingRecorder';
import { overlaps, span } from './fit';
import { label } from './samples';
import { feature, orderVote, type OrderModel } from '../../src/tracking/occlusion/orderVote';

interface OrderSample { x: number[]; sign: number }

// 仅供离线研究。按原始姿势编号划分，不把同一姿势的不同背景分到两侧。
export function orderSamples(root: string) {
  const read = (name: string) => JSON.parse(readFileSync(join(root, name + '.json'), 'utf8'));
  const paths: { path: string }[] = read('whole-detections/truth');
  const frames = parseRecording(read('whole-detections/detections'));
  const cameras: number[][][] = read('training_K');
  const xyz: number[][][] = read('training_xyz');
  const bank: OrderSample[] = [];
  if (paths.length !== frames.length) throw new Error('检测缓存与照片列表不一致');
  for (const [i, { frame }] of frames.entries()) {
    const hand = frame.hands[0], path = paths[i].path;
    if (!hand || !path.includes('/training/rgb/')) continue;
    const index = Number(basename(path, '.jpg')) % xyz.length;
    if (index >= 0.85 * xyz.length) continue;
    const focal = cameras[index][0][0];
    const obs = observeHand(hand, frame.width, frame.height, span, focal);
    const points = xyz[index].map(p => new Vector3().fromArray(p));
    for (const pair of overlaps(obs)) {
      const dz = label(points, pair, focal);
      const x = feature(hand.side === 'right' ? obs : mirrorObservation(obs), pair);
      if (x && dz !== null) bank.push({ x, sign: Math.sign(dz) });
    }
  }
  return bank;
}

// 在训练时完成尺度归一化，实时判断只计算标准化空间的平方距离。
export function trainOrderModel(bank: OrderSample[]): OrderModel {
  const variance = bank[0].x.map((_, j) => {
    const mean = bank.reduce((s, r) => s + r.x[j], 0) / bank.length;
    return bank.reduce((s, r) => s + (r.x[j] - mean) ** 2, 0) / bank.length;
  });
  const scale = variance.map(v => 1 / Math.sqrt(v));
  return {
    scale,
    weights: bank.map(r => r.x.map((v, j) => Math.fround(v * scale[j]))),
    signs: bank.map(r => r.sign),
  };
}

export function orderPrior(root: string) {
  return orderVote(trainOrderModel(orderSamples(root)));
}
