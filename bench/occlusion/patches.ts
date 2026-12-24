import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Vector3 } from 'three';
import { cases } from './photos';
import { orderSummary, trainingPairs } from './samples';

const root = process.argv[1];
const read = (name: string): number[][][] => JSON.parse(readFileSync(join(root, name), 'utf8'));
const cameras = read('training_K.json');
const truth = read('training_xyz.json');
const train = [];

// 训练照片没有检测缓存。用标注投影生成输入，训练时扰动线段模拟定位误差。
// 同一姿势的所有背景变体共用这份标注，按原始编号划分训练和验证。
for (const [index, xyz] of truth.entries()) {
  const p = xyz.map(v => new Vector3().fromArray(v));
  for (const row of trainingPairs(p, cameras[index])) train.push({ index, ...row });
}
const test = cases.map(({ focal: _focal, front, back, ...row }) => ({
  ...row, ...orderSummary(front, back),
}));
writeFileSync(join(root, 'patches.json'), JSON.stringify({ count: truth.length, train, test }));
console.log({ train: train.length, test: test.length });
