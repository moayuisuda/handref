import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { asset } from './fit';
import { renderer, score, SIZE } from './contour';

import { cases, dir } from './photos';

const frameSize = SIZE * SIZE;
const input = cases.map(({ index }) => readFileSync(join(dir, 'rgb', String(index).padStart(8, '0') + '.jpg')));
const gray = execFileSync('ffmpeg', [
  '-v', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-i', 'pipe:0', '-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1',
], { input: Buffer.concat(input), maxBuffer: (cases.length + 1) * frameSize });
if (gray.length !== frameSize * cases.length) throw new Error('Image dimensions or count do not match the annotations.');
const photo = (i: number) => gray.subarray(i * frameSize, (i + 1) * frameSize);
const render = renderer(asset);
const predictions = cases.map((sample, i) => {
  const { index, baseline, front, back, width, finger, dz } = sample;
  const a = render(sample, front), b = render(sample, back);
  const both = front.dz > 0 && back.dz < 0;
  const comparable = both && a.length > 0 && b.length > 0;
  const vote = (j: number) => score(a, photo(j), width)! - score(b, photo(j), width)!;
  const base = baseline > 0;
  const fit = both ? front.cost < back.cost : base;
  const edge = comparable ? vote(i) : 0;
  // 负对照：固定检测和两份候选，依次换成其余照片。没有可比边时保留原输出。
  let shuffled = 0;
  if (comparable) {
    for (let j = 0; j < cases.length; j++) {
      if (i === j) continue;
      const diff = vote(j);
      if ((diff === 0 ? base : diff > 0) === (dz > 0)) shuffled++;
    }
  }
  return { index, finger, actual: dz > 0, base, fit, both, comparable, margin: back.cost - front.cost,
    vote: Math.sign(edge), edge: edge === 0 ? base : edge > 0,
    shuffled: comparable ? shuffled / (cases.length - 1) : Number(base === (dz > 0)) };
});

// 将照片按编号顺序分成五块，校准每个测试块时只使用其余四块。
// 拟合代价以 -2 log P 计，轮廓方向作为一份额外观测，按经验似然比加分。
// 这是条件独立近似，不能将结果当作单帧前后顺序的真实概率。
const fold = (i: number) => Math.floor(5 * i / predictions.length);
const rows = predictions.map((item, i) => {
  const others = predictions.filter((p, j) => p.vote && fold(j) !== fold(i));
  const likelihood = (front: boolean) => {
    const group = others.filter(p => p.actual === front);
    return (1 + group.filter(p => p.vote === item.vote).length) / (2 + group.length);
  };
  const evidence = item.vote ? 2 * Math.log(likelihood(true) / likelihood(false)) : 0;
  return { ...item, fused: item.both ? item.margin + evidence > 0 : item.base };
});

function report(group: string, samples: typeof rows) {
  const count = (f: (s: typeof rows[number]) => boolean) => samples.filter(f).length;
  const result = (key: 'base' | 'fit' | 'edge' | 'fused') => ({
    correct: count(s => s[key] === s.actual),
    fixed: count(s => s[key] === s.actual && s.base !== s.actual),
    broken: count(s => s[key] !== s.actual && s.base === s.actual),
  });
  console.log(JSON.stringify({ group, n: samples.length, front: count(s => s.actual), both: count(s => s.both),
    comparable: count(s => s.comparable), base: result('base').correct, fit: result('fit'), edge: result('edge'), fused: result('fused'),
    changedByEdge: count(s => s.fit !== s.fused),
    shuffled: +samples.reduce((sum, s) => sum + s.shuffled, 0).toFixed(2) }));
}

report('All cases', rows);
report('Thumb in front', rows.filter(s => s.actual));
report('Thumb behind', rows.filter(s => !s.actual));
report('Ring or little finger', rows.filter(s => s.finger >= 3));
report('无名指或小指且拇指在前', rows.filter(s => s.finger >= 3 && s.actual));
report('都有可见边界', rows.filter(s => s.comparable));
report('都有边界且与无名指或小指交叠', rows.filter(s => s.comparable && s.finger >= 3));
