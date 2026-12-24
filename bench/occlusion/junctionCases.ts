// 从相同的初始姿态独立拟合，比较启用和关闭原图轮廓后的手模可见结果。
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Vector3 } from 'three';
import { createPose } from '../../src/hand/pose';
import { junctionVote } from './junction';
import { createInitialState } from '../../src/state';
import { HandFitter } from '../../src/tracking/HandFitter';
import { parseRecording } from '../../src/tracking/TrackingRecorder';
import { mirrorObservation, observeHand, webcamFocal, type HandObservation } from '../../src/tracking/geometry';
import { visibility } from './contour';
import { asset, overlaps, span, widths, type Pair } from './fit';
import { dir, freiCases } from './freiCases';
import { orderPrior } from './orderPrior';
import { orderConstraints } from './orderFit';

const root = process.argv[1];
const decide = orderPrior(root);
const fit = new HandFitter(asset);
const pose = createPose(asset.rig);
const render = visibility(asset, 1280, 720, createInitialState('zh').boniness);

function evaluate(obs: HandObservation, pair: Pair, focal: number, points: number[][], file: string) {
  const buf = execFileSync('python3', ['bench/occlusion/decode.py', file], { maxBuffer: 4 * 1024 * 1024 });
  const width = buf.readUInt32LE(0), height = (buf.length - 4) / (4 * width);
  const image = points.map(([x, y]) => ({ x, y }));
  const read = (x: number, y: number, size: number) => {
    const data = new Uint8ClampedArray(size * size * 4);
    for (let j = 0; j < size; j++) {
      if (y + j < 0 || y + j >= height) continue;
      const start = (y + j) * width;
      data.set(buf.subarray(4 + 4 * (start + Math.max(0, x)), 4 + 4 * (start + Math.min(width, x + size))),
        4 * (j * size + Math.max(0, -x)));
    }
    return data;
  };
  function visible(useImage: boolean) {
    fit.reset();
    const constrain = orderConstraints(widths, { decide, evidence: 'supported' });
    const vote = useImage ? (p: Pair) => junctionVote(read, image, p, widths, focal / obs.depth) : undefined;
    fit.solve(obs, 0, constrain(fit, obs, undefined, vote)?.applyConstraint);
    const candidate = { pose: fit.pose(pose).map(q => q.toArray()), position: fit.handCenter(new Vector3()).toArray() };
    return render(candidate, focal, pair.finger).order;
  }
  return { base: visible(false), result: visible(true) };
}

function report(dataset: string, rows: { index: number; order: number; base: number; result: number }[]) {
  const correct = rows.filter(r => r.result === r.order);
  const back = rows.filter(r => r.order < 0);
  console.log({
    dataset, total: rows.length, base: rows.filter(r => r.base === r.order).length, correct: correct.length,
    back: [back.filter(r => r.result === r.order).length, back.length],
    fixed: correct.filter(r => r.base !== r.order).map(r => r.index),
    lost: rows.filter(r => r.result !== r.order && r.base === r.order).map(r => r.index),
  });
}

const hg = join(root, 'hagrid');
const labels: { path: string; finger: number; order: number | null }[] = JSON.parse(readFileSync(join(hg, 'truth.json'), 'utf8'));
const frames = parseRecording(JSON.parse(readFileSync(join(hg, 'detections.json'), 'utf8')));
const hagrid = frames.flatMap(({ frame }, index) => {
  const { path, finger, order } = labels[index];
  const hand = frame.hands[0];
  if (!order || !hand) return [];
  const focal = webcamFocal(frame.width, frame.height);
  const raw = observeHand(hand, frame.width, frame.height, span, focal);
  const obs = hand.side === 'right' ? raw : mirrorObservation(raw);
  const pair = overlaps(obs).find(p => p.finger === finger)!;
  const points = hand.image.map(p => [p.x, p.y]);
  return [{ index, order, ...evaluate(obs, pair, focal, points, join(hg, path)) }];
});
report('HaGRID', hagrid);
const frei = freiCases().map(({ index, focal, obs, pair, dz, camera }) => {
  const points = obs.points.map(p => [camera[0][2] + p.x * focal, camera[1][2] - p.y * focal]);
  const path = join(dir, 'rgb', String(index).padStart(8, '0') + '.jpg');
  return { index, order: Math.sign(dz), ...evaluate(obs, pair, focal, points, path) };
});
report('FreiHAND', frei);
