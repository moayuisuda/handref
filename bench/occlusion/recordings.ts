import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { LONG_FINGERS } from '../../src/hand/skeleton';
import { HandFitter } from '../../src/tracking/HandFitter';
import { mirrorObservation, observeHand } from '../../src/tracking/geometry';
import { parseRecording } from '../../src/tracking/TrackingRecorder';
import { asset, at, candidates, depth, overlaps, span } from './fit';

function median(values: number[]) {
  const sorted = values.slice().sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return (sorted[middle] + sorted[sorted.length - 1 - middle]) / 2;
}

// 单手、同一侧的连续录制。只报告前后顺序，不把预测当真值。
export function reportRecording(path: string) {
  const frames = parseRecording(JSON.parse(readFileSync(path, 'utf8')));
  const track = new HandFitter(asset);
  const residual = new Float64Array(track.objective.residualCount);
  const rows: { finger: number; ratio: number; raw: number; tracked: number; single: number; margin: number; both: boolean }[] = [];
  for (const { time, frame } of frames) {
    const [hand] = frame.hands;
    if (frame.hands.length !== 1 || hand.side !== frames[0].frame.hands[0].side) throw new Error('Expected one continuously visible hand of the same side throughout the recording.');
    const obs = observeHand(hand, frame.width, frame.height, span);
    const right = hand.side === 'right' ? obs : mirrorObservation(obs);
    track.solve(right, time);
    const pairs = overlaps(right).filter(p => p.ratio <= 1);
    if (!pairs.length) continue;
    track.objective.residuals(track.solution, residual);
    const fit = new HandFitter(asset);
    fit.solve(right, 0);
    for (const pair of pairs) {
      const { b, t, s, finger, ratio } = pair;
      const raw = at(right.points, 3, t).z - at(right.points, b, s).z;
      const tracked = depth(track, track.solution, pair);
      const { baseline, front, back } = candidates(fit, pair);
      rows.push({ finger, ratio, raw, tracked, single: baseline, margin: back.cost - front.cost, both: front.dz > 0 && back.dz < 0 });
    }
  }
  console.log(basename(path), frames.length);
  for (const limit of [0.5, 1]) LONG_FINGERS.forEach((finger, i) => {
    const group = rows.filter(r => r.finger === i + 1 && r.ratio <= limit);
    if (!group.length) return;
    const front = (key: 'raw' | 'tracked' | 'single' | 'margin') => group.filter(r => r[key] > 0).length;
    console.log({ finger, limit, overlap: group.length, rawFront: front('raw'), trackedFront: front('tracked'),
      singleFront: front('single'), both: group.filter(r => r.both).length, pairFront: front('margin'),
      rawMm: median(group.map(r => r.raw)) * 1000, trackedMm: median(group.map(r => r.tracked)) * 1000,
      costMargin: median(group.map(r => r.margin)) });
  });
}
