// 自动判定看不到评测目标。front/back 是从第一次交叠起指定一次前后关系的干预对照。
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Vector3 } from 'three';
import { LONG_FINGERS } from '../../src/hand/skeleton';
import { createPose } from '../../src/hand/pose';
import { createInitialState } from '../../src/state';
import { HandFitter } from '../../src/tracking/HandFitter';
import { mirrorObservation, observeHand, webcamFocal } from '../../src/tracking/geometry';
import { parseRecording } from '../../src/tracking/TrackingRecorder';
import { visibility } from './contour';
import { asset, overlaps, span, widths } from './fit';
import { orderRefiner, type Choice } from './orderFit';
import { freiCases } from './freiCases';
import { orderPrior } from './orderPrior';

const [, root, ...args] = process.argv;
const frei = args[0] === '--freihand';
const compare = frei || args[0] === '--compare';
const files = compare ? args.slice(1) : args;
const read = (path: string) => JSON.parse(readFileSync(path, 'utf8'));
const manual = root === '--manual';
if (manual && !files.length) throw new Error('请指定录制文件');
const decide = manual ? undefined : orderPrior(root);
const modes = {
  base: () => orderRefiner(widths),
  auto: () => orderRefiner(widths, { decide }),
  clear: () => orderRefiner(widths, { decide, evidence: 'clear' }),
  local: () => orderRefiner(widths, { decide, evidence: 'clear', local: true }),
  supported: () => orderRefiner(widths, { decide, evidence: 'supported', local: true }),
  front: () => orderRefiner(widths),
  back: () => orderRefiner(widths),
  switch: () => orderRefiner(widths),
};
const boniness = createInitialState('zh').boniness;
const render = visibility(asset, 1280, 720, boniness);
const pose = createPose(asset.rig);
const fit = new HandFitter(asset);

function recordingCases(path: string) {
  const frames = parseRecording(read(path));
  const labels: { finger: number; order: number | null }[] = path === photos ? read(join(root, 'hagrid/truth.json')) : [];
  if (labels.length && labels.length !== frames.length) throw new Error('检测缓存与标注数量不符');
  const samples = frames.flatMap(({ frame, time }, i) => {
    const { hands, width, height } = frame;
    if (hands.length > 1) throw new Error('仅评估单手录制');
    const hand = hands[0];
    if (!hand || (labels.length && !labels[i].order)) return [];
    const focal = webcamFocal(width, height);
    const o = observeHand(hand, width, height, span, focal);
    const obs = hand.side === 'right' ? o : mirrorObservation(o);
    // 录制的评测目标是无名指，照片取人工标注。自动推断只接收观测。
    const focus = labels.length ? labels[i].finger : LONG_FINGERS.indexOf('ring') + 1;
    const pair = overlaps(obs).find(p => p.finger === focus)!;
    const start = frames[i - 1]?.frame.hands[0]?.side !== hand.side;
    return [{ i, time, obs, pair, focal, start, order: labels[i]?.order ?? 1 }];
  });
  return { samples, count: frames.length };
}

function replay({ samples, count }: ReturnType<typeof recordingCases>, continuous: boolean) {
  const rows = [];
  const first = Math.floor(count / 3), second = Math.floor(2 * count / 3);
  for (const [mode, create] of Object.entries(modes)) {
    if (compare && !['base', 'clear', 'local', 'supported'].includes(mode)) continue;
    if (manual && !['base', 'front', 'back', 'switch'].includes(mode)) continue;
    if (!manual && ['front', 'back', 'switch'].includes(mode)) continue;
    if (mode === 'switch' && !continuous) continue;
    let refine = create(), started = false;
    for (const { i, time, obs, pair, focal, start: newTrack, order } of samples) {
      if (!continuous || newTrack) {
        fit.reset();
        refine = create();
        started = false;
      }
      const focus = pair.finger;
      let event: Choice | undefined;
      if (!started && pair.ratio < 1 && (mode === 'front' || mode === 'back')) {
        event = { finger: focus, sign: mode === 'front' ? 1 : -1 };
        started = true;
      }
      if (mode === 'switch' && (i === first || i === second)) {
        event = { finger: focus, sign: i === first ? 1 : -1 };
      }
      const start = performance.now();
      fit.solve(obs, time);
      refine(fit, obs, event);
      const ms = performance.now() - start;
      const candidate = { pose: fit.pose(pose).map(q => q.toArray()), position: fit.handCenter(new Vector3()).toArray() };
      const visible = render(candidate, focal, focus);
      if (mode === 'switch' && i < first) continue;
      const expected = mode === 'switch' ? (i < second ? 1 : -1)
        : mode === 'front' ? 1 : mode === 'back' ? -1 : order;
      rows.push({ mode, i, ratio: pair.ratio, expected, ...visible, ms });
    }
  }
  const baseline = new Map(rows.filter(r => r.mode === 'base').map(r => [r.i, r.order]));
  for (const mode of Object.keys(modes)) {
    const all = rows.filter(r => r.mode === mode);
    if (!all.length) continue;
    const timing = all.map(r => r.ms).sort((a, b) => a - b);
    const score = (group: typeof all) => [group.filter(r => r.order === r.expected).length, group.length];
    console.log({ frames: count, continuous, mode, all: score(all), clear: score(all.filter(r => r.ratio <= 0.5)),
      reverse: score(all.filter(r => r.expected < 0)), noVote: all.filter(r => !r.order).length,
      lost: all.filter(r => baseline.get(r.i) === r.expected && r.order !== r.expected).map(r => r.i),
      medianMs: timing[Math.floor(timing.length / 2)], meanMs: timing.reduce((s, v) => s + v, 0) / timing.length,
      p90Ms: timing[Math.floor(timing.length * 0.9)] });
  }
}

const photos = join(root, 'hagrid/detections.json');
if (frei) {
  const samples = freiCases().map(({ index, obs, pair, focal, dz }) => ({
    i: index, time: 0, obs, pair, focal, start: true, order: Math.sign(dz),
  }));
  replay({ samples, count: samples.length }, false);
} else if (!files.length || compare) replay(recordingCases(photos), false);
for (const path of files) {
  const cases = recordingCases(path);
  replay(cases, true);
  if (!manual && !compare) replay(cases, false);
}
