// 单张照片或按相机分组的连续帧。标注只参与计分，缺标注的帧也参与追踪。
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { Vector3 } from 'three';
import { observeHand, mirrorObservation, webcamFocal } from '../../src/tracking/geometry';
import { HandFitter } from '../../src/tracking/HandFitter';
import { parseRecording } from '../../src/tracking/TrackingRecorder';
import { asset, candidates, overlaps, span } from './fit';
import { depthEvidence, label, orderSummary, patch } from './samples';

type Truth = { path: string } & ({ camera: number[][]; xyz: number[][] | null } | { finger: number; order: number | null });
const root = process.argv[1];
const sequence = process.argv[2] === '--sequence';
const recording = process.argv[2] === '--recording';
const read = (name: string) => JSON.parse(readFileSync(join(root, name + '.json'), 'utf8'));
const truth: Truth[] = recording ? [] : read('truth');
const frames = parseRecording(recording ? JSON.parse(readFileSync(process.argv[3], 'utf8')) : read('detections'));
const fit = new HandFitter(asset);
function adjacent(a: Truth, b: Truth) {
  const id = (r: Truth) => Number(/image(\d+)\.jpg$/.exec(r.path)![1]);
  return dirname(a.path) === dirname(b.path) && id(b) - id(a) === 18;
}

let track = 0;
const rows = [];
for (const [index, { time, frame }] of frames.entries()) {
  if (recording && frame.hands.length > 1) throw new Error('仅评估单手录制');
  const hand = frame.hands[0];
  if (!hand) continue;
  const ref = truth[index];
  // InterHand 5 fps 分卷相邻帧号差 18。换相机、断帧或换手时重置。
  const sameHand = frames[index - 1]?.frame.hands[0]?.side === hand.side;
  if (sequence || recording) {
    if (!sameHand || (sequence && !adjacent(truth[index - 1], ref))) {
      fit.reset();
      track++;
    }
  } else {
    fit.reset();
    if ('order' in ref && ref.order === null) continue;
  }
  const { width, height } = frame;
  const focal = ref && 'camera' in ref ? ref.camera[0][0] : webcamFocal(width, height);
  const camera = ref && 'camera' in ref ? ref.camera : [[focal, 0, width / 2], [0, focal, height / 2]];
  // observeHand 假设主点在画面中心。已知相机内参时先将像素换到相同坐标系。
  const image = hand.image.map(p => new Vector3(
    p.x - camera[0][2] + width / 2, (p.y - camera[1][2]) * focal / camera[1][1] + height / 2, p.z,
  ));
  const obs = observeHand({ ...hand, image }, width, height, span, focal);
  fit.solve(hand.side === 'right' ? obs : mirrorObservation(obs), sequence ? index * 200 : time);
  for (const pair of overlaps(obs)) {
    const evidence = depthEvidence(obs, pair);
    const row = { index, finger: pair.finger, b: pair.b, track, ratio: pair.ratio, ...evidence };
    if (pair.ratio > 0.5) {
      if (sequence || recording) rows.push({ ...row, dz: null });
      continue;
    }
    const dz = recording ? null : 'xyz' in ref
      ? ref.xyz && label(ref.xyz.map(v => new Vector3().fromArray(v)), pair, focal)
      : pair.finger === ref.finger ? ref.order : null;
    if (!sequence && !recording && dz === null) continue;
    const { baseline, front, back } = candidates(fit, pair);
    rows.push({ ...row, ...patch(obs, pair, camera), dz, baseline, ...orderSummary(front, back) });
  }
}
writeFileSync(join(root, recording ? 'recording.json' : 'external.json'), JSON.stringify(rows));
console.log({ frames: frames.length, tracks: track, labeledOverlaps: rows.filter(r => r.dz !== null).length });
