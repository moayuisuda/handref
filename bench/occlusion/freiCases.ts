import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Vector3 } from 'three';
import { observeHand } from '../../src/tracking/geometry';
import { parseRecording, type TrackingRecording } from '../../src/tracking/TrackingRecorder';
import { overlaps, span } from './fit';
import { label } from './samples';

export const dir = process.env.FREIHAND_DIR ?? 'bench/data/freihand';
const read = <T>(name: string): T => JSON.parse(readFileSync(join(dir, name + '.json'), 'utf8'));

// 评测照片使用原相机焦距和右手坐标，三维标注仅用于筛选和计分。
export function freiCases() {
  const detections = parseRecording(read<TrackingRecording>('freihand-detections'));
  const cameras = read<number[][][]>('evaluation_K');
  const truth = read<number[][][]>('evaluation_xyz');

  const cases = [];
  let seen = 0, overlapping = 0;
  for (const { time: index, frame } of detections) {
    if (!frame.hands.length) continue;
    seen++;
    const focal = cameras[index][0][0];
    const o = observeHand(frame.hands[0], frame.width, frame.height, span, focal);
    const [pair] = overlaps(o);
    if (pair.ratio > 0.5) continue;
    overlapping++;
    const dz = label(truth[index].map(q => new Vector3().fromArray(q)), pair, focal);
    if (dz === null) continue;
    cases.push({ index, focal, camera: cameras[index], obs: o, pair, dz });
  }
  console.log({ total: detections.length, seen, overlapping, kept: cases.length });
  return cases;
}
