import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Vector3, Matrix3 } from 'three';
import { trainingPairs } from './samples';

const root = process.argv[1];
const read = (key: string) => JSON.parse(readFileSync(join(root, 'train_' + key + '.json'), 'utf8'));
const cameras = read('camera');
const joints = read('joint_3d');
const dir = join(root, 'interhand');
const rows = [];
const test = [];
const sequences = [];
const heldOut = new Set(['Capture2', 'Capture5']);
const jointOrder = [20, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16];
let singles = 0;
for (const index of readdirSync(dir, { recursive: true, encoding: 'utf8' }).sort()) {
  if (!index.endsWith('.jpg')) continue;
  const [capture, seq, camera, frame] = index.split('/');
  const id = capture.slice('Capture'.length);
  const cam = camera.slice('cam'.length);
  const data = joints[id][frame.slice('image'.length, -4)];
  if (data.seq !== seq) throw new Error(index);
  // 两只手交叠时，第三根手指可能遮住比较区域，先用完整的单手标注。
  if (data.hand_type !== 'right' && data.hand_type !== 'left') continue;
  const offset = data.hand_type === 'right' ? 0 : 21;
  const valid = data.joint_valid.slice(offset, offset + 21).every(([ok]: number[]) => ok);
  const { campos, camrot, focal, princpt } = cameras[id];
  const center = new Vector3().fromArray(campos[cam]);
  const rot = new Matrix3().fromArray(camrot[cam].flat()).transpose();
  // InterHand 每指从指尖到掌指关节，腕在末尾，世界坐标单位为毫米。
  const p = jointOrder.map(j => {
    return new Vector3().fromArray(data.world_coord[offset + j]).sub(center).applyMatrix3(rot).multiplyScalar(0.001);
  });
  const [fx, fy] = focal[cam], [cx, cy] = princpt[cam];
  const intrinsics = [[fx, 0, cx], [0, fy, cy]];
  const holdout = heldOut.has(capture);
  const sample = { path: join('interhand', index), camera: intrinsics, xyz: valid ? p.map(v => v.toArray()) : null };
  if (holdout) sequences.push(sample);
  if (!valid) continue;
  singles++;
  const pairs = trainingPairs(p, intrinsics);
  for (const row of pairs) rows.push({ index, ...row, holdout });
  if (holdout && pairs.length) {
    test.push(sample);
  }
}
writeFileSync(join(root, 'interhand.json'), JSON.stringify(rows));
writeFileSync(join(root, 'truth.json'), JSON.stringify(test));
sequences.sort((a, b) => a.path.localeCompare(b.path, 'en', { numeric: true }));
writeFileSync(join(root, 'sequences.json'), JSON.stringify(sequences));
console.log({ singles, pairs: rows.length, test: test.length });
