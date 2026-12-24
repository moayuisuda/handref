import { Matrix3, Matrix4, Quaternion, Vector3 } from 'three';
import { HandsController } from '../src/app/HandsController';
import { LANDMARK_COUNT, LANDMARK_JOINTS } from '../src/hand/skeleton';
import { DEPTH_REFERENCE, landmarkPositions } from '../src/tracking/landmarks';
import { applyPreset, createInitialState } from '../src/state';
import { H, W, asset, camera, detect, look, material, scene } from './harness';

/**
 * 关键点标定，结果填入代码中的常数：
 *   1. 每个关键点相对模型对应关节的固定偏移（关节自身坐标系，毫米）→ src/tracking/landmarks.ts；
 *   2. MediaPipe 深度（z）的尺度 → src/tracking/geometry.ts 的 MEDIAPIPE_DEPTH_SCALE；
 *   3. 深度噪声 → src/tracking/landmarks.ts 的 NOISE_MM。
 * 四指指尖偏移的 Y 分量在填入后另按真实录制修正（见 landmarks.ts 的 OFFSETS_MM），重新标定时保留。
 *
 * 偏移：
 * 多种手型、多个视角渲染模型交给 MediaPipe 识别，已知真实姿态，按画面误差做最小二乘：
 *   关键点 = 关节位置 + 关节朝向 · 偏移；
 * 偏移很小（厘米级），在当前偏移处线性化投影，迭代几次即收敛；识别明显出错的点（偏出 2cm 以上）不参与。
 * 只用画面坐标（x、y），MediaPipe 的深度太不可靠。
 *
 * 深度尺度：MediaPipe 的 z 名义上与 x 同尺度，实测前后距离整体被放大。以（按当前偏移的）真实关键点为准，
 * 各关键点相对手腕的真实前后距离 ≈ 尺度 × MediaPipe 给出的（按 x 的尺度换算成米），过原点最小二乘求尺度。
 */
const POSES = ['open', 'flat', 'relaxed', 'point', 'victory', 'fist', 'ok', 'claw', 'gun', 'pinch', 'grip', 'thumbs-up'];
const AZIMUTHS = 12;
const ELEVATIONS = [-0.5, 0, 0.5];
const DISTANCE = 0.4;
const OUTLIER = 0.02;
const ITERATIONS = 4;

const focal = H / 2 / Math.tan((camera.fov * Math.PI) / 360);

/** 一次观测：关节的世界位姿、MediaPipe 给出的像素位置、当时的镜头 */
interface Sample {
  joint: Vector3;
  rotation: Quaternion;
  pixel: Vector3;
  cameraPosition: Vector3;
  cameraInverse: Quaternion;
}

/** 一帧的深度对照（米，朝向镜头为正，相对手腕关键点）：真实值与 MediaPipe 给出的（按 x 的尺度换算） */
interface DepthPair {
  truth: number[];
  observed: number[];
}

function collect(): { samples: Sample[][]; depths: DepthPair[] } {
  const samples: Sample[][] = Array.from({ length: LANDMARK_COUNT }, () => []);
  const depths: DepthPair[] = [];
  for (const pose of POSES) {
    const s = createInitialState('zh');
    applyPreset(s, pose);
    const truth = new HandsController(asset, material);
    truth.sync(s);
    truth.update(100);
    scene.add(truth.group);
    truth.group.updateMatrixWorld(true);
    const bones = truth.hands.right.mesh.skeleton.bones;
    for (let a = 0; a < AZIMUTHS; a++) {
      for (const el of ELEVATIONS) {
        const az = (a / AZIMUTHS) * Math.PI * 2;
        look(new Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(DISTANCE));
        const frame = detect();
        if (frame.hands.length !== 1 || frame.hands[0].side !== 'right') continue;
        const image = frame.hands[0].image;
        const truthLandmarks = landmarkPositions(
          bones.map((b) => b.getWorldQuaternion(new Quaternion())),
          bones.map((b) => b.getWorldPosition(new Vector3())),
          image.map(() => new Vector3()),
        ).map((p) => p.applyMatrix4(camera.matrixWorldInverse));
        const metersPerPixel = -truthLandmarks[0].z / focal;
        depths.push({
          truth: truthLandmarks.map((p) => p.z - truthLandmarks[0].z),
          observed: image.map((p) => -(p.z - image[0].z) * metersPerPixel),
        });
        image.forEach((p, i) => {
          const bone = bones[LANDMARK_JOINTS[i]];
          samples[i].push({
            joint: bone.getWorldPosition(new Vector3()),
            rotation: bone.getWorldQuaternion(new Quaternion()),
            pixel: new Vector3(p.x, p.y, 0),
            cameraPosition: camera.position.clone(),
            cameraInverse: camera.quaternion.clone().invert(),
          });
        });
      }
    }
    scene.remove(truth.group);
  }
  return { samples, depths };
}

/** 在偏移 d 处线性化：画面误差（换算成该处的米）及其对 d 的雅可比（2×3） */
function linearize(o: Sample, d: Vector3): { r: [number, number]; J: number[][] } {
  const X = d.clone().applyQuaternion(o.rotation).add(o.joint).sub(o.cameraPosition).applyQuaternion(o.cameraInverse);
  const z = -X.z;
  const metersPerPixel = z / focal;
  const r: [number, number] = [(o.pixel.x - (focal * X.x) / z - W / 2) * metersPerPixel, (o.pixel.y + (focal * X.y) / z - H / 2) * metersPerPixel];
  // 像素坐标对相机坐标的导数，乘以每像素米数
  const Jc = [[1, 0, X.x / z], [0, -1, -X.y / z]];
  const e = new Matrix3().setFromMatrix4(new Matrix4().makeRotationFromQuaternion(o.cameraInverse.clone().multiply(o.rotation))).elements;
  return { r, J: Jc.map((row) => [0, 1, 2].map((c) => row[0] * e[c * 3] + row[1] * e[c * 3 + 1] + row[2] * e[c * 3 + 2])) };
}

function solve(samples: Sample[]): { offset: Vector3; before: number; after: number } {
  const offset = new Vector3();
  const rms: number[] = [];
  for (let it = 0; it <= ITERATIONS; it++) {
    const A = new Array<number>(9).fill(0);
    const b = [0, 0, 0];
    let sum = 0;
    let n = 0;
    for (const o of samples) {
      const { r, J } = linearize(o, offset);
      const e2 = r[0] ** 2 + r[1] ** 2;
      if (it > 0 && e2 > OUTLIER ** 2) continue;
      sum += e2;
      n++;
      for (let k = 0; k < 2; k++) {
        for (let a = 0; a < 3; a++) {
          b[a] += J[k][a] * r[k];
          for (let c = 0; c < 3; c++) A[a * 3 + c] += J[k][a] * J[k][c];
        }
      }
    }
    rms.push(Math.sqrt(sum / n));
    if (it === ITERATIONS) break;
    offset.add(new Vector3(...b).applyMatrix3(new Matrix3().fromArray(A).invert()));
  }
  return { offset, before: rms[0], after: rms[rms.length - 1] };
}

/** 深度尺度：过原点最小二乘，剔除识别明显出错（偏差超过 OUTLIER）的点后再解一次 */
function depthScale(depths: DepthPair[]): { scale: number; before: number; after: number; perLandmark: number[]; kept: number } {
  const pairs = depths.flatMap((d) => d.truth.map((t, i) => ({ i, t, o: d.observed[i] }))).filter((p) => p.i > 0);
  const fit = (list: typeof pairs) => list.reduce((s, p) => s + p.t * p.o, 0) / list.reduce((s, p) => s + p.o * p.o, 0);
  const rough = fit(pairs);
  const kept = pairs.filter((p) => Math.abs(p.t - rough * p.o) < OUTLIER);
  const scale = fit(kept);
  const rms = (k: number) => Math.sqrt(kept.reduce((s, p) => s + (p.t - k * p.o) ** 2, 0) / kept.length);
  const perLandmark = Array.from({ length: LANDMARK_COUNT }, (_, i) => (i === 0 ? 1 : fit(kept.filter((p) => p.i === i))));
  return { scale, before: rms(1), after: rms(scale), perLandmark, kept: kept.length / pairs.length };
}

/**
 * 深度噪声（米，稳健标准差 = 1.4826 × 绝对偏差的中位数）：按深度尺度换算后，每个关键点
 *   - 相对手腕的深度误差；
 *   - 相对参照点（landmarks.ts 的 DEPTH_REFERENCE：沿手指的上一个关键点，指根一排为相邻指根）的深度误差，填入 NOISE_MM。
 * 后者小得多：误差成片偏（整根手指、整排指根一起），手指各节的弯曲、四指的前后关系在深度上其实可信。
 */
function depthNoise(depths: DepthPair[], scale: number): { wrist: number; reference: number }[] {
  const robustStd = (values: number[]) => {
    const sorted = values.map(Math.abs).sort((a, b) => a - b);
    return 1.4826 * sorted[Math.floor(sorted.length / 2)];
  };
  const errors = depths.map((d) => d.truth.map((t, i) => t - scale * d.observed[i]));
  return Array.from({ length: LANDMARK_COUNT }, (_, i) => ({
    wrist: robustStd(errors.map((e) => e[i])),
    reference: i === 0 ? 0 : robustStd(errors.map((e) => e[i] - e[DEPTH_REFERENCE[i]])),
  }));
}

const { samples, depths } = collect();
const results = samples.map(solve);
const depth = depthScale(depths);
const mm = (v: number) => (v * 1000).toFixed(1);
document.getElementById('out')!.textContent = [
  `Valid frames ${samples[0].length}`,
  ...results.map((r, i) => `${i}: offset (${mm(r.offset.x)}, ${mm(r.offset.y)}, ${mm(r.offset.z)}) mm | image error ${mm(r.before)} → ${mm(r.after)} mm`),
  '',
  'OFFSETS_MM in landmarks.ts',
  results.map((r) => `[${mm(r.offset.x)}, ${mm(r.offset.y)}, ${mm(r.offset.z)}]`).join(', '),
  '',
  `MEDIAPIPE_DEPTH_SCALE = ${depth.scale.toFixed(2)} (depth error ${mm(depth.before)} → ${mm(depth.after)} mm, retained ${(depth.kept * 100).toFixed(0)}%)`,
  `Scale per landmark | ${depth.perLandmark.map((k, i) => `${i}:${k.toFixed(2)}`).join(' ')}`,
  '',
  'Depth noise (mm) relative to wrist / DEPTH_REFERENCE',
  depthNoise(depths, depth.scale).map((n, i) => `${i}: ${mm(n.wrist)} / ${mm(n.reference)}`).join('\n'),
].join('\n');
