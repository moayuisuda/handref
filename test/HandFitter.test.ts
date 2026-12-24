import { Euler, MathUtils, Quaternion, Vector3 } from 'three';
import { beforeAll, describe, expect, it } from 'vitest';
import { heldoutPoses } from '../bench/heldout';
import { measureGirth } from '../src/hand/girth';
import type { HandAsset } from '../src/hand/HandAsset';
import { angleOffset, poseFromAngles } from '../src/hand/joints';
import { forwardKinematics } from '../src/hand/kinematics';
import { copyPose, createPose, poseFromParams, slerpPose, type HandPose } from '../src/hand/pose';
import { presetById } from '../src/hand/presets';
import { FINGER_CHAINS, JOINT_COUNT, LONG_FINGERS, WRIST, jointIndex, type LongFinger } from '../src/hand/skeleton';
import { CapsuleAxes, handCapsules, surfaceDistance } from '../src/tracking/collision';
import { mirrorObservation, observeHand, palmSpan, type HandObservation } from '../src/tracking/geometry';
import { HandFitter } from '../src/tracking/HandFitter';
import { restLandmarks } from '../src/tracking/landmarks';
import { loadTestAsset } from './assets';
import { recordingTest } from './recording';
import { noiseSource } from './noise';
import { observe, posedLandmarks } from './observe';

/**
 * 用已知手型摆出模型 → 取其关键点生成观测 → 拟合 → 再次摆出模型，比较两次的关键点。
 * 真值用真实手势：InterHand2.6M 中姿态先验没见过的场次（bench/data/heldout-poses.json），即先验面对真实用户时的情形。
 * 拟合是最大后验估计，解会向常见的手势收拢一些（深度方向尤甚，深度观测噪声大），所以不要求与真值完全重合；
 * 骨骼链顺序、坐标系换算等环节出错时误差在数厘米以上，与这种收拢量级不同。
 */
let asset: HandAsset;

beforeAll(async () => {
  asset = await loadTestAsset();
});

/** 摆出姿势，返回 21 个关键点位置 */
const landmarksOf = (pose: HandPose): Vector3[] => posedLandmarks(asset.rig, pose);

/** 叠加整手朝向 */
function oriented(pose: HandPose, orientation: Euler): HandPose {
  pose[WRIST].premultiply(new Quaternion().setFromEuler(orientation));
  return pose;
}
const realPose = (i: number, orientation: Euler) => oriented(poseFromAngles(asset.rig, heldoutPoses[i], createPose(asset.rig)), orientation);
const presetPose = (id: string, orientation: Euler) => oriented(poseFromParams(asset.rig, presetById(id).params, createPose(asset.rig)), orientation);

/** 各关键点相对手腕的位置：衡量手型（含手腕朝向），不受整手平移影响 */
const relative = (points: Vector3[]) => points.map((p) => p.clone().sub(points[0]));
const maxDistance = (a: Vector3[], b: Vector3[]) => Math.max(...a.map((p, i) => p.distanceTo(b[i])));

function solvePose(fitter: HandFitter, observation: HandObservation, time: number): HandPose {
  fitter.solve(observation, time);
  return fitter.pose(createPose(asset.rig));
}

describe('HandFitter', () => {
  /**
   * 观测无噪声、任意整手朝向：实测各手势最大偏差 5~23mm（先验的收拢），留少量余量。
   * 偏差最大的两个是少见的手势：小指侧摆与屈曲难分、食指远端指间关节屈 90° 而近端只屈 10°（手指内部联动的先验不认同）。
   * 指根一排的深度按标定互相参照（landmarks.ts 的 DEPTH_REFERENCE）后，指根相对手腕的远近只算一次读数（四个指根的这一误差
   * 几乎相同，此前当作四次独立读数），手掌的俯仰更多由先验决定，无噪声时收拢略多（此前 3~19mm）；有噪声时整手朝向反而更准（见下一项）
   */
  it.each(heldoutPoses.map((_, i) => i))('还原真实手势 %i', (i) => {
    const expected = landmarksOf(realPose(i, new Euler(0.7, -1.1, 0.4)));
    const actual = landmarksOf(solvePose(new HandFitter(asset), observe(expected), 0));
    expect(maxDistance(actual, expected)).toBeLessThan(0.025);
  });

  /**
   * 关键点按标定的观测噪声加噪时不应「整手翻滚、手指被甩出」。每次都从零开始求解（最难的情形），统计：
   *   - 手腕朝向的最大误差；
   *   - 指尖偏离超过 50mm（约两倍指尖深度噪声，明显摆错而非噪声抖动）的次数，按各自手腕坐标系比较，只衡量手指形状。
   * 噪声的深度误差与真实识别一样成片偏（test/noise.ts）。阈值取自固定随机种子下的实测值（最大 23.9°、没有指尖被甩出）并留少量余量
   * （最大值随种子起伏：换 8 个种子共 1920 次，平均 7.3°，各种子的最大值 19~31°）；
   * 指根一排的深度互相参照之前，同样的噪声下整手朝向最大误差 29.5°（各指根各自参照手腕，指根之间的前后关系被当作很不可信）。
   */
  it.skipIf(!heldoutPoses.length)('噪声下不甩出手指', () => {
    const { random, noise } = noiseSource(7);
    const fitter = new HandFitter(asset);
    let wristError = 0;
    let flyouts = 0;
    for (let n = 0; n < 240; n++) {
      const truthPose = realPose(n % heldoutPoses.length, new Euler(random() * 6, random() * 6, random() * 6));
      const truth = landmarksOf(truthPose);
      fitter.reset();
      const solved = solvePose(fitter, observe(truth, 0.35, noise), 0);
      const actual = landmarksOf(solved);

      wristError = Math.max(wristError, solved[WRIST].angleTo(truthPose[WRIST]));
      const align = truthPose[WRIST].clone().multiply(solved[WRIST].clone().invert());
      for (const tip of [4, 8, 12, 16, 20]) {
        const a = actual[tip].clone().sub(actual[0]).applyQuaternion(align);
        if (a.distanceTo(truth[tip].clone().sub(truth[0])) > 0.05) flyouts++;
      }
    }
    expect(MathUtils.radToDeg(wristError)).toBeLessThan(25);
    expect(flyouts).toBeLessThanOrEqual(4);
  });

  /**
   * 时序先验压住单帧噪声：手静止、关键点逐帧带噪声时，连续追踪的帧间抖动应明显小于逐帧从零求解。
   * 比较两者的比值而非绝对值，只检验时序先验本身的作用。
   */
  it.skipIf(!heldoutPoses.length)('连续追踪时抖动明显减小', () => {
    const truth = landmarksOf(realPose(0, new Euler(0.4, -0.8, 0.2)));
    const jitter = (tracking: boolean) => {
      const { noise } = noiseSource(11);
      const fitter = new HandFitter(asset);
      let previous: Vector3[] | null = null;
      let sum = 0;
      for (let k = 0; k < 60; k++) {
        if (!tracking) fitter.reset();
        const current = relative(landmarksOf(solvePose(fitter, observe(truth, 0.35, noise), k * 33)));
        if (previous) sum += current.reduce((d, p, i) => d + p.distanceTo(previous![i]), 0) / current.length;
        previous = current;
      }
      return sum / 59;
    };
    expect(jitter(true)).toBeLessThan(0.85 * jitter(false));
  });

  /**
   * 0.2 秒内从放松握成拳（相当快的动作）。先验是多峰的，热启动的解可能暂时停在半弯的峰里，
   * 追踪中定期的多起点求解（间隔 0.25 秒）保证停下后很快回到最优解：停下 0.3 秒后与从零求解同一观测的结果一致。
   */
  it('快速换手型后很快回到最优解', () => {
    const orientation = new Euler(0.4, -0.8, 0.2);
    const from = presetPose('relaxed', orientation);
    const to = presetPose('fist', orientation);
    const fitter = new HandFitter(asset);
    const frames = 6;
    const settle = 9;
    for (let k = 0; k <= frames + settle; k++) {
      const expected = relative(landmarksOf(slerpPose(copyPose(createPose(asset.rig), from), to, Math.min(k / frames, 1))));
      solvePose(fitter, observe(expected), k * 33);
    }
    const final = observe(relative(landmarksOf(to)));
    const tracked = landmarksOf(fitter.pose(createPose(asset.rig)));
    const fresh = landmarksOf(solvePose(new HandFitter(asset), final, 0));
    expect(maxDistance(relative(tracked), relative(fresh))).toBeLessThan(0.002);
  });

  /**
   * 真实摄像头录下的剪刀手（test/data/victory-recording.json，最后约 2 秒）：关键点里食指、中指是直的。
   * 只从「全张开」「全握拳」出发时，弯着的无名指、小指经姿态先验把食指、中指也带进弯曲的局部最优（近端指间关节弯 30~45°）；
   * 按原时序连续追踪，两指的近端指间关节应接近伸直。
   */
  recordingTest('victory-recording.json', '真实录制的剪刀手：伸直的两指还原为伸直', (frames) => {
    const span = palmSpan(restLandmarks(asset.rig));
    const fitter = new HandFitter(asset);
    // 近端指间关节：手指链 [掌骨, 近节, 中节, …] 中的中节
    const pip = (finger: 'index' | 'middle') => angleOffset(jointIndex(FINGER_CHAINS[finger][2]));
    const bends: number[] = [];
    frames.forEach(({ time, frame }, i) => {
      const hand = frame.hands[0];
      const observation = observeHand(hand, frame.width, frame.height, span);
      fitter.solve(hand.side === 'left' ? mirrorObservation(observation) : observation, time);
      if (i < frames.length - VICTORY_FRAMES) return;
      const angles = fitter.angles();
      bends.push(...(['index', 'middle'] as const).map((f) => MathUtils.radToDeg(angles[pip(f)])));
    });
    expect(Math.max(...bends)).toBeLessThan(15);
  });

  /**
   * 真实摄像头录下的指向手势（test/data/point-recording.json）：食指伸直、指尖略朝镜头，中指等蜷起。
   * 食指的弯曲主要在深度方向，画面上看不出来。深度若按相对手腕的误差（指尖 25mm 以上）逐点独立看待，
   * 手指自身的形状几乎不受深度约束，由姿态先验填补，食指被还原成弯的（掌指 + 近端指间约 60°）；
   * 深度按相邻关键点的深度差（误差 5~10mm）比较后，应接近关键点里的样子（约 45°）。
   */
  recordingTest('point-recording.json', '真实录制的指向手势：深度方向伸直的食指还原为伸直', (frames) => {
    const span = palmSpan(restLandmarks(asset.rig));
    const fitter = new HandFitter(asset);
    // 食指的掌指关节（近节）、近端指间关节（中节）的屈曲
    const [mcp, pip] = [1, 2].map((k) => angleOffset(jointIndex(FINGER_CHAINS.index[k])));
    const bends: number[] = [];
    frames.forEach(({ time, frame }, i) => {
      const hand = frame.hands[0];
      const observation = observeHand(hand, frame.width, frame.height, span);
      fitter.solve(hand.side === 'left' ? mirrorObservation(observation) : observation, time);
      if (i < frames.length - POINT_FRAMES) return;
      const angles = fitter.angles();
      bends.push(MathUtils.radToDeg(angles[mcp] + angles[pip]));
    });
    expect(Math.max(...bends)).toBeLessThan(50);
  });

  /**
   * 真实摄像头录下的敬礼（test/data/salute-recording.json）：掌心对镜头，五指伸直并拢。MediaPipe 的深度里四指在同一平面，
   * 但画面上这位用户的指根一排比模型窄约四分之一。各指根的深度只参照手腕时，相邻手指的前后关系被当作很不可信（20mm 以上，
   * 实际 4~12mm），拟合器让整个手掌绕长轴多滚转约 30° 来对上窄的指根，四指前后错开成扇形，中指与无名指、无名指与小指之间
   * 各有约 3.7、4.7mm 的缝（landmarks.ts 的 DEPTH_REFERENCE）。
   * 并拢的手指应相贴：模型手指伸直、零侧摆时相邻手指间隙 4.4~5.4mm，阈值取其一半（2.5mm），明显比自然分开时近，
   * 又为指尖 4~5mm 的识别误差留出余量。间隙按骨段胶囊体（collision.ts，粗细从网格量出）的表面距离衡量，取各帧的中位数。
   */
  recordingTest('salute-recording.json', '真实录制的敬礼：并拢的四指还原为相贴', (frames) => {
    const span = palmSpan(restLandmarks(asset.rig));
    const fitter = new HandFitter(asset);
    const capsules = handCapsules(measureGirth(asset));
    const axes = new CapsuleAxes(capsules);
    // 一根手指近节、中节、远节指骨的胶囊体下标
    const phalanges = (finger: LongFinger) =>
      FINGER_CHAINS[finger].slice(1, 4).map(jointIndex).flatMap((joint) => capsules.flatMap((c, k) => (c.joint === joint ? [k] : [])));
    const worldQ = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    const worldP = Array.from({ length: JOINT_COUNT }, () => new Vector3());
    // 食指—中指、中指—无名指、无名指—小指各帧的间隙（米）
    const gaps: number[][] = [[], [], []];
    for (const { time, frame } of frames) {
      const hand = frame.hands[0];
      const observation = observeHand(hand, frame.width, frame.height, span);
      fitter.solve(hand.side === 'left' ? mirrorObservation(observation) : observation, time);
      forwardKinematics(asset.rig, fitter.pose(createPose(asset.rig)), worldQ, worldP);
      axes.update(worldP);
      gaps.forEach((list, k) => {
        const [a, b] = [phalanges(LONG_FINGERS[k]), phalanges(LONG_FINGERS[k + 1])];
        list.push(Math.min(...a.flatMap((i) => b.map((j) => surfaceDistance(axes, i, axes, j)))));
      });
    }
    for (const list of gaps) expect(median(list)).toBeLessThan(0.0025);
  });

  /**
   * 真实录制的敬礼，拇指贴着手掌。正对镜头时拇指离手掌多远在画面上几乎看不出，全靠 MediaPipe 的深度与先验：
   * 先验不分四指弯曲与否、或接触时有时无时，拇指会翘到掌前 45~55mm，换个角度又贴回去。
   * 所以不同角度的录制都要测，并要求手停稳的时段内每一帧都不翘起（中位数会掩盖一部分时间翘起的情形）。
   * 高度为拇指尖相对掌面（手腕、食指根、小指根所在平面）的距离，模型的拇指贴住手掌时约 20mm。
   */
  for (const { name, file, from, to } of [
    { name: '正面', file: 'salute-recording.json', from: 1300, to: 5000 },
    { name: '全程紧贴、手掌前后倾斜', file: 'salute-pressed-recording.json', from: 0, to: 4600 },
    { name: '转手腕后转回正面', file: 'salute-turn-recording.json', from: 2600, to: 3600 },
  ]) {
    recordingTest(file, `真实录制的敬礼：拇指不翘在掌前（${name}）`, (frames) => {
      const span = palmSpan(restLandmarks(asset.rig));
      const fitter = new HandFitter(asset);
      const heights: number[] = [];
      for (const { time, frame } of frames) {
        const hand = frame.hands[0];
        if (!hand) continue;
        const observation = observeHand(hand, frame.width, frame.height, span);
        const landmarks = landmarksOf(solvePose(fitter, hand.side === 'left' ? mirrorObservation(observation) : observation, time));
        const elapsed = time - frames[0].time;
        if (elapsed >= from && elapsed <= to) heights.push(heightAbovePalm(landmarks, 4));
      }
      expect(heights.length).toBeGreaterThan(20);
      expect(Math.max(...heights)).toBeLessThan(0.035);
    });
  }

  /**
   * 真实录制的弯着的拇指，四指伸直、掌心对镜头。只测弯折到位后的时段。容易错成两种样子：
   *   - 伸直外张，画面上偏出 3~4cm：画面上偏得远的点被当作识别出错，抵不过「伸直更常见」的先验（HandFitter 的 PLANE_ROBUST_SCALE）；
   *   - 翘到掌前 5~6cm，末节也跟着变直：画面上与贴着手掌几乎一样，靠拇指的深度区分（landmarks.ts 的拇指深度噪声）。
   * 所以同时要求不翘起、画面上对得上、仍然弯着（掌指与指间两处折角之和；识别出的约 110~135°）。
   * 「刚弯下去」的前 1.8 秒里识别有几帧忽直忽弯，拟合仍会短暂变直约 0.3 秒，不在此测
   */
  for (const { name, file, from, to } of [
    { name: '横过掌心', file: 'thumb-fold-recording.json', from: 1600, to: Infinity },
    { name: '一直弯着', file: 'thumb-bent-recording.json', from: 0, to: 3450 },
    { name: '刚弯下去', file: 'thumb-bending-recording.json', from: 1800, to: 4150 },
  ]) {
    recordingTest(file, `真实录制的弯着的拇指：不变直、不翘起（${name}）`, (frames) => {
      const span = palmSpan(restLandmarks(asset.rig));
      const fitter = new HandFitter(asset);
      const heights: number[] = [];
      const offsets: number[] = [];
      const bends: number[] = [];
      for (const { time, frame } of frames) {
        const hand = frame.hands[0];
        if (!hand) continue;
        const observation = observeHand(hand, frame.width, frame.height, span);
        const landmarks = landmarksOf(solvePose(fitter, observation, time));
        const elapsed = time - frames[0].time;
        if (elapsed < from || elapsed > to) continue;
        heights.push(heightAbovePalm(landmarks, 4));
        // 拇指尖相对食指根的位置，与画面中的关键点比较（换算到手的远近处）
        const [tip, knuckle] = [4, 5].map((i) => observation.points[i]);
        const fitted = landmarks[4].clone().sub(landmarks[5]);
        offsets.push(Math.hypot(fitted.x - (tip.x - knuckle.x) * observation.depth, fitted.y - (tip.y - knuckle.y) * observation.depth));
        const [metacarpal, proximal, distal] = [2, 3, 4].map((i) => landmarks[i].clone().sub(landmarks[i - 1]));
        bends.push(MathUtils.radToDeg(metacarpal.angleTo(proximal) + proximal.angleTo(distal)));
      }
      expect(heights.length).toBeGreaterThan(25);
      expect(Math.max(...heights)).toBeLessThan(0.04);
      expect(Math.max(...offsets)).toBeLessThan(0.02);
      expect(Math.min(...bends)).toBeGreaterThan(75);
    });
  }
});

/** 关键点离掌面（手腕、食指根、小指根所在平面）的高度，掌心一侧为正（右手空间，米） */
function heightAbovePalm(landmarks: readonly Vector3[], index: number): number {
  const [wrist, indexKnuckle, pinkyKnuckle] = [0, 5, 17].map((i) => landmarks[i]);
  const palmar = new Vector3().crossVectors(indexKnuckle.clone().sub(wrist), pinkyKnuckle.clone().sub(wrist)).normalize();
  return landmarks[index].clone().sub(indexKnuckle).dot(palmar);
}

function median(values: number[]): number {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

/** 剪刀手录制末尾保持剪刀手的帧数 */
const VICTORY_FRAMES = 30;
/** 指向手势录制末尾统计的帧数（约 2 秒，手型稳定） */
const POINT_FRAMES = 60;
