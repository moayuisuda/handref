import { Euler, MathUtils, Matrix4, MeshBasicMaterial, Quaternion, Vector3 } from 'three';
import { assert, beforeAll, describe, expect, it } from 'vitest';
import { createOrderTracker } from '../src/tracking/occlusion/tracker';
import { HandsController } from '../src/app/HandsController';
import type { HandAsset } from '../src/hand/HandAsset';
import { HandModel } from '../src/hand/HandModel';
import { angleOffset, fingerAngles, poseFromAngles } from '../src/hand/joints';
import { anglesFromParams, createPose } from '../src/hand/pose';
import { measureGirth } from '../src/hand/girth';
import { anglesById } from '../src/hand/presets';
import { CENTER_JOINTS, CENTER_RATIO, FINGER_CHAINS, LANDMARK_COUNT, WRIST, jointIndex, type HandSide } from '../src/hand/skeleton';
import { applyTracking, createInitialState, freezeTracking, setAngle, shownSides, type AppState, type TrackedHands } from '../src/state';
import { MEDIAPIPE_DEPTH_SCALE, observeHand, palmSpan, webcamFocal } from '../src/tracking/geometry';
import { CapsuleAxes, handCapsules, penetration, surfaceDistance } from '../src/tracking/collision';
import { HandFitter } from '../src/tracking/HandFitter';
import type { TrackedHand, TrackingFrame } from '../src/tracking/HandTracker';
import { LANDMARK_NOISE, landmarkPositions, restLandmarks } from '../src/tracking/landmarks';
import { loadTestAsset } from './assets';
import { recordingTest } from './recording';
import { posedLandmarks } from './observe';
import type { LandmarkNoise } from './noise';

let asset: HandAsset;

beforeAll(async () => {
  asset = await loadTestAsset();
});

const WIDTH = 1280;
const HEIGHT = 720;

function firstAngles(tracked: TrackedHands) {
  const side = tracked.sides[0];
  const angles = tracked.angles[side];
  assert.isDefined(angles, `Missing joint angles for ${side}`);
  return angles;
}

/** 一只手的 21 个关键点在世界中的位置（与 MediaPipe 同一定义，见 landmarks.ts） */
function landmarksOf(hand: HandModel): Vector3[] {
  hand.root.updateWorldMatrix(true, true);
  const bones = hand.mesh.skeleton.bones;
  return landmarkPositions(
    bones.map((b) => b.getWorldQuaternion(new Quaternion())),
    bones.map((b) => b.getWorldPosition(new Vector3())),
    Array.from({ length: LANDMARK_COUNT }, () => new Vector3()),
  );
}

/** 拟合器直接拟合同一帧（相同的帧序列与时刻）得到的手型：各关节相对手腕的位置 */
function fitted(frame: TrackingFrame, frames: number): Vector3[] {
  const fitter = new HandFitter(asset);
  const observation = observeHand(frame.hands[0], frame.width, frame.height, palmSpan(restLandmarks(asset.rig)));
  for (let k = 0; k < frames; k++) fitter.solve(observation, k * 33);
  const hand = new HandModel(asset, new MeshBasicMaterial(), 'right');
  hand.applyPose(fitter.pose(createPose(asset.rig)));
  const points = jointsOf(hand);
  return points.map((p) => p.clone().sub(points[0]));
}

/** 右手摆出预设手型、叠加整手朝向 */
function posedHand(id: string, orientation: Euler): HandModel {
  const pose = poseFromAngles(asset.rig, anglesById(id), createPose(asset.rig));
  pose[WRIST].premultiply(new Quaternion().setFromEuler(orientation));
  const hand = new HandModel(asset, new MeshBasicMaterial(), 'right');
  hand.applyPose(pose);
  return hand;
}

/**
 * 关键点（相机坐标，镜头在原点朝 -Z）按针孔相机生成 MediaPipe 格式的一只手（像素坐标；z 为相对手腕的深度，按 MediaPipe 的深度尺度）。
 * z 的像素尺度取决于画面中手掌的大小，而手掌大小又含 z，迭代几次求出一致的比例（与 observeHand 互逆）。
 */
function trackedHand(truth: Vector3[], side: HandSide, noise?: LandmarkNoise): TrackedHand {
  const focal = webcamFocal(WIDTH, HEIGHT);
  // 识别误差：画面方向与深度方向各按标定的噪声
  const errors = noise?.();
  const camera = truth.map((p, i) => (errors ? p.clone().add(errors[i]) : p));
  const image = camera.map((p) => new Vector3((p.x / -p.z) * focal + WIDTH / 2, (-p.y / -p.z) * focal + HEIGHT / 2, 0));
  const modelSpan = palmSpan(restLandmarks(asset.rig));
  for (let k = 0; k < 10; k++) {
    const metersPerPixel = modelSpan / palmSpan(image);
    image.forEach((p, i) => (p.z = -(camera[i].z - camera[0].z) / metersPerPixel));
  }
  // 换成 MediaPipe 的深度尺度（observeHand 会乘回 MEDIAPIPE_DEPTH_SCALE）
  image.forEach((p) => (p.z /= MEDIAPIPE_DEPTH_SCALE));
  return { side, score: 1, image };
}

const atDistance = (points: Vector3[], distance: number) => points.map((p) => p.clone().add(new Vector3(0, 0, -distance)));

/** 一只右手放到镜头前 0.35 米 */
function frameOf(points: Vector3[]): TrackingFrame {
  return { hands: [trackedHand(atDistance(points, 0.35), 'right')], width: WIDTH, height: HEIGHT };
}

/**
 * 显示的手各关节相对手腕的位置：衡量手型与整手朝向。镜像显示中真实的右手显示为左手，沿 X 翻回再比
 * （取关节位置而不是关键点：左手在镜像节点下，骨骼的世界朝向含镜像，按朝向推算的关键点不准）
 */
function displayed(controller: HandsController): Vector3[] {
  controller.update(100);
  const points = jointsOf(controller.hands.left);
  return points.map((p) => new Vector3(-(p.x - points[0].x), p.y - points[0].y, p.z - points[0].z));
}

const maxDistance = (a: Vector3[], b: Vector3[]) => Math.max(...a.map((p, i) => p.distanceTo(b[i])));

describe('HandsController', () => {
  recordingTest('ring-overlap-recording.json', '拇指持续遮住无名指时，周期性重估不应让无名指换姿势', (frames) => {
    // 连续五帧跨过一次多起点重估。旧的分步拟合在此处产生三次超过 27 mm 的跳变。
    const controller = new HandsController(asset, new MeshBasicMaterial());
    controller.trackingConstraint = createOrderTracker(asset);
    const state = createInitialState('zh');
    state.source = 'camera';

    let previous: Vector3 | undefined;
    for (const { frame, time } of frames) {
      applyTracking(state, controller.track(frame, time)!);
      controller.sync(state);
      const joints = displayed(controller);
      // 同时检查遮挡顺序，避免关闭约束也能通过稳定性测试。
      expect(joints[jointIndex('thumb-phalanx-distal')].z).toBeGreaterThan(joints[jointIndex('ring-finger-phalanx-distal')].z);
      const tip = joints[jointIndex('ring-finger-tip')].sub(joints[jointIndex('ring-finger-phalanx-proximal')]);
      if (previous) expect(tip.distanceTo(previous)).toBeLessThan(LANDMARK_NOISE[16].plane);
      previous = tip;
    }
  });

  /**
   * 网站的数据流：追踪结果写入状态的关节角度，手的姿态只由状态生成，摆放（整手朝向与位置）取追踪结果；
   * 定格后同一份关节角度可以继续微调，摆放保持不变。显示的手应与拟合器自身的解一致（拟合精度由 HandFitter 的测试负责）。
   */
  it('追踪写入关节角度 → 定格 → 微调', () => {
    const frame = frameOf(landmarksOf(posedHand('point', new Euler(0.4, -0.8, 0.2))));
    const expected = fitted(frame, 10);
    const controller = new HandsController(asset, new MeshBasicMaterial());
    const state: AppState = createInitialState('zh');
    state.source = 'camera';

    for (let k = 0; k < 10; k++) {
      const tracked = controller.track(frame, k * 33)!;
      applyTracking(state, tracked);
      controller.sync(state);
    }
    expect(shownSides(state)).toEqual(['left']);
    expect(state.presetId.left).toBeNull();
    expect(maxDistance(displayed(controller), expected)).toBeLessThan(0.002);

    // 手静止时定格：平均后的手型与追踪中一致
    freezeTracking(state, controller.settle(shownSides(state)));
    controller.sync(state);
    const frozen = displayed(controller);
    expect(maxDistance(frozen, expected)).toBeLessThan(0.002);

    // 微调食指掌指关节的弯曲：只有食指动，手掌（朝向与位置）与其他手指不动
    setAngle(state, angleOffset(jointIndex('index-finger-phalanx-proximal')), MathUtils.degToRad(70));
    controller.sync(state);
    const edited = displayed(controller);
    const indexTip = jointIndex('index-finger-tip');
    expect(edited[indexTip].distanceTo(frozen[indexTip])).toBeGreaterThan(0.02);
    const others = ['thumb-metacarpal', 'thumb-tip', 'middle-finger-phalanx-proximal', 'middle-finger-tip', 'ring-finger-phalanx-proximal', 'pinky-finger-phalanx-proximal'];
    for (const other of others.map(jointIndex)) expect(edited[other].distanceTo(frozen[other])).toBeLessThan(1e-6);
  });

  /**
   * 两只手在画面中交叠、一前一后（左手在前 GAP 米）。单目只能由画面中手的大小推算远近，两手的远近差先验上被收缩，
   * 若不考虑两手是实体就会互相穿过：显示的两只手应不穿插，且保持左手在前。
   */
  it('双手交叠时不互相穿过', () => {
    const GAP = 0.05;
    const right = posedHand('open', new Euler(0.7, -1.1, 0.4));
    const left = posedHand('flat', new Euler(0.2, 0.3, 1.6));
    const truthRight = atDistance(landmarksOf(right), 0.4);
    // 右手模型沿 X 镜像即真实的左手
    const truthLeft = atDistance(landmarksOf(left), 0.4 - GAP).map((p) => new Vector3(-p.x, p.y, p.z));
    const frame: TrackingFrame = {
      hands: [trackedHand(truthRight, 'right'), trackedHand(truthLeft, 'left')],
      width: WIDTH,
      height: HEIGHT,
    };
    const controller = trackBoth(frame);
    // 超出软组织压缩量的相交深度不到 1mm（penetration 以毫米为单位），远小于看得出的穿插（基准中记 3mm 以上）
    expect(deepestPenetration(controller)).toBeLessThan(1);
    // 镜像显示：在前的真实左手显示为右手
    expect(controller.hands.right.placement.position.z).toBeGreaterThan(controller.hands.left.placement.position.z);
  });

  /**
   * 十指交叉：两手掌心同向，手指深深插进对方的指缝（真实姿态本身不穿插；手型与构型同 bench/trackingBench.ts 的「十指交叉」），
   * 整体斜对镜头（TILT），两手远近本就不同。单目远近有误差：左手在画面中按单手远近的标定误差（一个标准差）偏小，
   * 单独拟合会被推远约 2.7cm——比手指还粗，只靠不穿插约束，交错的手指会被还原成一前一后叠着。
   * 真值中相贴的部位在还原结果中应仍然相贴（一前一后时隔开一整根手指的厚度，约 1cm 以上）。
   */
  it('十指交叉时手指交错而不是一前一后', () => {
    const OVERLAP = 0.09;
    const SIDEWAYS = 0.014;
    const DEPTH_ERROR = 1.067;
    const TILT = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), MathUtils.degToRad(20));
    const finger = { base: 15, curl: 0, spread: 12 };
    const angles = anglesFromParams({ thumb: { across: -10, lift: 0, curl: 0, twist: 0 }, index: finger, middle: finger, ring: finger, pinky: finger });
    const hand = new HandModel(asset, new MeshBasicMaterial(), 'right');
    hand.applyPose(poseFromAngles(asset.rig, angles, createPose(asset.rig)));
    // 手指朝 +X、手背朝 -Z（掌心朝镜头）
    const f = hand.frame();
    const from = new Matrix4().makeBasis(f.fingers, f.dorsal, new Vector3().crossVectors(f.fingers, f.dorsal));
    const to = new Matrix4().makeBasis(new Vector3(1, 0, 0), new Vector3(0, 0, -1), new Vector3(0, 1, 0));
    hand.placement.quaternion.setFromRotationMatrix(to.multiply(from.transpose()));
    const landmarks = landmarksOf(hand);
    const joints = jointsOf(hand);
    const tip = Math.max(...joints.map((p) => p.x));
    // 左手即右手沿 X 镜像，手指朝 -X；两手指尖各伸进对方 OVERLAP，并错开 SIDEWAYS
    const shift = tip - OVERLAP / 2;
    const tilted = (points: Vector3[]) => atDistance(points.map((p) => p.applyQuaternion(TILT)), 0.4);
    const placeRight = (points: Vector3[]) => tilted(points.map((p) => new Vector3(p.x - shift, p.y, p.z)));
    const placeLeft = (points: Vector3[]) => tilted(points.map((p) => new Vector3(-p.x + shift, p.y + SIDEWAYS, p.z)));
    // 左手画面中偏小：关键点绕手腕缩小（拟合器按模型尺寸推算远近，偏远 DEPTH_ERROR 倍）
    const truthLeft = placeLeft(landmarks);
    const observedLeft = truthLeft.map((p) => p.clone().sub(truthLeft[0]).divideScalar(DEPTH_ERROR).add(truthLeft[0]));
    const frame: TrackingFrame = {
      hands: [trackedHand(placeRight(landmarks), 'right'), trackedHand(observedLeft, 'left')],
      width: WIDTH,
      height: HEIGHT,
    };

    const controller = trackBoth(frame);
    // 八根手指都贴着另一只手时，接触先验与碰撞在略超出软组织压缩量处平衡（不到 1mm，看不出）
    expect(deepestPenetration(controller)).toBeLessThan(1);
    const capsules = handCapsules(measureGirth(asset));
    const axes = (joints: Vector3[]) => new CapsuleAxes(capsules).update(joints);
    const [truthR, truthL] = [axes(placeRight(joints)), axes(placeLeft(joints))];
    const pairs = capsules.flatMap((_, i) => capsules.map((_, j) => [i, j] as const));
    const touching = pairs.filter(([i, j]) => surfaceDistance(truthR, i, truthL, j) <= 0.003);
    // 镜像显示是整个场景的镜像（距离不变）：真实右手、左手分别显示为左手、右手
    const [r, l] = [axes(jointsOf(controller.hands.left)), axes(jointsOf(controller.hands.right))];
    const gap = touching.reduce((sum, [i, j]) => sum + Math.max(0, surfaceDistance(r, i, l, j)), 0) / touching.length;
    expect(touching.length).toBeGreaterThan(0);
    expect(gap).toBeLessThan(0.005);
  });

  /**
   * 真实摄像头录下的十指交叉（网站摄像头模式下「导出最近 5 秒追踪数据」，test/data/interlace-recording.json）：
   * 按原时序重放，两只手都在、手指已插进对方指缝的各帧中，两手中心应在差不多远处（手指交错），
   * 而不是一前一后隔开约 5cm（此前求解把它们推开：叠着时手指也贴着另一只手，只看间隙分不出来）。
   */
  recordingTest('interlace-recording.json', '真实录制的十指交叉还原为交错', (frames) => {
    const controller = new HandsController(asset, new MeshBasicMaterial());
    const state: AppState = createInitialState('zh');
    state.source = 'camera';
    const [a, b] = CENTER_JOINTS;
    const center = (hand: HandModel) => {
      const joints = jointsOf(hand);
      return joints[a].clone().lerp(joints[b], CENTER_RATIO);
    };
    const differences: number[] = [];
    for (const { time, frame } of frames) {
      const tracked = controller.track(frame, time);
      if (!tracked) continue;
      applyTracking(state, tracked);
      controller.sync(state);
      if (frame.hands.length < 2 || time < INTERLACED_FROM) continue;
      controller.update(100); // 直接到达本帧追踪结果（跳过显示时的平滑）
      differences.push(Math.abs(center(controller.hands.right).z - center(controller.hands.left).z));
    }
    expect(differences.length).toBeGreaterThan(10);
    expect(median(differences)).toBeLessThan(0.03);
  });

  /**
   * 真实录制的比心：两手拇指指尖相抵、四指指尖相抵。相抵的指尖应在同一远近，而不是一前一后错开、交错越过对方
   * （此前拇指尖相差 1.5~2.7cm，食指尖最多 2cm）。until 为两手分开前的时刻，limit 为单帧的上限（毫米）。
   * 第一段里 MediaPipe 给的两个拇指尖本身就有远近差；拟合更信拇指的深度后（landmarks.ts，为了弯着的拇指不翘起），
   * 约三成的帧里两拇指尖差 11~14mm，上限因此由 10 放宽到 15
   */
  for (const { name, file, until, limit } of [
    { name: '手在移动', file: 'heart-recording.json', until: 3400, limit: 15 },
    { name: '停住不动', file: 'heart-still-recording.json', until: 3300, limit: 10 },
  ]) {
    recordingTest(file, `真实录制的比心：相抵的指尖在同一远近（${name}）`, (frames) => {
      const controller = new HandsController(asset, new MeshBasicMaterial());
      const state: AppState = createInitialState('zh');
      state.source = 'camera';
      // 各帧拇指、食指、中指指尖关键点的远近差（mm）
      const differences: number[][] = [];
      for (const { time, frame } of frames) {
        const tracked = controller.track(frame, time);
        if (!tracked) continue;
        applyTracking(state, tracked);
        controller.sync(state);
        if (frame.hands.length < 2 || time > until) continue;
        controller.update(100); // 直接到达本帧追踪结果（跳过显示时的平滑）
        const [right, left] = [controller.hands.right, controller.hands.left].map(landmarksOf);
        differences.push([4, 8, 12].map((tip) => Math.abs(right[tip].z - left[tip].z) * 1000));
      }
      expect(differences.length).toBeGreaterThan(50);
      [0, 1, 2].forEach((k) => {
        const values = differences.map((d) => d[k]);
        expect(median(values)).toBeLessThan(5);
        expect(Math.max(...values)).toBeLessThan(limit);
      });
    });
  }

  /**
   * 真实录制的握拳伸小指（test/data/pinky-out-recording.json，录制前录入了手型）：掌心对镜头，小指伸直，
   * 弯曲全在深度方向上。伸直的小指不应被拉弯（此前姿态先验按整只手学习，握拳时小指被拉向常见的蜷曲，
   * 近端、远端指间关节分别弯到 27°、18°）。关键点在掌心对镜头时分不太清最后十度，留出余量
   */
  recordingTest('pinky-out-recording.json', '真实录制的握拳伸小指：伸直的小指还原为伸直', (frames) => {
    const controller = new HandsController(asset, new MeshBasicMaterial());
    const [pip, dip] = [2, 3].map((k) => angleOffset(jointIndex(FINGER_CHAINS.pinky[k])));
    const bends: [number, number][] = [];
    for (const { time, frame } of frames) {
      const tracked = controller.track(frame, time);
      if (!tracked) continue;
      const angles = firstAngles(tracked);
      bends.push([MathUtils.radToDeg(angles[pip]), MathUtils.radToDeg(angles[dip])]);
    }
    expect(bends.length).toBeGreaterThan(100);
    expect(median(bends.map(([p]) => p))).toBeLessThan(13);
    expect(median(bends.map(([, d]) => d))).toBeLessThan(13);
  });

  /**
   * 真实录制的握紧左拳在镜头前翻转（test/data/fist-turn-recording.json）：手背对镜头时拇指藏在拳后，
   * 仍应握在拳里（拇指尖贴着食指中节），而不是翘起。约第 52~88 帧为掌面一侧，其余为手背一侧。
   */
  recordingTest('fist-turn-recording.json', '真实录制的握拳翻到手背一侧：拇指仍握在拳里', (frames) => {
    const controller = new HandsController(asset, new MeshBasicMaterial());
    const pose = createPose(asset.rig);
    const gaps: number[] = [];
    frames.forEach(({ time, frame }, k) => {
      const tracked = controller.track(frame, time);
      if (!tracked || (k >= 52 && k <= 88)) return;
      const landmarks = posedLandmarks(asset.rig, poseFromAngles(asset.rig, firstAngles(tracked), pose));
      gaps.push(landmarks[4].distanceTo(landmarks[6]));
    });
    expect(gaps.length).toBeGreaterThan(80);
    // 拇指尖到食指近端指间关节：握在拳里约 2.5cm，翘起时 6~7cm
    expect(median(gaps)).toBeLessThan(0.035);
    expect(Math.max(...gaps)).toBeLessThan(0.045);
  });

  /**
   * 同一段录制：张开的左手手背朝镜头，侧过去约 90° 停住（约第 26~58 帧），再转回来。手型一直没变。
   * 侧面时拇指收与不收两个解与画面对得一样好（代价差不到 1），此前定期多起点求解凭噪声换到了收进去的解：
   * 拇指抬起、内收、旋转都多出 20° 以上，折进掌心。侧面输出的拇指与手背朝镜头时应相差不到 15°
   * （两个视角下 MediaPipe 的偏差不同，掌指关节约差 13°）。
   */
  recordingTest('side-turn-recording.json', '真实录制的张开的手侧过去：拇指不折进掌心', (frames) => {
    const controller = new HandsController(asset, new MeshBasicMaterial());
    const thumb = fingerAngles('thumb');
    const front: number[][] = [];
    const side: number[][] = [];
    frames.forEach(({ time, frame }, k) => {
      const angles = controller.track(frame, time)?.angles.left;
      if (!angles) return;
      const values = thumb.map((i) => MathUtils.radToDeg(angles[i]));
      if (k >= 12 && k <= 24) front.push(values);
      else if (k >= 30 && k <= 56) side.push(values);
    });
    expect(side.length).toBeGreaterThan(20);
    thumb.forEach((_, j) => {
      const reference = median(front.map((v) => v[j]));
      for (const v of side) expect(Math.abs(v[j] - reference)).toBeLessThan(15);
    });
  });

  /**
   * 真实录制的掌上手枪（test/data/gun-on-palm-recording.json）：两手分开离开画面时，最后一帧 MediaPipe
   * 把同一只手检测了两次、都判成右手。重复的那份不能被硬塞给另一侧（按另一侧拟合不上，会把那只手
   * 揉成一团、叠在这只手上），另一只手应保持上一帧的结果。
   */
  recordingTest('gun-on-palm-recording.json', '同一只手被检测两次时不顶替另一只手', (recording) => {
    const frames = recording.filter(({ frame }) => frame.hands.length > 0);
    const controller = new HandsController(asset, new MeshBasicMaterial());
    const state: AppState = createInitialState('zh');
    state.source = 'camera';
    const last = frames.pop()!;
    for (const { time, frame } of frames) {
      const tracked = controller.track(frame, time);
      if (tracked) applyTracking(state, tracked);
    }
    expect(last.frame.hands.map((h) => h.side)).toEqual(['right', 'right']);
    const before = structuredClone(state.angles);
    const tracked = controller.track(last.frame, last.time)!;
    const updated = Object.keys(tracked.angles) as HandSide[];
    expect(updated).toHaveLength(1);
    applyTracking(state, tracked);
    const kept = updated[0] === 'right' ? 'left' : 'right';
    expect(state.angles[kept]).toEqual(before[kept]);
  });
});

/** 连续追踪同一帧双手，返回平滑到位后的控制器 */
function trackBoth(frame: TrackingFrame): HandsController {
  const controller = new HandsController(asset, new MeshBasicMaterial());
  const state: AppState = createInitialState('zh');
  state.source = 'camera';
  for (let k = 0; k < 10; k++) {
    applyTracking(state, controller.track(frame, k * 33)!);
    controller.sync(state);
  }
  controller.update(100);
  expect(shownSides(state)).toEqual(['right', 'left']);
  return controller;
}

/** 手的各关节在世界中的位置 */
function jointsOf(hand: HandModel): Vector3[] {
  hand.root.updateWorldMatrix(true, true);
  return hand.mesh.skeleton.bones.map((b) => b.getWorldPosition(new Vector3()));
}

/** 显示的两只手之间最深的穿插（超出软组织可压缩量的部分，毫米） */
function deepestPenetration(controller: HandsController): number {
  const capsules = handCapsules(measureGirth(asset));
  const [r, l] = [controller.hands.right, controller.hands.left].map((hand) => new CapsuleAxes(capsules).update(jointsOf(hand)));
  return Math.max(...capsules.flatMap((_, i) => capsules.map((_, j) => penetration(r, i, l, j))));
}

/** 录制中手指已插进对方指缝的时刻（毫秒）：之前两手还在靠近 */
const INTERLACED_FROM = 300;

function median(values: number[]): number {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}
