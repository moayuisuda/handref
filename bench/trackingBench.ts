import { Matrix4, Quaternion, Vector3 } from 'three';
import { HandsController } from '../src/app/HandsController';
import { measureGirth } from '../src/hand/girth';
import { HandModel, type HandFrame } from '../src/hand/HandModel';
import { forwardKinematics } from '../src/hand/kinematics';
import { poseFromAngles, type JointAngles } from '../src/hand/joints';
import { anglesFromParams, copyPose, createPose, type HandPose } from '../src/hand/pose';
import { anglesById } from '../src/hand/presets';
import { FINGER_CHAINS, JOINT_COUNT, LONG_FINGERS, WRIST, jointIndex, type HandSide } from '../src/hand/skeleton';
import { applyPreset, applyTracking, createInitialState, freezeTracking, shownSides, type AppState } from '../src/state';
import { CapsuleAxes, ThumbCollision, handCapsules, penetration, surfaceDistance } from '../src/tracking/collision';
import type { TrackingFrame } from '../src/tracking/HandTracker';
import { heldoutPoses } from './heldout';
import { asset, camera, detect, look, material, scene } from './harness';

/**
 * 追踪基准：用已知手型渲染模型 → 交给真实的 MediaPipe 识别 → 走与网站相同的 HandsController 拟合，
 * 比较还原出的各屈曲关节角度与真值。真值有两类：手工预设手型，以及真实手势——InterHand2.6M 中姿态先验没见过的场次
 * （bench/data/heldout-poses.json，由 bench/posePrior.ts 生成），后者衡量先验对真实用户的效果。场景：
 *   - 单帧：随机视角，每帧从零求解（刚检测到手的情形），手背朝镜头、掌心朝镜头两个半球分开统计；
 *   - 连续：镜头沿三条轨迹缓慢绕手转动（各 3 秒、30fps），模拟持续追踪，另统计帧间抖动与定格平均后的误差；
 *   - 双手：镜像对称的双手，统计整手朝向误差；
 *   - 动作：镜头固定，手型依次变换，确认追踪不滞后。
 * 手是静止的，所以估计角度的帧间变化全是抖动。
 * 「拇指」为拇指尖相对手掌的位置误差（毫米）：拇指腕掌关节的外展、内收决定拇指伸向哪里，屈曲角反映不出来；
 * 偏差超过 THUMB_WRONG 记为一次「拇指错」（张开的拇指被还原成收在掌下之类）。
 * 「穿插」统计拇指明显穿进其余手指或手掌（超出软组织压缩量 VISIBLE_PENETRATION 以上）的帧数，角误差反映不出这种明显的错误。
 */
const FRAME_MS = 33;
/** 角度误差超过此值（度）记为一次「大错」：手指明显摆错而非噪声 */
const BAD_ERROR = 45;

const out = document.getElementById('out')!;

/** 参与比较的屈曲关节：拇指两节 + 四指的掌指与近端指间关节 */
const FLEX_JOINTS = [FINGER_CHAINS.thumb[1], FINGER_CHAINS.thumb[2], ...LONG_FINGERS.flatMap((f) => [FINGER_CHAINS[f][1], FINGER_CHAINS[f][2]])].map(jointIndex);

/** 关节相对静止姿态绕局部 X 轴的屈曲角（度） */
const flexOf = (pose: HandPose, joint: number) => {
  const q = asset.rig.localQuaternions[joint].clone().invert().multiply(pose[joint]);
  return (-2 * Math.atan2(q.x, q.w) * 180) / Math.PI;
};
const flexes = (pose: HandPose) => FLEX_JOINTS.map((j) => flexOf(pose, j));

const collision = new ThumbCollision(measureGirth(asset));
const collisionOut = new Float64Array(collision.count);
const jointQ = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
const jointP = Array.from({ length: JOINT_COUNT }, () => new Vector3());
const THUMB_TIP = jointIndex(FINGER_CHAINS.thumb[3]);
const handPose = createPose(asset.rig);
/** 拇指尖相对手腕的位置（手自身的坐标系，与整手朝向无关） */
function thumbTip(pose: HandPose): Vector3 {
  copyPose(handPose, pose)[WRIST].copy(asset.rig.localQuaternions[WRIST]);
  forwardKinematics(asset.rig, handPose, jointQ, jointP);
  return jointP[THUMB_TIP].clone().sub(jointP[WRIST]);
}
/** 拇指尖偏差超过此值（米）记为「拇指错」 */
const THUMB_WRONG = 0.03;

/** 记为「穿插」的相交深度（毫米，超出软组织压缩量的部分） */
const VISIBLE_PENETRATION = 3;
/** 拇指是否明显穿进其余手指或手掌。约束残差 = 超出软组织压缩量的相交深度 / 1mm */
function penetrates(pose: HandPose): boolean {
  forwardKinematics(asset.rig, pose, jointQ, jointP);
  collision.write(jointP, collisionOut, 0);
  return collisionOut.some((r) => r > VISIBLE_PENETRATION);
}

const trackingState = (): AppState => {
  const s = createInitialState('zh');
  s.source = 'camera';
  return s;
};

/** 与网站相同的数据流：追踪结果写入状态，手的姿态与摆放由状态生成 */
function trackFrame(controller: HandsController, state: AppState, frame: TrackingFrame, now: number): void {
  const tracked = controller.track(frame, now);
  if (!tracked) return;
  applyTracking(state, tracked);
  controller.sync(state);
}

/** 作为真值的手型：名称与关节角度 */
interface Truth {
  readonly name: string;
  readonly angles: JointAngles;
}
const presetTruth = (id: string): Truth => ({ name: id, angles: anglesById(id) });

/** 摆出真值手型 */
function truthScene({ angles }: Truth): { truth: number[]; thumb: Vector3; dispose: () => void } {
  const s = createInitialState('zh');
  s.angles.right = angles.slice();
  const source = new HandsController(asset, material);
  source.sync(s);
  source.update(100);
  scene.add(source.group);
  source.group.updateMatrixWorld(true);
  return { truth: flexes(source.hands.right.pose), thumb: thumbTip(source.hands.right.pose), dispose: () => scene.remove(source.group) };
}

/**
 * 网站镜像显示（像照镜子）：真实的 side 手显示为另一只，整个场景沿 X 镜像。与真值比较时取对应的那只显示的手；
 * 关节角、手的局部量、距离与远近（Z）镜像下不变，画面方向的量用 unmirror 沿 X 翻回
 */
const shown = (controller: HandsController, side: HandSide): HandModel => controller.hands[side === 'right' ? 'left' : 'right'];
const unmirror = (v: Vector3): Vector3 => v.setX(-v.x);

/** 拟合结果（让显示的姿态直接到达目标）与真值逐关节比较 */
function estimate(controller: HandsController, side: HandSide): number[] {
  controller.update(100);
  return flexes(shown(controller, side).pose);
}

/** 拇指尖误差的汇总：平均偏差与「拇指错」次数 */
const thumbLine = (errors: number[]) => `thumb ${(mean(errors) * 1000).toFixed(0)}mm outliers ${errors.filter((e) => e > THUMB_WRONG).length}`;
const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN);
const absDiff = (a: number[], b: number[]) => a.map((x, i) => Math.abs(x - b[i]));

/**
 * 单帧：随机视角，每帧新建控制器（从零求解）。facing 为朝向镜头的一面：镜头在手背一侧（+Z 半球）或掌心一侧（−Z 半球）。
 * 掌心朝镜头时手掌倾斜与拇指抬起都主要沿视线方向，只能靠深度区分，单独统计。
 */
function singleFrames(hand: Truth, facing: 'dorsal' | 'palm', n = 40, distance = 0.55, seed = 21): SingleResult {
  const { truth, thumb, dispose } = truthScene(hand);
  const thumbErrors: number[] = [];
  let r = seed;
  const random = () => (r = (r * 16807) % 2147483647) / 2147483647;
  let detected = 0;
  let sideWrong = 0;
  let ms = 0;
  let penetrated = 0;
  const errors: number[] = [];
  for (let k = 0; k < n; k++) {
    const z = (facing === 'dorsal' ? 1 : -1) * (0.2 + 0.8 * random());
    const phi = 2 * Math.PI * random();
    const ring = Math.sqrt(1 - z * z);
    look(new Vector3(ring * Math.cos(phi), ring * Math.sin(phi), z).multiplyScalar(distance));
    const frame = detect();
    if (frame.hands.length === 0) continue;
    detected++;
    const controller = new HandsController(asset, material);
    const t0 = performance.now();
    trackFrame(controller, trackingState(), frame, 1e6);
    ms += performance.now() - t0;
    if (!shown(controller, 'right').visible || shown(controller, 'left').visible) {
      sideWrong++;
      continue;
    }
    errors.push(...absDiff(estimate(controller, 'right'), truth));
    if (penetrates(shown(controller, 'right').pose)) penetrated++;
    thumbErrors.push(thumbTip(shown(controller, 'right').pose).distanceTo(thumb));
  }
  dispose();
  return { name: hand.name, n, detected, sideWrong, errors, penetrated, thumbErrors, ms };
}

interface SingleResult {
  name: string;
  n: number;
  detected: number;
  sideWrong: number;
  errors: number[];
  penetrated: number;
  thumbErrors: number[];
  ms: number;
}

/** 单帧结果（可多个手型合并）汇总成一行 */
function singleLine(name: string, results: SingleResult[]): { line: string; error: number } {
  const sum = (f: (r: SingleResult) => number) => results.reduce((s, r) => s + f(r), 0);
  const errors = results.flatMap((r) => r.errors);
  const error = mean(errors);
  const detected = sum((r) => r.detected);
  return {
    error,
    line: `${name.padEnd(8)} detected ${detected}/${sum((r) => r.n)} wrong side ${sum((r) => r.sideWrong)} | angle error ${error.toFixed(1)}° large errors ${errors.filter((e) => e > BAD_ERROR).length} penetration ${sum((r) => r.penetrated)} | ${thumbLine(results.flatMap((r) => r.thumbErrors))} | ${(sum((r) => r.ms) / Math.max(1, detected)).toFixed(1)}ms`,
  };
}

/** 连续追踪的镜头轨迹：起始方位角、仰角与转动方向（绕手各转约 60°，覆盖手背、侧面、掌心等不同视角） */
const ORBITS = [
  { azimuth: 0.6, elevation: 0.35, step: 0.012 },
  { azimuth: -0.8, elevation: 0.1, step: 0.012 },
  { azimuth: 2.4, elevation: -0.2, step: -0.012 },
];

/** 连续：镜头缓慢绕手转动，持续追踪；每条轨迹结束时定格 */
function sequence(hand: Truth, frames = 90): { line: string; error: number; jitter: number; frozen: number } {
  const { truth, thumb, dispose } = truthScene(hand);
  const thumbErrors: number[] = [];
  const errors: number[] = [];
  const jitter: number[] = [];
  const frozen: number[] = [];
  let tracked = 0;
  let penetrated = 0;
  for (const orbit of ORBITS) {
    const controller = new HandsController(asset, material);
    const state = trackingState();
    let previous: number[] | null = null;
    for (let k = 0; k < frames; k++) {
      const a = orbit.azimuth + k * orbit.step;
      const b = orbit.elevation + 0.1 * Math.sin(k * 0.05);
      look(new Vector3(Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b)).multiplyScalar(0.45));
      const frame = detect();
      trackFrame(controller, state, frame, k * FRAME_MS);
      if (frame.hands.length === 0 || !shown(controller, 'right').visible) {
        previous = null;
        continue;
      }
      tracked++;
      const current = estimate(controller, 'right');
      errors.push(...absDiff(current, truth));
      if (penetrates(shown(controller, 'right').pose)) penetrated++;
      thumbErrors.push(thumbTip(shown(controller, 'right').pose).distanceTo(thumb));
      if (previous) jitter.push(mean(absDiff(current, previous)));
      previous = current;
    }
    // 定格：取最后一段时间的平均
    if (!shown(controller, 'right').visible) continue;
    freezeTracking(state, controller.settle(shownSides(state)));
    controller.sync(state);
    frozen.push(mean(absDiff(estimate(controller, 'right'), truth)));
  }
  dispose();
  const perJoint = FLEX_JOINTS.map((_, j) => mean(errors.filter((_, i) => i % FLEX_JOINTS.length === j)).toFixed(0)).join(' ');
  const result = { error: mean(errors), jitter: mean(jitter), frozen: mean(frozen) };
  return {
    ...result,
    line: `${hand.name.padEnd(8)} [${perJoint}] tracked ${tracked}/${frames * ORBITS.length} | angle error ${result.error.toFixed(1)}° large errors ${errors.filter((e) => e > BAD_ERROR).length} penetration ${penetrated} | ${thumbLine(thumbErrors)} | jitter ${result.jitter.toFixed(2)}° | frozen ${result.frozen.toFixed(1)}°`,
  };
}

/**
 * 动作：镜头固定，手按预设之间的平滑过渡（与网站切换手型相同的速率，约 0.1 秒时间常数）依次变换手型，
 * 真值逐帧变化。用来确认时序先验不会让追踪明显滞后。
 */
function motion(view: Vector3, poses: string[], framesPerPose = 30): string {
  const s = createInitialState('zh');
  const source = new HandsController(asset, material);
  applyPreset(s, poses[0]);
  source.sync(s);
  source.update(100);
  scene.add(source.group);
  look(view);
  const controller = new HandsController(asset, material);
  const state = trackingState();
  const errors: number[] = [];
  let tracked = 0;
  let k = 0;
  for (const pose of poses.slice(1)) {
    applyPreset(s, pose);
    source.sync(s);
    for (let i = 0; i < framesPerPose; i++, k++) {
      source.update(FRAME_MS / 1000);
      source.group.updateMatrixWorld(true);
      const frame = detect();
      trackFrame(controller, state, frame, k * FRAME_MS);
      if (frame.hands.length === 0 || !shown(controller, 'right').visible) continue;
      tracked++;
      errors.push(...absDiff(estimate(controller, 'right'), flexes(source.hands.right.pose)));
    }
  }
  scene.remove(source.group);
  return `${poses.join('→')} tracked ${tracked}/${k} | angle error ${mean(errors).toFixed(1)}° large errors ${errors.filter((e) => e > BAD_ERROR).length}`;
}

/** 手部坐标系两个方向（手指、手背）的夹角误差（度） */
const frameError = (a: HandFrame, b: HandFrame) => [a.fingers.angleTo(b.fingers), a.dorsal.angleTo(b.dorsal)].map((r) => (r * 180) / Math.PI);

/**
 * 双手：两只手镜像对称地并排摆放（预设的双手摆放），从多个视角持续追踪，统计每只手整手朝向的误差。
 * 两只手各自独立拟合，系统性的朝向偏差会让对称的姿势还原得不对称。
 */
function twoHands(pose: string): { line: string; error: number } {
  const s = createInitialState('zh');
  s.handsMode = 'both';
  for (const side of ['right', 'left'] as const) {
    s.editSide = side;
    applyPreset(s, pose);
  }
  const truth = new HandsController(asset, material);
  truth.sync(s);
  truth.update(100);
  scene.add(truth.group);
  truth.group.updateMatrixWorld(true);

  const errors: number[] = [];
  let views = 0;
  for (const view of TWO_HAND_VIEWS) {
    look(view);
    const toCamera = camera.quaternion.clone().invert();
    const controller = new HandsController(asset, material);
    const state = trackingState();
    for (let k = 0; k < 10; k++) trackFrame(controller, state, detect(), k * FRAME_MS);
    if (state.handsMode !== 'both') continue;
    views++;
    controller.update(100);
    for (const side of ['right', 'left'] as const) {
      const t = truth.hands[side].frame();
      for (const v of [t.fingers, t.dorsal, t.radial]) v.applyQuaternion(toCamera);
      const e = shown(controller, side).frame();
      for (const v of [e.fingers, e.dorsal, e.radial]) unmirror(v);
      errors.push(...frameError(t, e));
    }
  }
  scene.remove(truth.group);
  const error = mean(errors);
  return { error, line: `${pose.padEnd(8)} both detected ${views}/${TWO_HAND_VIEWS.length} | orientation error ${error.toFixed(1)}° max ${Math.max(...errors).toFixed(1)}°` };
}

/** 双手场景的镜头位置：手背、掌心朝镜头，以及斜上、斜下等视角 */
const TWO_HAND_VIEWS = [
  new Vector3(0, 0, 0.45),
  new Vector3(0, 0, -0.45),
  new Vector3(0.1, 0.25, -0.4),
  new Vector3(-0.15, -0.15, -0.4),
  new Vector3(0.2, 0.1, 0.4),
  new Vector3(-0.1, 0.3, 0.35),
];

/**
 * 双手接触：两手摆成接触的姿势（真值不穿插），从多个视角持续追踪。
 * 单目只能由画面中手的大小推算远近，两手的前后关系很含糊：统计还原出的两手远近差相对真值的偏差
 * （十指交叉被还原成一前一后叠放时，偏差约一个指粗）与两只手之间最深的穿插。
 */
interface Interaction {
  name: string;
  /** 两只手（互为镜像）共用的手型 */
  angles: JointAngles;
  /** 两手指尖越过对方的长度（米），决定两手中心沿手指方向的距离 */
  overlap: number;
  /** 左手相对右手的横向错开（米） */
  sideways: number;
  /** 左手绕手背法线相对右手的转角（度），0 为手指平行相对 */
  cross: number;
  /** 左手叠在右手手背一侧：沿手背方向抬到刚好不穿插 */
  stacked: boolean;
}

/**
 * 十指交叉的手型：四指张开、掌指关节略屈，指缝容得下另一只手的手指。
 * 数值搜索得出：两手指尖越过对方 9cm（插到指蹼）、错开 1.4cm 时真值不穿插（预设的张开、放松、并拢手型指缝太窄，交叉深了必然穿插）。
 */
const INTERLACE_FINGER = { base: 15, curl: 0, spread: 12 };
const INTERLACE_HAND = anglesFromParams({
  thumb: { across: -10, lift: 0, curl: 0, twist: 0 },
  index: INTERLACE_FINGER,
  middle: INTERLACE_FINGER,
  ring: INTERLACE_FINGER,
  pinky: INTERLACE_FINGER,
});

/**
 * 两手手背都朝 -Z，右手手指朝 +X，左手为其镜像（手指朝 -X）：
 *   - 指尖交叉：手指各伸进对方指缝 4.5cm、错开 1.6cm（test/HandsController.test.ts 同一构型）；
 *   - 十指交叉：手指深深插进对方指缝；
 *   - 交叉叠放：左手斜搭在右手手背与手指上（两手手指成 35°）。
 */
const INTERACTIONS: Interaction[] = [
  { name: 'Fingertips', angles: anglesById('open'), overlap: 0.045, sideways: 0.016, cross: 0, stacked: false },
  { name: 'Interlaced', angles: INTERLACE_HAND, overlap: 0.09, sideways: 0.014, cross: 0, stacked: false },
  { name: 'Stacked', angles: anglesById('relaxed'), overlap: 0.08, sideways: 0, cross: 35, stacked: true },
];

const INTERACTION_VIEWS = [
  new Vector3(0, 0, -0.45),
  new Vector3(0, 0, 0.45),
  new Vector3(0.1, 0.25, -0.4),
  new Vector3(-0.1, 0.2, 0.4),
  new Vector3(0.15, -0.2, -0.4),
  new Vector3(-0.2, -0.1, 0.4),
];
const DORSAL = new Vector3(0, 0, -1);
/** 叠放时每次抬高的量（米） */
const LIFT_STEP = 0.002;
/** 真值中表面间距不超过此值（米）的两手骨段对视为相贴 */
const TOUCHING = 0.003;

/** 两手真值摆成 setup 的构型；apart > 0 时左手沿手指方向退开 apart 米（尚未交叉） */
function stageInteraction(setup: Interaction) {
  const truth = { right: new HandModel(asset, material, 'right'), left: new HandModel(asset, material, 'left') };
  for (const hand of [truth.right, truth.left]) {
    hand.applyPose(poseFromAngles(asset.rig, setup.angles, createPose(asset.rig)));
    scene.add(hand.root);
  }
  // 手指朝 +X、手背朝 -Z（按右手求出；左手在镜像节点下用同一朝向，即右手的镜像：手指朝 -X）
  const f = truth.right.frame();
  const from = new Matrix4().makeBasis(f.fingers, f.dorsal, new Vector3().crossVectors(f.fingers, f.dorsal));
  const x = new Vector3(1, 0, 0);
  const to = new Matrix4().makeBasis(x, DORSAL, new Vector3().crossVectors(x, DORSAL));
  const facing = new Quaternion().setFromRotationMatrix(to.multiply(from.transpose()));
  truth.right.placement.quaternion.copy(facing);
  truth.left.placement.quaternion.setFromAxisAngle(DORSAL, (setup.cross * Math.PI) / 180).multiply(facing);
  // 指尖越过对方 overlap：右手中心在 -shift，左手中心（镜像后）在 +shift
  truth.right.root.updateWorldMatrix(true, true);
  const tip = Math.max(...truth.right.mesh.skeleton.bones.map((b) => b.getWorldPosition(new Vector3()).x));
  const shift = tip - setup.overlap / 2;
  truth.right.placement.position.set(-shift, 0, 0);
  // 左手在镜像节点下：局部 X 取反
  truth.left.placement.position.set(-shift, setup.sideways, 0);
  while (setup.stacked && handsPenetration(truth.right, truth.left) > 0) truth.left.placement.position.z -= LIFT_STEP;
  const lift = truth.left.placement.position.z;
  const place = (apart: number) => truth.left.placement.position.set(-shift - apart, setup.sideways, lift);
  const remove = () => [truth.right, truth.left].forEach((hand) => scene.remove(hand.root));
  return { truth, place, remove };
}

/** 两手中心（各关节平均）之间的向量，在镜头坐标系中 */
function between(right: Vector3[], left: Vector3[], toCamera: Matrix4 | null): Vector3 {
  const centerOf = (joints: Vector3[]) => joints.reduce((sum, p) => sum.add(p), new Vector3()).divideScalar(joints.length);
  const v = centerOf(left).sub(centerOf(right));
  const length = v.length();
  return toCamera ? v.transformDirection(toCamera).multiplyScalar(length) : v;
}

function interaction(setup: Interaction): string {
  const { truth, remove } = stageInteraction(setup);
  const truthPenetration = handsPenetration(truth.right, truth.left);
  // 真值中相贴的骨段对
  const touching = touchingPairs(truth.right, truth.left);

  const gaps: number[] = [];
  const depthErrors: number[] = [];
  const penetrations: number[] = [];
  let views = 0;
  for (const view of INTERACTION_VIEWS) {
    look(view);
    const controller = new HandsController(asset, material);
    const state = trackingState();
    for (let k = 0; k < 10; k++) trackFrame(controller, state, detect(), k * FRAME_MS);
    if (state.handsMode !== 'both') continue;
    views++;
    controller.update(100);
    const toCamera = camera.matrixWorldInverse;
    const center = (hand: HandModel) => hand.placement.getWorldPosition(new Vector3()).applyMatrix4(toCamera);
    const truthDifference = center(truth.left).z - center(truth.right).z;
    const [right, left] = [shown(controller, 'right'), shown(controller, 'left')];
    const estimated = left.placement.position.z - right.placement.position.z;
    depthErrors.push(Math.abs(estimated - truthDifference));
    gaps.push(contactGap(touching, right, left));
    penetrations.push(handsPenetration(right, left));
  }
  remove();
  const mm = (v: number) => `${(v * 1000).toFixed(0)}mm`;
  return `${setup.name.padEnd(8)} both detected ${views}/${INTERACTION_VIEWS.length} | contact gap ${mm(mean(gaps))} max ${mm(Math.max(...gaps))} | depth error ${mm(mean(depthErrors))} max ${mm(Math.max(...depthErrors))} | penetration ${mean(penetrations).toFixed(1)}mm max ${Math.max(...penetrations).toFixed(1)}mm (reference ${truthPenetration.toFixed(1)}mm)`;
}

/** 交叉过程：左手从退开 APPROACH_FROM 处沿手指方向滑进对方指缝（APPROACH_FRAMES 帧），再保持 HOLD_FRAMES 帧 */
const APPROACH_FROM = 0.08;
const APPROACH_FRAMES = 45;
const HOLD_FRAMES = 30;

/**
 * 连续追踪两手从分开到交叉的过程（与网站相同，每帧接着上一帧求解），保持阶段统计：
 * 两手相对位置在画面方向上的偏差（被碰撞约束推开时变大）与相贴处间隙。
 */
function approach(setup: Interaction): string {
  const { truth, place, remove } = stageInteraction(setup);
  place(0);
  const touching = touchingPairs(truth.right, truth.left);

  const lateral: number[] = [];
  const gaps: number[] = [];
  for (const view of INTERACTION_VIEWS.slice(0, 4)) {
    look(view);
    const controller = new HandsController(asset, material);
    const state = trackingState();
    for (let k = 0; k < APPROACH_FRAMES + HOLD_FRAMES; k++) {
      place(APPROACH_FROM * Math.max(0, 1 - k / APPROACH_FRAMES));
      trackFrame(controller, state, detect(), k * FRAME_MS);
      if (k < APPROACH_FRAMES || state.handsMode !== 'both') continue;
      controller.update(100);
      const [right, left] = [shown(controller, 'right'), shown(controller, 'left')];
      const estimated = unmirror(between(worldJoints(right), worldJoints(left), null));
      const offset = estimated.sub(between(worldJoints(truth.right), worldJoints(truth.left), camera.matrixWorldInverse));
      lateral.push(Math.hypot(offset.x, offset.y));
      gaps.push(contactGap(touching, right, left));
    }
  }
  remove();
  const mm = (v: number) => `${(v * 1000).toFixed(0)}mm`;
  return `${setup.name.padEnd(8)} held frames ${lateral.length} | lateral error ${mm(mean(lateral))} max ${mm(Math.max(...lateral))} | contact gap ${mm(mean(gaps))} max ${mm(Math.max(...gaps))}`;
}

const interCapsules = handCapsules(measureGirth(asset));
/** 手的各关节在世界空间中的位置 */
function worldJoints(hand: HandModel): Vector3[] {
  hand.root.updateWorldMatrix(true, true);
  return hand.mesh.skeleton.bones.map((bone) => bone.getWorldPosition(new Vector3()));
}
/** 手的胶囊体轴线（世界空间） */
const axesOf = (hand: HandModel) => new CapsuleAxes(interCapsules).update(worldJoints(hand));
/** 两手所有胶囊体对 [a 的第 i 个, b 的第 j 个] */
const capsulePairs = interCapsules.flatMap((_, i) => interCapsules.map((_, j) => [i, j] as const));
/** 两只手之间最深的穿插（超出软组织压缩量的部分，毫米） */
function handsPenetration(a: HandModel, b: HandModel): number {
  const [pa, pb] = [axesOf(a), axesOf(b)];
  return Math.max(...capsulePairs.map(([i, j]) => penetration(pa, i, pb, j)));
}
/** 两手相贴（表面间距不超过 TOUCHING）的胶囊体对 */
function touchingPairs(a: HandModel, b: HandModel): (readonly [number, number])[] {
  const [pa, pb] = [axesOf(a), axesOf(b)];
  return capsulePairs.filter(([i, j]) => surfaceDistance(pa, i, pb, j) <= TOUCHING);
}
/** pairs 中各对在 a、b 之间的平均间隙（米，相交按 0） */
function contactGap(pairs: readonly (readonly [number, number])[], a: HandModel, b: HandModel): number {
  const [pa, pb] = [axesOf(a), axesOf(b)];
  return mean(pairs.map(([i, j]) => Math.max(0, surfaceDistance(pa, i, pb, j))));
}

// 可用 ?presets=gun,point 只跑部分手型，?scenes=interaction 只跑部分场景
const params = new URLSearchParams(location.search);
const PRESETS = params.get('presets')?.split(',') ?? ['point', 'victory', 'gun', 'fist', 'relaxed', 'ok', 'pinch', 'claw'];
const SCENES = params.get('scenes')?.split(',') ?? ['presets', 'real', 'pairs', 'interaction', 'motion'];
const MOTION = ['relaxed', 'fist', 'point', 'victory', 'open', 'pinch', 'relaxed'];
// 真实手势：每个手势少取几个视角，合并统计；连续追踪取前 REAL_SEQUENCES 个
const REAL_VIEWS = 10;
const REAL_SEQUENCES = 6;

const lines: string[] = [];
if (SCENES.includes('presets')) {
  const singles = PRESETS.map((p) => singleLine(p, [singleFrames(presetTruth(p), 'dorsal')]));
  const palmSingles = PRESETS.map((p) => singleLine(p, [singleFrames(presetTruth(p), 'palm')]));
  const sequences = PRESETS.map((p) => sequence(presetTruth(p)));
  lines.push(
    '== Single frame, back of hand (random views, independent fits)',
    ...singles.map((r) => r.line),
    '',
    '== Single frame, palm',
    ...palmSingles.map((r) => r.line),
    '',
    '== Tracking over three 3-second camera paths [thumb MCP/IP, then MCP/PIP from index to little finger]',
    ...sequences.map((r) => r.line),
    '',
    `== Mean | single frame back ${mean(singles.map((r) => r.error)).toFixed(1)}° palm ${mean(palmSingles.map((r) => r.error)).toFixed(1)}° | tracking ${mean(sequences.map((r) => r.error)).toFixed(1)}° jitter ${mean(sequences.map((r) => r.jitter)).toFixed(2)}° frozen ${mean(sequences.map((r) => r.frozen)).toFixed(1)}°`,
    '',
  );
}
if (SCENES.includes('real') && !heldoutPoses.length) {
  lines.push('Skipped real poses. Generate bench/data/heldout-poses.json with npm run learn-pose-prior.', '');
} else if (SCENES.includes('real')) {
  const real = heldoutPoses.map((angles, i) => ({ name: `real${i}`, angles }));
  const realSingles = (['dorsal', 'palm'] as const).map((facing) =>
    singleLine(facing === 'dorsal' ? 'back' : 'palm', real.map((hand) => singleFrames(hand, facing, REAL_VIEWS))),
  );
  const realSequences = real.slice(0, REAL_SEQUENCES).map((hand) => sequence(hand));
  lines.push(
    `== Held-out InterHand2.6M captures | ${real.length} poses, ${REAL_VIEWS} views per pose, sequences for the first ${REAL_SEQUENCES} poses`,
    ...realSingles.map((r) => r.line),
    ...realSequences.map((r) => r.line),
    `== Held-out mean | single frame back ${realSingles[0].error.toFixed(1)}° palm ${realSingles[1].error.toFixed(1)}° | tracking ${mean(realSequences.map((r) => r.error)).toFixed(1)}° frozen ${mean(realSequences.map((r) => r.frozen)).toFixed(1)}°`,
    '',
  );
}
if (SCENES.includes('pairs')) {
  const pairs = ['open', 'relaxed', 'flat', 'fist'].map((p) => twoHands(p));
  lines.push('== Mirrored pair, six views', ...pairs.map((r) => r.line), `== Mean orientation error ${mean(pairs.map((r) => r.error)).toFixed(1)}°`, '');
}
if (SCENES.includes('interaction')) {
  lines.push('== Hands moving into contact, measured during the hold', ...INTERACTIONS.map(approach), '');
  lines.push('== Two-hand contact | gap between corresponding contact points, relative depth error between hand centers', ...INTERACTIONS.map(interaction), '');
}
if (SCENES.includes('motion')) {
  lines.push('== Pose transitions, fixed camera', motion(new Vector3(0.25, 0.15, 0.35), MOTION), motion(new Vector3(-0.3, 0.1, 0.3), MOTION), '');
}
out.textContent = `${lines.join('\n')}\n\nCompleted at ${new Date().toLocaleTimeString()}`;
