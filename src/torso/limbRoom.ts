import { Vector3 } from 'three';
import { LEG_SAMPLES, legClearance } from './legContact';
import { angleBetween } from '../math/rotation';
import { BodyShape, limbJoints } from './bodyShape';
import { perFigure, type Figure } from './figures';
import { TORSO_UPPER, createTorsoPose, jointDofs, torsoPoseFromAngles, type TorsoAngles } from './joints';
import { SIDES, articulate, createFrames, interpolateFrames, limbName, torsoJoint, type TorsoFrames } from './skeleton';

// 上装通过前臂中轴检查袖子所需空间。下装直接检查腿脚网格的表面间距。
export const ARM_RADIUS = 0.055;
const FOREARM = [0, 0.25, 0.5, 0.75, 1] as const;
export const roomSamples = (figure: Figure) => (figure.half === 'lower' ? LEG_SAMPLES : FOREARM.length) * SIDES.length;
/** 沿路检查时相邻两处各关节最多转过多少（弧度）：手腕因此最多移动约 3cm，跨不过躯干 */
const STRIDE = 0.05;
/** 碰到身体的那一步再二分几次：停得离身体的距离误差在毫米以内 */
const REFINEMENTS = 5;

/** 固定骨盆，肢体间隙与地面高度无关。返回值复用到下次调用。 */
export function jointFrames(figure: Figure, angles: TorsoAngles): TorsoFrames {
  return articulate(torsoPoseFromAngles(angles, pose), framesOf(figure));
}

/** 扣除所需空间后的净间距（米）。负值表示空间不足。 */
export function limbClearance(frames: TorsoFrames, out: Float64Array): Float64Array {
  const { figure, p } = frames;
  if (figure.half === 'lower') return legClearance(frames, out);
  const body = bodyOf(figure).setPose(frames);
  const { trunk, limb } = body.parts;
  let n = 0;
  SIDES.forEach((side, s) => {
    const [, bend, end] = limbJoints(figure, side);
    const opposite = limb[SIDES[1 - s]];
    for (const place of FOREARM) {
      at.lerpVectors(p[bend], p[end], place);
      out[n++] = body.distance(at.x, at.y, at.z, trunk | opposite) - ARM_RADIUS;
    }
  });
  return out;
}

const hips = SIDES.map((side) => {
  const joint = torsoJoint(limbName('hip', side));
  const axes = jointDofs(joint);
  return {
    sideways: axes.find((d) => d.key === 'sideways')!.index,
    rotation: axes.find((d) => d.key === 'rotation')!.index,
    swing: axes.filter((d) => !d.twist).map((d) => d.index),
  };
});

/** 只处理单腿收膝，直接转髋、摆脚踝或批量换姿势时不干预。 */
export function closingHip(figure: Figure, from: TorsoAngles, to: TorsoAngles) {
  if (figure.half !== 'lower') return;
  return hips.find(({ sideways, swing }) =>
    to[sideways] < from[sideways] && from.every((a, i) => a === to[i] || swing.includes(i)));
}

/** 两条腿的远端离对侧腿最近的距离。大腿和膝盖仍由整条腿的检查决定能否继续收拢。 */
function shinClearance(figure: Figure, angles: TorsoAngles): number {
  legClearance(jointFrames(figure, angles), room);
  let gap = Infinity;
  for (let i = 0; i < LEG_SAMPLES * SIDES.length; i++) {
    if (i % LEG_SAMPLES !== 0) gap = Math.min(gap, room[i]);
  }
  return gap;
}

/** 屈膝时内收大腿，踝往往比膝先靠拢。只在此时绕大腿长轴转动，找出小腿刚好让开的角度。 */
function clearShin(figure: Figure, angles: TorsoAngles, rotation: number, maxTurn: number): void {
  const gap = shinClearance(figure, angles);
  if (gap >= LIMIT) return;
  const start = angles[rotation];
  const limit = Math.min(start + maxTurn, TORSO_UPPER[rotation]);
  let low = start, high = start, previous = gap;
  while (high < limit) {
    high = Math.min(high + STRIDE, limit);
    angles[rotation] = high;
    const next = shinClearance(figure, angles);
    if (next >= 0) {
      for (let k = 0; k < REFINEMENTS; k++) {
        angles[rotation] = (low + high) / 2;
        if (shinClearance(figure, angles) < 0) low = angles[rotation];
        else high = angles[rotation];
      }
      angles[rotation] = high;
      return;
    }
    if (next <= previous) break;
    previous = next;
    low = high;
  }
  angles[rotation] = start;
}

/**
 * 从 from 走向 to（各关节角度线性变化），手臂、腿碰到身体就停下，返回走到的角度；一路畅通时就是 to。
 * 一开始就陷在身体里时不拦，这样总能把手臂拿出来
 */
export function approach(figure: Figure, from: TorsoAngles, to: TorsoAngles): TorsoAngles {
  const hip = closingHip(figure, from, to);
  let last: TorsoAngles = from;
  const between = (t: number) => {
    if (t === 0) return from;
    const angles = t === 1 ? [...to] : from.map((a, i) => a + (to[i] - a) * t);
    // 限制联动角度，直腿时不能为挪动几毫米而大幅扭脚。
    if (hip) clearShin(figure, angles, hip.rotation, 2 * (from[hip.sideways] - angles[hip.sideways]));
    last = angles;
    return angles;
  };
  const largest = from.reduce((max, a, i) => Math.max(max, Math.abs(to[i] - a)), 0);
  const t = clearUntil(Math.ceil(largest / STRIDE), (share) => jointFrames(figure, between(share)));
  return t === 1 ? last : between(t);
}

/** 从姿态 from 直接插值到 to，手臂、腿一路上碰不碰得到身体 */
export function directlyClear(from: TorsoFrames, to: TorsoFrames): boolean {
  const frames = framesOf(from.figure);
  const largest = from.q.reduce((max, q, j) => Math.max(max, angleBetween(q, to.q[j])), 0);
  return clearUntil(Math.ceil(largest / STRIDE), (share) => interpolateFrames(from, to, share, frames)) === 1;
}

/** 分 steps 步从 0 走到 1，poseAt 给出途中的姿态：返回手臂碰到身体之前走到哪里 */
function clearUntil(steps: number, poseAt: (share: number) => TorsoFrames): number {
  let reached = 0;
  // 各侧肢体不能近于多少：一开始就陷在身体里的先放行，到了外面再拦
  let minimum = nearestClearance(poseAt(0)).map((d) => (d < -SUNK ? -Infinity : Math.min(d, LIMIT)));
  const tryStep = (share: number) => {
    const next = nearestClearance(poseAt(share));
    if (next.some((d, arm) => d < minimum[arm])) return false;
    minimum = minimum.map((f, arm) => (next[arm] >= LIMIT ? LIMIT : f));
    reached = share;
    return true;
  };
  for (let s = 1; s <= steps; s++) {
    if (tryStep(s / steps)) continue;
    let blocked = s / steps;
    for (let k = 0; k < REFINEMENTS; k++) {
      const middle = (reached + blocked) / 2;
      if (!tryStep(middle)) blocked = middle;
    }
    return reached;
  }
  return 1;
}

/** 两条前臂（腿）各自离身体最近的一处的距离（米） */
export function nearestClearance(frames: TorsoFrames): number[] {
  limbClearance(frames, room);
  const count = roomSamples(frames.figure) / SIDES.length;
  return SIDES.map((_, side) => Math.min(...room.subarray(side * count, (side + 1) * count)));
}

/** 净间距低于零这么多（米）才算陷在身体里；不到的是插值、舍入的出入 */
const SUNK = 0.01;
/** 判断时留出数值误差（米） */
const LIMIT = -1e-5;

const bodyOf = perFigure((figure) => new BodyShape(figure));
const framesOf = perFigure(createFrames);
const pose = createTorsoPose();
const at = new Vector3();
const room = new Float64Array(Math.max(FOREARM.length, LEG_SAMPLES) * SIDES.length);
