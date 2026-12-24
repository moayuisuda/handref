import { Vector3 } from 'three';
import type { Seat } from './stool';
import type { HandSide } from '../hand/skeleton';
import { perFigure, type Figure, type Half } from './figures';
import { solveLeastSquares, type LeastSquaresProblem } from '../math/leastSquares';
import { TORSO_LOWER, TORSO_UPPER, createTorsoPose, jointDofs, torsoPoseFromAngles, type TorsoAngles } from './joints';
import { roomSamples, approach, closingHip, jointFrames, limbClearance, nearestClearance } from './limbRoom';
import { PELVIS, SIDES, limbName, createFrames, torsoForwardKinematics, torsoJoint, type LimbJoint, type TorsoFrames } from './skeleton';

/** 可以拖动的点：拖它来摆一个关节 */
export interface Handle {
  /** 所摆的关节：拖动后在面板上选中它 */
  joint: number;
  /** 拖动的点：那个关节末端的关节（躯干为颈根，上臂为肘，前臂为手腕） */
  end: number;
  /** 直接拖动这个点时可以转动的自由度 */
  dofs: readonly number[];
}

/** 一个关节的自由度：绕自身轴的转动，或其余的 */
const dofsOf = (joint: number, twist: boolean) => jointDofs(joint).filter((d) => !!d.twist === twist).map((d) => d.index);

/**
 * 拖颈根弯躯干；拖肘转上臂，拖手腕转前臂；拖膝转大腿，拖脚踝转小腿，拖脚尖勾脚：只动拖着的这一段，下面的跟着走，上面的不动。
 * 肘、膝只能弯，前臂、小腿朝哪边由上臂、大腿绕自身轴的转动决定：它不改变肘、膝的位置，归拖手腕、脚踝时用，拖肘、膝时不动
 */
export const HANDLES: Readonly<Record<Half, readonly Handle[]>> = {
  upper: [
    { joint: torsoJoint('chest'), end: torsoJoint('neck'), dofs: dofsOf(torsoJoint('chest'), false) },
    ...SIDES.flatMap((side) => limbHandles(side, 'shoulder', 'elbow', 'wrist')),
  ],
  // 骨盆只在面板里调节，画布上只显示双腿的控制点。
  lower: SIDES.flatMap((side) => {
    const [ankle, toe] = [torsoJoint(limbName('ankle', side)), torsoJoint(limbName('toe', side))];
    return [...limbHandles(side, 'hip', 'knee', 'ankle'), { joint: ankle, end: toe, dofs: dofsOf(ankle, false) }];
  }),
};

function limbHandles(side: HandSide, ...names: [LimbJoint, LimbJoint, LimbJoint]): Handle[] {
  const [root, bend, end] = names.map((joint) => torsoJoint(limbName(joint, side)));
  return [
    { joint: root, end: bend, dofs: dofsOf(root, false) },
    { joint: bend, end, dofs: [...dofsOf(root, true), ...dofsOf(bend, false)] },
  ];
}

/** 末端离目标 1cm 与各关节合计转过 1 弧度代价相当：够得着时误差在毫米以内 */
const POSITION_SIGMA = 0.01;
/** 手臂伸直时，肘稍弯并不改变伸出的长度，求解器看不出该往哪弯：从至少弯这么多（弧度）开始 */
const MIN_BEND = 0.05;
const ITERATIONS = 30;
/**
 * 手臂被身体挡住时绕着它滑过去：多让出一点（米），途中不会再碰上；每次最多接着滑几段。
 * 让不开 ROOM_SIGMA 与转过 1 弧度代价相当，比到达目标（POSITION_SIGMA）更要紧
 */
const SLEEVE_MARGIN = 0.006;
const ROOM_SIGMA = 0.002;
const SLIDES = 4;
/** 一段里各关节合计转过不到这么多（弧度）就算滑不动了 */
const STUCK = 1e-3;

/**
 * 拖动一个点：在各自由度的活动范围内，求使它最接近 target（人体空间，由 orbit.ts 给出）的关节角度。
 * start：开始拖动时的角度，尽量少偏离它（拖回原处就回到原来的姿势）；current：上一次的结果，从它开始求解，手臂连续地跟着走，
 * 走到关节的极限就停在那里，不会突然换成另一种摆法。途中手臂碰到身体，就停在身体外面、沿着它滑向离目标最近的地方
 */
export function reach(figure: Figure, { end, dofs }: Handle, start: TorsoAngles, current: TorsoAngles, target: Vector3, seat: Seat | null = null): TorsoAngles {
  // 指针目标在按下时的人台空间。固定这次拖动的骨盆高度，避免压脚尖时
  // 脚底自动对齐地面的位移抵消关节转动，让求解器误以为脚尖动不了。
  const goal = target.clone();
  if (figure.grounded) goal.y -= torsoFrames(figure, start, seat).p[PELVIS].y - figure.offsets[PELVIS].y;
  // 下装的净间距已经包含接触余量，不能再用袖子的绕障余量把两脚分开。
  const margin = figure.half === 'upper' ? SLEEVE_MARGIN : 0;
  const room = new Float64Array(roomSamples(figure));
  const angles = [...current];
  const write = (values: Float64Array) => dofs.forEach((i, k) => (angles[i] = values[k]));
  /** 从 from 出发求解，结果写入 angles。avoid：同时让手臂离开身体（慢得多，只在被挡住时用） */
  const solveFrom = (from: TorsoAngles, avoid: boolean) => {
    const problem: LeastSquaresProblem = {
      lower: Float64Array.from(dofs, (i) => TORSO_LOWER[i]),
      upper: Float64Array.from(dofs, (i) => TORSO_UPPER[i]),
      residualCount: 3 + dofs.length + (avoid ? room.length : 0),
      residuals(values, out) {
        write(values);
        const frames = jointFrames(figure, angles);
        offset.subVectors(frames.p[end], goal).divideScalar(POSITION_SIGMA).toArray(out);
        dofs.forEach((i, k) => (out[3 + k] = values[k] - start[i]));
        if (avoid) limbClearance(frames, room).forEach((d, k) => (out[3 + dofs.length + k] = Math.max(margin - d, 0) / ROOM_SIGMA));
      },
    };
    const values = Float64Array.from(dofs, (i) => Math.max(from[i], TORSO_LOWER[i] + MIN_BEND));
    solveLeastSquares(problem, values, ITERATIONS);
    write(values);
  };
  solveFrom(current, false);
  let reached = approach(figure, current, [...angles]);
  // 收膝已经沿另一条腿让开了小腿。再用原来的髋旋转角绕障，会把膝盖退回起点。
  if (closingHip(figure, current, angles)) return reached;
  if (dofs.every((i) => reached[i] === angles[i]) && Math.min(...nearestClearance(jointFrames(figure, reached))) >= 0) return reached;
  for (let k = 0; k < SLIDES; k++) {
    solveFrom(reached, true);
    const next = approach(figure, reached, [...angles]);
    const moved = dofs.reduce((sum, i) => sum + Math.abs(next[i] - reached[i]), 0);
    reached = next;
    if (moved < STUCK) break;
  }
  return reached;
}

const offset = new Vector3();
const pose = createTorsoPose();
const framesOf = perFigure(createFrames);
/** 关节角度 → 各关节的位姿（下次以同一体型调用前有效） */
export const torsoFrames = (figure: Figure, angles: TorsoAngles, seat: Seat | null = null): TorsoFrames =>
  torsoForwardKinematics(torsoPoseFromAngles(angles, pose), framesOf(figure), seat ?? true);
