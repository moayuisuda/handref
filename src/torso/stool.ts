import { MathUtils, Quaternion, Vector3 } from 'three';
import { skinPoint } from './skinning';
import type { Primitive } from './figures';
import { PELVIS, SIDES, limbName, torsoJoint, type TorsoFrames } from './skeleton';

/**
 * 下半身人台怎么立在地上（y = 0）：最低的一点着地；两条大腿抬平且脚向前伸出时是坐着，身下有一只圆凳托住。
 * 凳高由姿势决定。碰撞面随动作给腿让路，显示时只使用目标坐姿的凳高。
 * 布料碰撞（motion.wgsl）与画面（DressedForm.ts）中的地面、凳子都取自这里。
 */

/** 落座后由凳子承重，微调腿脚不能改变坐高。 */
export interface Seat {
  readonly pelvisY: number;
  readonly stool: number;
  readonly board: boolean;
}

export type Support = boolean | 'board' | Seat;

/** 圆凳：半径、凳面边缘的圆角半径，中心的前后位置（人体空间的 z，骨盆略前：托住臀与大腿根）（米） */
export const STOOL = { radius: 0.1, round: 0.02, z: 0.08 };
/** 侧坐的长方形坐板，圆柱居中托住板底。尺寸单位为米。 */
export const BOARD = { width: 0.6, depth: 0.22, height: 0.036, round: 0.016, z: 0.025 };
export const BOARD_FRONT = BOARD.z + BOARD.depth / 2;

/** 固定的下装圆台（米）。前沿容纳并腿坐的脚尖，后沿容纳鸭子坐外展的双脚。 */
export const FLOOR = { radius: 0.45, height: 0.02, round: 0.006, z: 0.126 };

/** 把站姿移到凳前，双脚对准落座位置，给屈膝和裙摆留一个凳沿圆角的余量。 */
export function standInFront(standing: TorsoFrames, goal: TorsoFrames): number {
  const feet = (pose: TorsoFrames) => SIDES.reduce((sum, side) => sum + pose.p[torsoJoint(limbName('ankle', side))].z, 0) / SIDES.length;
  const forward = feet(goal) - feet(standing) + STOOL.round;
  for (const p of standing.p) p.z += forward;
  standing.stool = goal.stool;
  standing.board = goal.board;
  return forward;
}

/** 凳面的最高高度（米） */
const HIGHEST = 0.52;
/** 身体与凳面之间夹着几层衣服的空隙（米） */
const STOOL_GAP = 0.016;
/** 坐板压住裙后片，留出折回的布层厚度。 */
const BOARD_GAP = 0.008;
/** 两条大腿都从下垂抬到这么高（弧度）时开始要凳子、完全坐下 */
const SEATED_FROM = MathUtils.degToRad(40);
const SEATED_TO = MathUtils.degToRad(70);
/** 沿圆锥台取几个球来求它在凳面上方最低处 */
const CONE_SAMPLES = 12;

/** 把人台放到地上、凳子上：上下移动各关节，并定出凳面的高度 */
export function settle(frames: TorsoFrames, allowStool: Support): TorsoFrames {
  if (typeof allowStool === 'object') {
    const rise = allowStool.pelvisY - frames.p[PELVIS].y;
    for (const p of frames.p) p.y += rise;
    frames.board = allowStool.board;
    frames.stool = allowStool.stool;
    frames.fixedSeat = true;
    return frames;
  }
  const { support } = frames.figure;
  frames.board = allowStool === 'board';
  const seated = allowStool ? seating(frames) : 0;
  const floor = support.reduce((low, point) => Math.min(low, skinPoint(frames, point, center).y), Infinity);
  const above = seated && stoolClearance(frames);
  // 脚跨过凳沿时，凳子上方最低的部位会从脚突然切换到臀部。
  // 只让凳高随净空变化，人体的承重高度始终由地面决定。
  const rise = -floor;
  for (const p of frames.p) p.y += rise;
  // 仅碰撞面逐步接触布料，避免突然从裙子中间穿过。
  frames.stool = Math.max(Math.min(seated * HIGHEST, above + rise), 0);
  return frames;
}

/** 凳子所在范围的实际净空，按当前腿部位置计算，独立于布料碰撞面的移动速度。 */
function stoolClearance(frames: TorsoFrames): number {
  return frames.figure.primitives.reduce((low, part) => Math.min(low, aboveStool(frames, part)), Infinity) - (frames.board ? BOARD_GAP : STOOL_GAP);
}

/** 腿让出位置后整张凳子一次出现。允许 1 毫米误差，避免目标姿势附近的浮点抖动。 */
export function visibleStoolHeight(frames: TorsoFrames, target: number): number {
  if (frames.fixedSeat) return target;
  return target > (frames.board ? BOARD.height : STOOL.round) && stoolClearance(frames) >= target - 0.001 ? target : 0;
}

/** 坐下了几成：两腿都要抬起，且至少一只脚踝越过凳子前沿。深蹲、跪坐时脚仍在臀下，不能升凳。 */
function seating({ p, board }: TorsoFrames): number {
  const raised = SIDES.map((side) => {
    const [hip, knee] = [p[torsoJoint(limbName('hip', side))], p[torsoJoint(limbName('knee', side))]];
    return Math.atan2(knee.z - hip.z, hip.y - knee.y);
  });
  const ankleZ = Math.max(...SIDES.map((side) => p[torsoJoint(limbName('ankle', side))].z));
  const front = board ? BOARD_FRONT : STOOL.z + STOOL.radius;
  return MathUtils.smoothstep(Math.min(...raised), SEATED_FROM, SEATED_TO) * MathUtils.smoothstep(ankleZ, front, front + STOOL.radius);
}

/** 凳面投影外的水平距离。凳高、画面与求解器按同一轮廓判断支撑范围。 */
export function outsideSeat(x: number, z: number, board: boolean): number {
  if (!board) return Math.max(Math.hypot(x, z - STOOL.z) - STOOL.radius, 0);
  return Math.hypot(Math.max(Math.abs(x) - BOARD.width / 2, 0), Math.max(Math.abs(z - BOARD.z) - BOARD.depth / 2, 0));
}

/** 凳面正上方的最低点。这里需要留布料空间，按碰撞体计算。 */
function aboveStool({ figure, q, p, board }: TorsoFrames, { joint, shape }: Primitive): number {
  const place = (at: Vector3) => center.copy(at).sub(figure.rest[joint]).applyQuaternion(q[joint]).add(p[joint]);
  /** 半径 r 的球在圆柱范围内的最低点 */
  const ball = (c: Vector3, r: number) => {
    const outside = outsideSeat(c.x, c.z, board);
    return outside < r ? c.y - Math.sqrt(r * r - outside * outside) : Infinity;
  };
  if (shape.kind === 'cone') {
    let low = Infinity;
    for (let k = 0; k <= CONE_SAMPLES; k++) {
      const t = k / CONE_SAMPLES;
      const r = MathUtils.lerp(shape.r1, shape.r2, t);
      low = Math.min(low, ball(place(along.lerpVectors(shape.a, shape.b, t)), r));
    }
    return low;
  }
  // 椭球：最低点的位置由转动后的竖直方向得到
  const down = along.set(0, -1, 0).applyQuaternion(inverse.copy(q[joint]).invert());
  const depth = down.clone().multiply(shape.r).length();
  const bottom = place(shape.c).add(down.multiply(shape.r).multiply(shape.r).divideScalar(depth).applyQuaternion(q[joint]));
  return outsideSeat(bottom.x, bottom.z, board) === 0 ? bottom.y : Infinity;
}

const center = new Vector3();
const along = new Vector3();
const inverse = new Quaternion();
