import { MathUtils, Vector3 } from 'three';
import { jointDofs, TORSO_DOFS, TORSO_LOWER, TORSO_UPPER, type TorsoAngles } from './joints';
import type { Seat } from './stool';
import type { Figure } from './figures';
import { jointFrames } from './limbRoom';
import { torsoFrames, type Handle } from './reach';
import { CENTRAL_JOINTS, TORSO_CHILD, baseName } from './skeleton';

/** 弧上相邻两点相隔的角度（弧度） */
export const ARC_STEP = MathUtils.degToRad(4);

/** 扭转的圆环的半径（米）：套在躯干、手臂、腿外面，羽绒服的袖子也在环里 */
const TRUNK_RING = 0.25;
const LIMB_RING = { upper: 0.1, lower: 0.14 };
/** 圆环套在骨头的什么位置：从关节往末端的比例。离末端的圆点远一些，不压着那里的圆弧与文字 */
const RING_AT = 0.3;
/** 整圈圆环的点数 */
const RING_POINTS = 72;

/** 跟着一个关节转动的点：offset 是它在那个关节局部坐标中的位置 */
export interface Carried {
  joint: number;
  offset: Vector3;
}

/** 屈膝后，小腿向外摆靠髋内旋。脚踝处同时提供屈膝和侧摆，直接拖点也使用这两个自由度。 */
export function handleAxes(handle: Handle) {
  return baseName(handle.joint) === 'knee' ? handle.dofs.map((i) => TORSO_DOFS[i]) : jointDofs(handle.joint);
}

/**
 * 转自由度 dof 时拖的是哪个点。摆动时是圆点本身；扭转绕骨头自身的轴，圆点几乎不动，
 * 拖的是套在骨头上的圆环上、此刻正对着镜头（eye，人体空间）的那一点
 */
export function draggedPoint(figure: Figure, { joint, end }: Handle, angles: TorsoAngles, dof: number, eye: Vector3, seat: Seat | null = null): Carried {
  if (TORSO_DOFS[dof].joint !== joint || !TORSO_DOFS[dof].twist) return { joint: end, offset: new Vector3() };
  const { p, q } = torsoFrames(figure, angles, seat);
  const facing = eye.clone().sub(p[joint]).applyQuaternion(q[joint].clone().invert()).setY(0);
  const central = (CENTRAL_JOINTS as readonly string[]).includes(baseName(joint));
  return { joint, offset: facing.setLength(central ? TRUNK_RING : LIMB_RING[figure.half]).setY(figure.offsets[TORSO_CHILD[joint]].y * RING_AT) };
}

/** 点绕所在关节自身的轴（Y）转一整圈：圆环，首尾相接 */
export function ringThrough(figure: Figure, { joint, offset }: Carried, angles: TorsoAngles, seat: Seat | null = null): { center: Vector3; line: Vector3[] } {
  const { p, q } = torsoFrames(figure, angles, seat);
  const place = (v: Vector3) => v.applyQuaternion(q[joint]).add(p[joint]);
  return {
    center: place(new Vector3(0, offset.y, 0)),
    line: Array.from({ length: RING_POINTS + 1 }, (_, k) => place(offset.clone().applyAxisAngle(Y, (k / RING_POINTS) * 2 * Math.PI))),
  };
}

const Y = new Vector3(0, 1, 0);

/**
 * 只转一个自由度（下标 dof）时，拖动的点走过的路线：其余角度不变，从活动范围的一端到另一端，各点之间转角相等。
 * 它就是面板上那根滑杆在画面里的样子
 */
export function dofArc(figure: Figure, { joint, offset }: Carried, angles: TorsoAngles, dof: number, seat: Seat | null = null): Vector3[] {
  const count = Math.ceil((TORSO_UPPER[dof] - TORSO_LOWER[dof]) / ARC_STEP) + 1;
  // 踩地会平移整个人台。画角度刻度时固定转轴，避免勾脚时圆弧被压扁、扭腿时圆环偏心。
  const pivot = TORSO_DOFS[dof].joint;
  const height = figure.grounded ? torsoFrames(figure, angles, seat).p[pivot].y : 0;
  const turned = [...angles];
  return Array.from({ length: count }, (_, k) => {
    turned[dof] = MathUtils.lerp(TORSO_LOWER[dof], TORSO_UPPER[dof], k / (count - 1));
    const { p, q } = jointFrames(figure, turned);
    const at = offset.clone().applyQuaternion(q[joint]).add(p[joint]);
    if (figure.grounded) at.y += height - p[pivot].y;
    return at;
  });
}

export interface ScreenPoint {
  x: number;
  y: number;
}

export const apart = (a: ScreenPoint, b: ScreenPoint) => Math.hypot(a.x - b.x, a.y - b.y);

/** 沿线段投影。放大后相邻采样点可能相距几十像素，只比较顶点会点到旁边的弧。 */
function projectShare(a: ScreenPoint, b: ScreenPoint, pointer: ScreenPoint): number {
  const dx = b.x - a.x, dy = b.y - a.y;
  return MathUtils.clamp(((pointer.x - a.x) * dx + (pointer.y - a.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
}

export function distanceTo(line: readonly ScreenPoint[], to: ScreenPoint): number {
  let best = Infinity;
  for (let i = 1; i < line.length; i++) {
    const t = projectShare(line[i - 1], line[i], to);
    best = Math.min(best, apart(pointAlong(line, i - 1 + t), to));
  }
  return best;
}

/** 折线上的位置：第几个点，可以带小数 */
export function pointAlong(line: readonly ScreenPoint[], t: number): ScreenPoint {
  const k = Math.min(Math.floor(t), line.length - 2);
  return { x: MathUtils.lerp(line[k].x, line[k + 1].x, t - k), y: MathUtils.lerp(line[k].y, line[k + 1].y, t - k) };
}

/** 弧侧对着镜头时，来回两半在画面上几乎重叠：两边离指针相差不到这么多（像素）就分不出要走哪边 */
const AMBIGUOUS = 12;

/**
 * 从折线上的 t 出发，沿着它滑到离指针最近的地方，返回新的位置。只一段段往前滑，开始远离指针就停下，不跨到弧的另一头，拖动是连续的；
 * 两边都更近、又分不出走哪边时，走余地大的一边。
 * detour：中途离指针变远不超过这么多（像素）不算回头，越得过弧上的小弯
 */
export function slideAlong(line: readonly ScreenPoint[], t: number, pointer: ScreenPoint, detour: number): number {
  const last = line.length - 1;
  const following = (at: number, way: 1 | -1) => (way > 0 ? Math.floor(at) + 1 : Math.ceil(at) - 1);
  const distance = (at: number) => apart(pointAlong(line, at), pointer);
  /** 从 at 到下一个点之间离指针最近的位置 */
  const nearest = (at: number, way: 1 | -1) => {
    const to = following(at, way);
    const a = pointAlong(line, at), b = pointAlong(line, to);
    return MathUtils.lerp(at, to, projectShare(a, b, pointer));
  };
  const roomy = t < last / 2 ? 1 : -1;
  const slide = (way: 1 | -1) => {
    let best = t;
    for (let at = t; at !== (way > 0 ? last : 0) && distance(at) <= distance(best) + detour; at = following(at, way)) {
      const next = nearest(at, way);
      if (distance(next) < distance(best)) best = next;
    }
    return best;
  };
  const [preferred, other] = [slide(roomy), slide(-roomy as 1 | -1)];
  return preferred !== t && distance(preferred) <= distance(other) + AMBIGUOUS ? preferred : other;
}
