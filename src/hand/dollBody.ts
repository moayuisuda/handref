import { Box3, Vector3 } from 'three';
import { roundCone, smoothIntersect, smoothUnion } from '../math/sdf';
import type { DistanceField } from '../math/surfaceNets';
import { measureGirth, type Girth } from './girth';
import type { HandAsset, RestRig } from './HandAsset';
import { boxAround, mergeParts, palmSkin, restFrame, rigidPart, type Part } from './parts';
import { CHILD, FINGER_CHAINS, LONG_FINGERS, PARENT, WRIST, jointIndex } from './skeleton';

/**
 * BJD 球关节手：每节指骨是独立的刚性零件，关节处嵌一颗球，零件两端做成包住球的凹槽，弯曲时露出关节球。
 * 各零件的长度、粗细都从给定手模（真人网格）量出，骨架沿用给定手模的，姿态数据通用。
 *
 * 零件以距离场建模（圆锥台 + 平滑交并），用 Surface Nets 转成网格：
 *   - 指节、关节球、前臂刚性绑定到各自的骨骼；
 *   - 手掌是一整块，按到各掌骨的距离混合蒙皮权重，握拳时随无名指、小指掌骨略微收拢。
 */
export function buildDollAsset(asset: HandAsset): HandAsset {
  const { rig } = asset;
  const measured = measureGirth(asset);
  const cmc = jointIndex(FINGER_CHAINS.thumb[0]);
  /** 手指零件粗细：真人手模的手指含软组织，人偶收细显得修长；拇指掌骨处还含大鱼际肌，再按比例收细 */
  const girth = (j: number): Girth => {
    const scale = FINGER_SLIM * (j === cmc ? THUMB_BASE_GIRTH : 1);
    return { ...measured[j], start: scale * measured[j].start, end: scale * measured[j].end };
  };
  /** 关节 j 处的关节球半径：取两侧零件中较细的一侧 */
  const ball = (j: number) => BALL * Math.min(girth(j).start, girth(PARENT[j]).end);

  const parts: Part[] = [];
  for (const finger of ['thumb', ...LONG_FINGERS] as const) {
    const chain = FINGER_CHAINS[finger].map(jointIndex);
    // 拇指从腕掌关节（掌骨）开始活动；四指从掌指关节（近节指骨）开始，掌骨属于手掌。指尖关节不是零件
    const segments = finger === 'thumb' ? chain.slice(0, -1) : chain.slice(1, -1);
    segments.forEach((j, k) => {
      const next = segments[k + 1];
      const { start, end, reach } = girth(j);
      parts.push(
        rigidPart(rig, j, ballField(ball(j)), boxAround(new Vector3(), ball(j)), CELL),
        phalanxPart(rig, j, {
          start,
          end,
          startBall: ball(j),
          endBall: next === undefined ? null : ball(next),
          reach: next === undefined ? reach : null,
        }),
      );
    });
  }
  parts.push(palmPart(rig, measured, ball), ...forearmParts(rig, measured));

  return { rig, geometry: mergeParts(parts) };
}

// ───────────────────────────── 比例常数 ─────────────────────────────

/** 手指零件半宽 / 真人手模的半宽 */
const FINGER_SLIM = 0.88;
/** 关节球半径 / 相邻零件半径 */
const BALL = 0.72;
/** 端面中线到关节中心的距离 / 关节球半径 */
const GAP = 0.42;
/**
 * 端面倾斜：每离中线 1 米（向手背），端面向关节靠近 BEVEL 米。手背一侧只留一道细缝，
 * 掌侧张开成 V 形缺口露出关节球，手指向掌心弯曲时有空间（BJD 关节手的常见做法）。
 * 与 BALL、GAP 一起保证手背处凹槽外仍留约 0.2 倍球半径的壁，过薄会在网格化时捏出非流形边
 */
const BEVEL = 0.22;
/** 凹槽比关节球大出的比例，形成一圈细缝 */
const CLEARANCE = 0.07;
/** 端面边缘圆角 / 关节球半径 */
const EDGE = 0.3;
/** 凹槽边缘圆角（米）：须明显大于网格采样间距，过尖的棱在 Surface Nets 中会捏出非流形边 */
const RIM = 0.0016;
/** 指节横截面高 / 宽（手指略扁） */
const FLAT = 0.9;
/** 拇指掌骨零件半径 / 真人手模（含大鱼际肌）的半宽 */
const THUMB_BASE_GIRTH = 0.68;
/** 手掌：掌骨头处半径 / 真人手模掌骨远端半宽；掌根处再放大 HEEL_SWELL；厚 / 宽；各掌骨之间平滑融合的尺度（米） */
const KNUCKLE = 0.85;
const HEEL_SWELL = 1.08;
const PALM_FLAT = 1;
const PALM_BLEND = 0.014;
/** 掌根位置：掌骨基底向手腕方向延伸的比例 */
const HEEL = 0.6;
/** 手掌蒙皮权重随到掌骨距离衰减的尺度（米） */
const PALM_SKIN_FALLOFF = 0.008;
/** 露出的一截前臂长度（米），在 2 倍此长度处的粗细 / 手腕粗细，末端圆角 / 半厚 */
const FOREARM_LENGTH = 0.032;
const FOREARM_FLARE = 1.1;
const FOREARM_END_ROUND = 0.6;
/** 网格化的采样间距（米） */
const CELL = 0.0009;
const PALM_CELL = 0.0011;

// ───────────────────────────── 零件 ─────────────────────────────

const ballField = (r: number): DistanceField => (x, y, z) => Math.hypot(x, y, z) - r;

interface PhalanxSpec {
  /** 近端、远端半宽 */
  start: number;
  end: number;
  /** 两端关节球半径；远端为 null 表示末节（指尖为圆头，不切端面） */
  startBall: number;
  endBall: number | null;
  /** 末节：指尖离关节的距离 */
  reach: number | null;
}

/**
 * 指节：沿骨骼的扁圆锥台，两端在离关节 GAP × 球半径处斜切（掌侧缺口大、手背细缝）并倒圆角，端面再挖出包住关节球的凹槽。
 * 骨骼坐标系中骨骼沿 -Z，终点即子关节的静止偏移。
 */
function phalanxPart(rig: RestRig, joint: number, spec: PhalanxSpec): Part {
  const end = rig.localOffsets[CHILD[joint]].clone();
  const length = end.length();
  const dir = end.clone().divideScalar(length);
  const tip = dir.clone().multiplyScalar(spec.reach === null ? length : spec.reach - spec.end);
  // 横截面压扁：在 Y 方向拉伸后的空间里求圆锥台距离
  const tipFlat = new Vector3(tip.x, tip.y / FLAT, tip.z);
  const origin = new Vector3();
  const startCut = GAP * spec.startBall;
  const startCup = spec.startBall * (1 + CLEARANCE);
  const endCut = spec.endBall === null ? Infinity : length - GAP * spec.endBall;
  const endCup = spec.endBall === null ? 0 : spec.endBall * (1 + CLEARANCE);
  const edge = EDGE * spec.startBall;

  const field: DistanceField = (x, y, z) => {
    const along = x * dir.x + y * dir.y + z * dir.z;
    let d = roundCone(x, y / FLAT, z, origin, tipFlat, spec.start, spec.end) * FLAT;
    d = smoothIntersect(d, startCut - BEVEL * y - along, edge);
    d = smoothIntersect(d, startCup - Math.hypot(x, y, z), RIM);
    if (spec.endBall !== null) {
      d = smoothIntersect(d, along - endCut - BEVEL * y, edge);
      d = smoothIntersect(d, endCup - Math.hypot(x - end.x, y - end.y, z - end.z), RIM);
    }
    return d;
  };
  const r = Math.max(spec.start, spec.end);
  const bounds = boxAround(origin, r).union(boxAround(tip, r));
  return rigidPart(rig, joint, field, bounds, CELL);
}

/**
 * 手掌（在手腕骨骼坐标系中建模）：每根掌骨一段从掌根到掌骨头的圆锥台，再加一段通往拇指腕掌关节的虎口，
 * 平滑融合成一整块；掌骨头与拇指根挖出关节球凹槽，掌根挖出手腕球的凹槽。
 */
function palmPart(rig: RestRig, girth: Girth[], ball: (joint: number) => number): Part {
  const toWrist = rig.boneInverses[WRIST];
  const local = (joint: number) => rig.positions[joint].clone().applyMatrix4(toWrist);
  const flat = (v: Vector3) => new Vector3(v.x, v.y / PALM_FLAT, v.z);

  const bones = LONG_FINGERS.map((f) => {
    const [meta, prox] = FINGER_CHAINS[f].map(jointIndex);
    const base = local(meta);
    const head = local(prox);
    const dir = head.clone().sub(base).normalize();
    const radius = KNUCKLE * girth[meta].end;
    return {
      meta,
      head,
      heel: base.clone().lerp(new Vector3(), HEEL),
      // 掌骨头端面退到关节球之后
      knuckle: head.clone().addScaledVector(dir, -GAP * ball(prox)),
      radius,
      cup: ball(prox) * (1 + CLEARANCE),
    };
  });
  const thumbBase = jointIndex(FINGER_CHAINS.thumb[0]);
  const cmc = local(thumbBase);
  const web = { from: bones[0].heel, to: cmc, radius: bones[0].radius * HEEL_SWELL, cup: ball(thumbBase) * (1 + CLEARANCE) };
  const wristCup = wristBallRadius(girth) * (1 + CLEARANCE);
  const flatBones = bones.map((b) => ({ ...b, heel: flat(b.heel), knuckle: flat(b.knuckle) }));
  const flatWeb = { from: flat(web.from), to: flat(web.to) };

  const field: DistanceField = (x, y, z) => {
    const fy = y / PALM_FLAT;
    let d = Infinity;
    for (const b of flatBones) d = smoothUnion(d, roundCone(x, fy, z, b.heel, b.knuckle, b.radius * HEEL_SWELL, b.radius), PALM_BLEND);
    d = smoothUnion(d, roundCone(x, fy, z, flatWeb.from, flatWeb.to, web.radius, web.radius * 0.8), PALM_BLEND);
    d *= PALM_FLAT;
    for (const b of bones) d = smoothIntersect(d, b.cup - Math.hypot(x - b.head.x, y - b.head.y, z - b.head.z), RIM);
    d = smoothIntersect(d, web.cup - Math.hypot(x - cmc.x, y - cmc.y, z - cmc.z), RIM);
    d = smoothIntersect(d, wristCup - Math.hypot(x, y, z), RIM);
    return d;
  };

  const bounds = new Box3();
  for (const b of bones) bounds.union(boxAround(b.head, b.radius * 2)).union(boxAround(b.heel, b.radius * 2.2));
  bounds.union(boxAround(cmc, web.radius * 2));

  return { field, bounds, cell: PALM_CELL, frame: restFrame(rig, WRIST), skin: palmSkin(bones, PALM_SKIN_FALLOFF) };
}

/** 手腕球与一小截前臂（手腕坐标系中前臂沿 +Z；截面宽大于厚） */
function forearmParts(rig: RestRig, girth: Girth[]): Part[] {
  const ball = wristBallRadius(girth);
  const { x: halfWidth, y: halfThickness } = forearmSection(girth);
  const start = GAP * ball;
  const cup = ball * (1 + CLEARANCE);
  const edge = EDGE * ball;
  const a = new Vector3(0, 0, 0);
  const b = new Vector3(0, 0, FOREARM_LENGTH * 2);
  const aspect = halfWidth / halfThickness;
  const field: DistanceField = (x, y, z) => {
    // 从纤细的手腕向前臂渐粗
    let d = roundCone(x / aspect, y, z, a, b, halfThickness, halfThickness * FOREARM_FLARE);
    d = smoothIntersect(d, start - z, edge);
    d = smoothIntersect(d, z - FOREARM_LENGTH, FOREARM_END_ROUND * halfThickness);
    return smoothIntersect(d, cup - Math.hypot(x, y, z), RIM);
  };
  const bounds = new Box3(new Vector3(-halfWidth, -halfThickness, 0).multiplyScalar(1.2), new Vector3(halfWidth * 1.2, halfThickness * 1.2, FOREARM_LENGTH * 1.1));
  return [rigidPart(rig, WRIST, ballField(ball), boxAround(new Vector3(), ball), CELL), rigidPart(rig, WRIST, field, bounds, PALM_CELL)];
}

/** 手腕截面半宽、半厚：按掌骨头处的掌宽推算（腕部宽约为掌宽的 0.55，扁平，厚约为宽的 0.6） */
function forearmSection(girth: Girth[]): Vector3 {
  const palmHalfWidth = LONG_FINGERS.reduce((s, f) => s + KNUCKLE * girth[jointIndex(FINGER_CHAINS[f][0])].end, 0);
  return new Vector3(palmHalfWidth * 0.55, palmHalfWidth * 0.33, 0);
}

const wristBallRadius = (girth: Girth[]) => BALL * forearmSection(girth).y;
