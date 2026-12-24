import { Box3, Color, Vector2, Vector3 } from 'three';
import { roundBox, smoothIntersect, triangle2D } from '../math/sdf';
import type { DistanceField } from '../math/surfaceNets';
import { measureGirth, type Girth } from './girth';
import type { HandAsset, RestRig } from './HandAsset';
import { blendSkin, boxAround, mergeParts, palmSkin, restFrame, rigidPart, type Metacarpal, type Part } from './parts';
import { CHILD, FINGER_CHAINS, LONG_FINGERS, WRIST, jointIndex } from './skeleton';

/**
 * 块面手：绘画教学里把手概括成几块体积的画法。每节指骨、手掌、大鱼际（拇指掌骨连同其下的肌肉）、前臂各是一块圆角方块，
 * 按体块着不同的颜色（顶点色），便于看清每块的朝向与透视。
 * 尺寸都从给定手模（真人网格）量出；骨架沿用给定手模的，姿态数据通用。
 *   - 指节、前臂刚性绑定到各自的骨骼，关节处留一道缝；
 *   - 手掌是一整块弹性板，按到各掌骨的距离混合蒙皮权重，握拳时随无名指、小指掌骨弯曲收拢；
 *   - 大鱼际是一块柔性的三角形，从手掌过渡到拇指掌骨，拇指活动时跟着拉伸。
 */
export function buildPlanarAsset(asset: HandAsset): HandAsset {
  const { rig } = asset;
  const girth = measureGirth(asset);
  const palm = palmLayout(rig, girth);
  const thumbBase = jointIndex(FINGER_CHAINS.thumb[0]);
  const parts: Part[] = [];
  for (const finger of ['thumb', ...LONG_FINGERS] as const) {
    const chain = FINGER_CHAINS[finger].map(jointIndex);
    // 拇指从腕掌关节（掌骨）开始活动；四指从掌指关节（近节指骨）开始，掌骨属于手掌。指尖关节不是零件
    const segments = finger === 'thumb' ? chain.slice(0, -1) : chain.slice(1, -1);
    segments.forEach((j) => parts.push(j === thumbBase ? thenarPart(rig, girth, palm, j) : phalanxPart(rig, girth, j)));
  }
  parts.push(palmPart(rig, palm), forearmPart(rig, palm));
  return { rig, geometry: mergeParts(parts) };
}

// ───────────────────────────── 比例与颜色 ─────────────────────────────

/** 各体块的颜色：手指米白、手掌浅蓝、大鱼际粉、前臂浅黄绿 */
export const COLORS = {
  finger: new Color('#f3ead3'),
  palm: new Color('#c9dfee'),
  thenar: new Color('#efc6d6'),
  forearm: new Color('#e3ecbd'),
};
/** 指节半宽、半厚 / 真人手模的（真人手指含软组织，方块收细一点显得利落） */
const FINGER_SLIM = 0.9;
/** 关节处每侧留出的缝 / 该侧方块的半厚 */
const GAP = 0.16;
/** 棱边圆角半径 / 方块近端的半宽、半厚中较小者 */
const ROUND = 0.4;
/** 大鱼际：贴手掌那条棱处的半厚 / 手掌半厚（向拇指渐增到拇指的半厚）；嵌进手掌的深度 / 手掌半厚：只为两者之间不露缝 */
const THENAR_EDGE = 0.15;
const THENAR_EMBED = 0.05;
/** 手掌：半厚 / 真人手模掌骨处的半厚；掌根离手腕关节的距离（米）；掌根半宽 / 掌骨头处半宽 */
const PALM_THICK = 0.8;
const HEEL_DISTANCE = 0.006;
const HEEL_NARROW = 0.88;
/** 手掌蒙皮权重随到掌骨距离衰减的尺度（米）：较大，相邻掌骨间过渡平缓，手掌像橡皮一样整体弯曲 */
const PALM_SKIN_FALLOFF = 0.014;
/** 前臂：起点离手腕关节的距离、长度（米），截面半宽、半厚 / 掌骨头处的半掌宽，末端的放大比例 */
const FOREARM_START = 0.003;
const FOREARM_LENGTH = 0.04;
const FOREARM_WIDTH = 0.55;
const FOREARM_THICK = 0.36;
const FOREARM_FLARE = 1.12;
/** 网格化的采样间距（米） */
const CELL = 0.0009;
const PALM_CELL = 0.0011;

// ───────────────────────────── 方块 ─────────────────────────────

/** 沿轴线 from → to 的圆角方块，半宽、半厚从 from 端线性过渡到 to 端；up 为厚度方向（与轴线正交化后使用） */
interface Block {
  from: Vector3;
  to: Vector3;
  up: Vector3;
  width: [number, number];
  thickness: [number, number];
}

function blockField({ from, to, up, width, thickness }: Block): DistanceField {
  const length = from.distanceTo(to);
  const axis = to.clone().sub(from).divideScalar(length);
  const v = up.clone().addScaledVector(axis, -up.dot(axis)).normalize();
  const u = new Vector3().crossVectors(axis, v);
  const round = ROUND * Math.min(width[0], thickness[0]);
  return (x, y, z) => {
    const px = x - from.x, py = y - from.y, pz = z - from.z;
    const along = px * axis.x + py * axis.y + pz * axis.z;
    const t = Math.min(Math.max(along / length, 0), 1);
    const hw = width[0] + (width[1] - width[0]) * t;
    const ht = thickness[0] + (thickness[1] - thickness[0]) * t;
    const pu = px * u.x + py * u.y + pz * u.z;
    const pv = px * v.x + py * v.y + pz * v.z;
    return roundBox(pu, pv, along - length / 2, hw, ht, length / 2, round);
  };
}

function blockBounds({ from, to, width, thickness }: Block): Box3 {
  const r = Math.max(...width, ...thickness) * 1.5;
  return boxAround(from, r).union(boxAround(to, r));
}

/** 骨骼坐标系中：骨骼沿子关节的静止偏移方向，X 为屈伸轴（横向），Y 指向手背 */
const DORSAL = new Vector3(0, 1, 0);

/** 一节指骨的方块（骨骼坐标系）：两端各在关节处留缝，末节伸到指尖；厚度随宽度一起从近端到远端收细 */
function phalanxPart(rig: RestRig, girth: Girth[], joint: number): Part {
  const { start, end, thickness, reach } = girth[joint];
  const child = CHILD[joint];
  const offset = rig.localOffsets[child];
  const dir = offset.clone().normalize();
  // 末节（子关节是指尖）伸到网格最远处；其余在下一节的近端前留缝
  const tip = CHILD[child] < 0;
  const endAt = tip ? reach : offset.length() - GAP * FINGER_SLIM * girth[child].thickness;
  const block: Block = {
    from: dir.clone().multiplyScalar(GAP * FINGER_SLIM * thickness),
    to: dir.clone().multiplyScalar(endAt),
    up: DORSAL,
    width: [FINGER_SLIM * start, FINGER_SLIM * end],
    thickness: [FINGER_SLIM * thickness, FINGER_SLIM * thickness * (end / start)],
  };
  return rigidPart(rig, joint, blockField(block), blockBounds(block), CELL, COLORS.finger);
}

/**
 * 大鱼际（手腕骨骼坐标系）：拇指掌骨连同其下的肌肉，概括成手掌与拇指之间的一块三角形板，始终整个在手掌外面。
 * 一条边贴着手掌掌心面与拇指侧面相交的棱（从掌根到斜切的指根一端，避开圆角），对角连到拇指掌指关节。
 * 从这条棱出发、指向拇指的平面，只要拇指不在手掌里就不会穿过手掌——拇指外展、伸直、横到掌心前（对掌）都一样；
 * 板的厚度从这条棱处的薄边向拇指角渐增到拇指的粗细，绕棱的张角小，跟着拇指转动时也不会转进手掌。
 * 再去掉与手掌重叠的部分（只留 embed 的交叠，不露缝）。
 * 它是柔性的：贴手掌的一边与手掌用同样的蒙皮，跟着手掌走；越靠近拇指角（重心坐标）越多地跟拇指掌骨走。
 */
function thenarPart(rig: RestRig, girth: Girth[], palm: PalmLayout, joint: number): Part {
  const child = CHILD[joint];
  const toWrist = rig.boneInverses[WRIST];
  const cmc = rig.positions[joint].clone().applyMatrix4(toWrist);
  const mcp = rig.positions[child].clone().applyMatrix4(toWrist);
  const thumb = mcp.clone().addScaledVector(mcp.clone().sub(cmc).normalize(), -GAP * FINGER_SLIM * girth[child].thickness);

  // 掌心面与拇指侧面相交的棱：沿纵轴走 d 处的点。棱是圆角，取圆角面上的点（沿对角线往里收），再往手掌里收 embed
  const { block, radial, up, cut } = palm;
  const length = block.from.distanceTo(block.to);
  const embed = THENAR_EMBED * palm.thickness;
  const inset = palm.round * (1 - Math.SQRT1_2) + embed;
  const start = block.from
    .clone()
    .addScaledVector(radial, block.width[0] - inset)
    .addScaledVector(up, -(palm.thickness - inset));
  const direction = block.to.clone().sub(block.from).divideScalar(length).addScaledVector(radial, (block.width[1] - block.width[0]) / length);
  const edge = (d: number) => start.clone().addScaledVector(direction, d);
  // 棱与指根斜切面的交点；两端各让出手掌的圆角
  const end = -start.clone().sub(palm.knuckles[0]).dot(cut) / direction.dot(cut);
  const heelCorner = edge(palm.round);
  const knuckleCorner = edge(end - palm.round);

  // 三角形所在平面：以掌根角为原点的二维坐标
  const e1 = knuckleCorner.clone().sub(heelCorner).normalize();
  const normal = new Vector3().crossVectors(e1, thumb.clone().sub(heelCorner)).normalize();
  const e2 = new Vector3().crossVectors(normal, e1);
  const flat = (p: Vector3) => {
    const d = p.clone().sub(heelCorner);
    return new Vector2(d.dot(e1), d.dot(e2));
  };
  const [a, b, c] = [heelCorner, knuckleCorner, thumb].map(flat);

  // 拇指角的重心坐标：点到对边（贴手掌的棱）的距离 / 拇指角到对边的距离
  const base = b.clone().sub(a);
  const side = (q: Vector2) => (q.x - a.x) * base.y - (q.y - a.y) * base.x;
  const apex = side(c);
  const towardThumb = (q: Vector2) => Math.min(Math.max(side(q) / apex, 0), 1);

  const edgeHalf = THENAR_EDGE * palm.thickness;
  const thumbHalf = FINGER_SLIM * girth[child].thickness;
  const field: DistanceField = (x, y, z) => {
    const dx = x - heelCorner.x, dy = y - heelCorner.y, dz = z - heelCorner.z;
    const q = new Vector2(dx * e1.x + dy * e1.y + dz * e1.z, dx * e2.x + dy * e2.y + dz * e2.z);
    const half = edgeHalf + (thumbHalf - edgeHalf) * towardThumb(q);
    const round = ROUND * half;
    // 三角形内缩 round、厚度减 round 后拉伸成板，再外扩 round：棱边与角都是圆的
    const inPlane = triangle2D(q.x, q.y, a, b, c) + round;
    const across = Math.abs(dx * normal.x + dy * normal.y + dz * normal.z) - half + round;
    const slab = Math.min(Math.max(inPlane, across), 0) + Math.hypot(Math.max(inPlane, 0), Math.max(across, 0)) - round;
    return Math.max(slab, -(palm.field(x, y, z) + embed));
  };

  const skin = (p: Vector3): [number, number][] => {
    const w = towardThumb(flat(p));
    return blendSkin(palm.skin(p), [[joint, 1]], w * w * (3 - 2 * w));
  };

  const bounds = new Box3().setFromPoints([heelCorner, knuckleCorner, thumb]).expandByScalar(thumbHalf * 1.5);
  return { field, bounds, cell: CELL, frame: restFrame(rig, WRIST), skin, color: COLORS.thenar };
}

/** 手掌的形状（手腕骨骼坐标系），手掌与大鱼际共用 */
interface PalmLayout {
  /** 纵轴（手腕 → 中指掌指关节）、手背方向、指向拇指一侧的横向 */
  axis: Vector3;
  up: Vector3;
  radial: Vector3;
  metacarpals: Metacarpal[];
  /** 各掌骨头处为近节指骨留缝后的端点（食指 → 小指） */
  knuckles: Vector3[];
  /** 掌根中点、掌骨头处的半宽、半厚 */
  heel: Vector3;
  width: number;
  thickness: number;
  /** 手掌的方块：掌根到最远的掌骨头，向掌根略收窄 */
  block: Block;
  /** 指根的斜切面（过食指掌骨头）的法线：在手掌平面内、指向指尖 */
  cut: Vector3;
  /** 手掌棱边的圆角半径 */
  round: number;
  /** 手掌的形状与蒙皮：大鱼际据此贴着手掌、不进入手掌，贴手掌的一边也用同样的蒙皮 */
  field: DistanceField;
  skin: (p: Vector3) => [number, number][];
}

function palmLayout(rig: RestRig, girth: Girth[]): PalmLayout {
  const toWrist = rig.boneInverses[WRIST];
  const local = (joint: number) => rig.positions[joint].clone().applyMatrix4(toWrist);
  const axis = local(jointIndex(FINGER_CHAINS.middle[1])).normalize();
  const up = DORSAL.clone().addScaledVector(axis, -DORSAL.dot(axis)).normalize();
  const atHeel = (p: Vector3) => p.clone().addScaledVector(axis, HEEL_DISTANCE - p.dot(axis));
  const metacarpals: Metacarpal[] = [];
  const knuckles = LONG_FINGERS.map((f) => {
    const [meta, prox] = FINGER_CHAINS[f].map(jointIndex);
    const head = local(prox);
    const knuckle = head.clone().addScaledVector(head.clone().sub(local(meta)).normalize(), -GAP * FINGER_SLIM * girth[prox].thickness);
    metacarpals.push({ meta, head, heel: atHeel(knuckle) });
    return knuckle;
  });
  const first = knuckles[0];
  const last = knuckles[knuckles.length - 1];
  const radial = first.clone().sub(last);
  radial.addScaledVector(axis, -radial.dot(axis)).addScaledVector(up, -radial.dot(up)).normalize();
  // 掌骨头处的半掌宽：食指到小指掌指关节距离的一半，再加上边上掌骨的半宽
  const width = first.distanceTo(last) / 2 + girth[jointIndex(FINGER_CHAINS.index[0])].end;
  const heel = atHeel(first.clone().add(last).multiplyScalar(0.5));
  const thickness = PALM_THICK * Math.max(...metacarpals.map((m) => girth[m.meta].thickness));
  const reach = Math.max(...knuckles.map((k) => k.dot(axis)));
  const block: Block = {
    from: heel,
    to: heel.clone().addScaledVector(axis, reach - heel.dot(axis)),
    up,
    width: [HEEL_NARROW * width, width],
    thickness: [thickness, thickness],
  };
  // 斜切面：过食指、小指掌骨头的连线
  const cut = new Vector3().crossVectors(up, last.clone().sub(first)).normalize();
  if (cut.dot(axis) < 0) cut.negate();
  // 方块与斜切面圆滑相交
  const round = ROUND * Math.min(width, thickness);
  const box = blockField(block);
  const field: DistanceField = (x, y, z) =>
    smoothIntersect(box(x, y, z), (x - first.x) * cut.x + (y - first.y) * cut.y + (z - first.z) * cut.z, round);
  return {
    axis,
    up,
    radial,
    metacarpals,
    knuckles,
    heel,
    width,
    thickness,
    block,
    cut,
    round,
    field,
    skin: palmSkin(metacarpals, PALM_SKIN_FALLOFF),
  };
}

/**
 * 手掌：一整块厚度均匀的弹性板，沿纵轴从掌根伸到掌骨头，指根一端沿食指—小指掌骨头的连线斜切（小指一侧低），掌根略窄。
 * 蒙皮权重在各掌骨间平滑混合，握拳时整块随无名指、小指掌骨弯曲收拢，像一块橡皮。
 */
function palmPart(rig: RestRig, palm: PalmLayout): Part {
  const { block, field, skin } = palm;
  return { field, bounds: blockBounds(block), cell: PALM_CELL, frame: restFrame(rig, WRIST), skin, color: COLORS.palm };
}

/** 一小截前臂（手腕坐标系中前臂沿 +Z），截面宽大于厚，从手腕向前臂渐粗 */
function forearmPart(rig: RestRig, palm: PalmLayout): Part {
  const width = FOREARM_WIDTH * palm.width;
  const thickness = FOREARM_THICK * palm.width;
  const block: Block = {
    from: new Vector3(0, 0, FOREARM_START),
    to: new Vector3(0, 0, FOREARM_START + FOREARM_LENGTH),
    up: DORSAL,
    width: [width, FOREARM_FLARE * width],
    thickness: [thickness, FOREARM_FLARE * thickness],
  };
  return rigidPart(rig, WRIST, blockField(block), blockBounds(block), PALM_CELL, COLORS.forearm);
}
