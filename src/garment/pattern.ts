import { Vector3 } from 'three';
import { BodyShape } from '../torso/bodyShape';
import { createTorsoPose, torsoPoseFromAngles, type TorsoAngles } from '../torso/joints';
import { torsoAnglesFromSpec } from '../torso/presets';
import { FIGURES, perFigure, type Figure } from '../torso/figures';
import { PELVIS, createFrames, torsoForwardKinematics, type TorsoFrames } from '../torso/skeleton';
import { INFLUENCES, type SkinWeights } from '../torso/skinning';
import { beltSeat, buildBelt, seatGirth, type BeltMesh } from './belt';
import type { ClothPattern } from './clothTopology';
import { SleeveChart, TorsoChart } from './charts';
import { assemblePlacket } from './placket';
import { layOut, type CutSheet } from './cut';
import { draftGarment } from './draft';
import { cutFacings } from './lining';
import { draftTrousers } from './draftTrousers';
import type { Lap } from './FrontLap';
import { SLEEVE_LENGTH, type GarmentSpec, type OpenRobeSpec, type RobeSpec, type TopSpec } from './garments';
import { sew, type ClothPanel, type Sewn } from './panelMesh';
import { NECK_SLIP, draftOpenRobe } from './openRobe';
import { dressingPath, standingAngles } from './poses';
import { draftRobe } from './robe';
import type { SkirtDrape } from './skirtDrape';
import { OPENING, buildSkirt } from './skirts';
import { buildCollar, buttonHeights, nearestVertex, placeButtons, type SkinnedTrim } from './trims';
import { waistChart } from './waist';

/**
 * 版型姿态：双臂侧抬 40°，两腿各向外分开 9°（A 字形）。衣服在这个姿态下打版、缝合：袖子与衣身、两条裤腿都分开，腋下、裆下留出空间。
 * 人台网格也在这个姿态下绑定（蒙皮的绑定姿态），手臂垂下时腋下的余量自然堆出褶子
 */
export const PATTERN_ANGLES = torsoAnglesFromSpec({ both: { shoulder: { sideways: 40 }, hip: { sideways: 9 } } });
const posed = (figure: Figure, angles: TorsoAngles) => torsoForwardKinematics(torsoPoseFromAngles(angles, createTorsoPose()), createFrames(figure));
export const patternFrames = perFigure((figure) => posed(figure, PATTERN_ANGLES));

/** 这件衣服穿在哪个人台上 */
const wearer = (spec: GarmentSpec): Figure => (spec.category === 'upper' ? FIGURES.upper[spec.figure] : FIGURES[spec.category]);

/** 这件衣服在什么姿态下打版：和服的袖子是平的口袋，双臂抬平才挂得上；裹裙把两条腿裹在一起，先并拢 */
export function bindFrames(spec: GarmentSpec, figure = wearer(spec)): TorsoFrames {
  if (spec.style === 'robe' || spec.style === 'openRobe') return posed(figure, torsoAnglesFromSpec({ both: { shoulder: { sideways: spec.arms } } }));
  if (spec.style === 'wrap') return posed(figure, standingAngles(spec.kind));
  return patternFrames(figure);
}

/** 缝好的衣服（版型姿态下）与模拟所需的附加数据 */
export interface GarmentMesh extends ClothPattern {
  /** 穿上时的站姿（poses.ts） */
  stand: TorsoAngles;
  /** 从裁片的绑定姿势依次走过这些姿势穿好，最后一个是站姿 */
  dressing: readonly TorsoAngles[];
  /** 裁片对应的人台 */
  figure: Figure;
  /** 打版时人台的姿态：顶点位置、锚点、蒙皮都绑定在这里 */
  bind: TorsoFrames;
  /** 线稿画出裁片之间的缝线：平裁衣服的领襟、接袖、衽、背缝都是画里要有的线 */
  seamLines?: boolean;
  /** 细分时保持裁片和布面重合的对位点。只约束插值，不固定模拟顶点。 */
  registration?: readonly number[];
  /** 从第几片版片起是另一块颜色的布腰带；没有时不设 */
  sash?: number;
  /** 穿上、换姿势时人台表面最快多快（米/秒）：大袖、窄裙要给布留出滑开的时间。不设时用 ClothSimulation 的上限 */
  moveSpeed?: number;
  /** 身前叠着几层布，不设时为一层：跪下时它们对折后一起压在小腿下面 */
  layers?: number;
  /** 裙身按腰头展开的坐标，仅裙装有。 */
  skirt?: SkirtDrape;
  /** 顶点位置（人体空间，版型姿态）：各片版片缝在一起，缝线上的点两片共用 */
  positions: Float32Array;
  /** 网格的边长（米） */
  cell: number;
  /** 停稳后要不要加密，动作中每子步改进几次（CommonSpec） */
  refined: boolean;
  iterations?: number;
  /** 裁片图的大小与各片的轮廓、明线、绗线（画缝线用，SeamTexture） */
  sheet: CutSheet;
  /** 每个三角形所属的版片 */
  panel: Uint8Array;
  /** 每个顶点 4 个蒙皮关节与权重（版型姿态绑定）：固定点的位置、各点允许偏离的锚点由它得到 */
  joints: Uint16Array;
  weights: Float32Array;
  /** 版型姿态下的锚点，按蒙皮跟随人台 */
  anchors: Float32Array;
  /** 到锚点的最大距离（米），负值表示不限位 */
  leash: Float32Array;
  /** 各顶点离人台的距离（版型姿态，米）：布料向内最多能移动多远（见 ClothSolver 的后挡）；裙子不跟着腿，没有后挡，为无穷大 */
  clearance: Float32Array;
  /** 缝上里片后的求解网格。外层单独细分和受风。 */
  lined?: ReturnType<typeof join> & Hang & Pick<ClothPattern, 'overlap' | 'liningStart'>;
  /** 翻领（trims.ts）；没有翻领为 null */
  collar: SkinnedTrim | null;
  standTop: readonly number[];
  /** 钉纽扣的裁片顶点 */
  buttons: Uint32Array;
  /** 皮带；不系为 null */
  belt: BeltMesh | null;
  /** 左右前片的交叠；缝门襟的为 null */
  lap: Lap | null;
}

/** 网格的编号，存档凭它认出是不是同一张网格。比较坐标和连接关系：仅顶点数相等，仍可能是编号不同的两张网格 */
export function patternId({ index, positions }: Pick<GarmentMesh, 'index' | 'positions'>): number {
  let hash = 2166136261;
  for (const values of [index, new Uint32Array(positions.buffer, positions.byteOffset, positions.length)]) {
    for (const word of values) hash = Math.imul(hash ^ word, 16777619);
  }
  return hash;
}

/** 贴身的衣服各点离锚点（蒙皮跟随人台的位置）的最大距离（米） */
export const TETHER = 0.12;

/**
 * 由规格做出一件缝好的衣服：
 *   1. 打版：上衣和西裤在人台上确定缝线，平裁的另画纸样（shirtPattern、trouserPattern）；裙子直接平裁（skirts.ts）；
 *   2. 缝合（panelMesh.ts）：每条线按网格边长等距取点，相邻两片共用；平裁直接在纸样上剖分，立裁先展平，得到布料的静止形状（ClothSolver）；
 *   3. 蒙皮权重、锚点、离人台的距离，与翻领、纽扣、皮带。
 */
export function buildGarment(spec: GarmentSpec, figure = wearer(spec)): GarmentMesh {
  const { refined, iterations } = spec;
  return { ...construct(spec, figure), refined, iterations, stand: standingAngles(spec.kind), dressing: dressingPath(spec.kind) };
}

type Constructed = Omit<GarmentMesh, 'refined' | 'iterations' | 'stand' | 'dressing'>;

function construct(spec: GarmentSpec, figure: Figure): Constructed {
  const bind = bindFrames(spec, figure);
  const body = new BodyShape(figure).setPose(bind);
  if (spec.style === 'robe') return buildRobe(spec, figure, body, bind);
  if (spec.style === 'openRobe') return buildOpenRobe(spec, figure, body, bind);
  if (spec.style === 'tailored') return buildTop(spec, figure, body, bind);
  const { cell, quilting } = spec;
  if (spec.style === 'trousers') {
    const draft = draftTrousers(spec, body, bind);
    const sewn = sew(draft, cell);
    const band = { height: spec.waist.top - spec.waist.width / 2, ...spec.belt };
    const seat = beltSeat(band, waistChart(spec.waist, body));
    const belt = buildBelt({ ...band, girth: seatGirth(seat) }, seat, body);
    const sheet = layOut([...sewn.panels, belt], quilting);
    // 裤腰固定在腰上，只跟着躯干走：按远近分到大腿的权重，深屈髋时会把它转进肚子里
    const { trunk, all } = body.parts;
    const outer = join(sewn);
    const { points, panels, overlap } = cutFacings(sewn, draft, outer);
    const binding = Float64Array.from(points, (_, v) => (sewn.pinned.has(v) ? trunk : all));
    const lined = { ...join({ ...sewn, points, panels }), ...fitted(points, body, binding), overlap, liningStart: outer.index.length };
    // 面布在求解网格的开头，直接共用这一段蒙皮和约束。
    const n = sewn.points.length;
    return {
      figure, bind, cell, ...outer, sheet, ...PLAIN, belt, lined,
      // 省尖与嵌线袋上沿相接，展开图上的两条省边在此折返。
      registration: draft.weltDarts.map((name) => sewn.curves.get(name)!.at(-1)!),
      joints: lined.joints.subarray(0, n * INFLUENCES), weights: lined.weights.subarray(0, n * INFLUENCES),
      anchors: lined.anchors.subarray(0, n * 3), leash: lined.leash.subarray(0, n), clearance: lined.clearance.subarray(0, n),
    };
  }
  const { hang, skirt, ...sewn } = buildSkirt(spec, body);
  const sheet = layOut(sewn.panels, quilting);
  const mesh = join(sewn);
  const base = { figure, bind, cell, ...mesh, ...hang, skirt, sheet, ...PLAIN };
  // 裹裙靠系带收在腰上，没有扣子
  if (spec.style === 'wrap') return { ...base, layers: 2, moveSpeed: WRAP_SPEED, seamLines: true };
  // 裙腰开口处扣一粒扣子
  const { top, width } = spec.waist;
  const button = nearestVertex(mesh.positions, waistChart(spec.waist, body).point(OPENING + BUTTON_INSET, top - width / 2, new Vector3()));
  return { ...base, buttons: Uint32Array.of(mesh.cut.vertex.indexOf(button)) };
}

/**
 * 裹裙的下摆一圈不到一米，蹲、跪途中两脚张开得比它还宽，全靠叠着的前襟滑开让出来。
 * 人台按平时的 2 米/秒走，前襟来不及开，布被扯长几倍，脚踝就从网眼里穿出去（米/秒）
 */
const WRAP_SPEED = 0.8;

/** 裙腰的扣子离开口多远（弧度，绕腰） */
const BUTTON_INSET = 0.1;

/** 没有翻领、纽扣、皮带、交叠的前片 */
const PLAIN = { fasteners: [], overlap: new Uint32Array(), standTop: [], collar: null, buttons: new Uint32Array(), belt: null, lap: null };

/** 两组蒙皮按 share 混合，保留最大的几个 */
function mixSkins(a: [number, number][], b: [number, number][], share: number): [number, number][] {
  const total = new Map<number, number>();
  for (const [joint, w] of a) total.set(joint, w * share);
  for (const [joint, w] of b) total.set(joint, (total.get(joint) ?? 0) + w * (1 - share));
  const kept = [...total].sort((p, q) => q[1] - p[1]).slice(0, INFLUENCES);
  const sum = kept.reduce((s, [, w]) => s + w, 0);
  return kept.map(([joint, w]) => [joint, w / sum]);
}

/**
 * 双臂从抬平放到身侧要带着两只大袖转近 90°，放快了袖底会甩过自己、打成结；
 * 举手时袖子顺着手臂滑下来，太快会把肩上的布挤得穿过自己；跪坐时裾角也要来得及从膝下铺开（米/秒）
 */
const SLEEVE_SPEED = 0.7;
/** 大袖衫的袖子深达 72cm、腋下没有开口，手臂再快，袖底来不及滑开就被夹在胳膊和身子之间，揉成碎皱（米/秒，按指尖算） */
const OPEN_ROBE_SPEED = 0.5;

function bindTo({ joints, weights }: Hang, v: number, skin: [number, number][]): void {
  for (let k = 0; k < INFLUENCES; k++) [joints[v * INFLUENCES + k], weights[v * INFLUENCES + k]] = skin[k] ?? [0, 0];
}

/** 搭在手臂上的布按 share 随手臂走，其余随躯干 */
const armSkin = ({ x, y, z }: Vector3, body: BodyShape, share: number) =>
  mixSkins(body.skin(x, y, z, body.parts.all), body.skin(x, y, z, body.parts.core), share);

/** 披在肩上的长衫：只有挂在颈后的领口一条不许滑走，其余全靠缝线、接触和重力 */
function buildOpenRobe(spec: OpenRobeSpec, figure: Figure, body: BodyShape, bind: TorsoFrames): Constructed {
  const { sewn, regions } = draftOpenRobe(spec, body, bind);
  const { points } = sewn;
  const hang = fitted(points, body, new Float64Array(points.length).fill(body.parts.core));
  regions.forEach((region, v) => {
    if (region === 'resting') {
      hang.leash[v] = NECK_SLIP;
      return;
    }
    hang.leash[v] = -1;
    hang.clearance[v] = Infinity;
    bindTo(hang, v, armSkin(points[v], body, region));
  });
  const sheet = layOut(sewn.panels, null);
  return { figure, bind, moveSpeed: OPEN_ROBE_SPEED, seamLines: true, cell: spec.cell, ...join(sewn), ...hang, sheet, ...PLAIN };
}

/** 帯随胸廓走的比例，其余随骨盆 */
const OBI_SHARE = 0.5;

/** 浴衣：帯压住的一段跟着腰走，其余只靠缝线、接触和重力 */
function buildRobe(spec: RobeSpec, figure: Figure, body: BodyShape, bind: TorsoFrames): Constructed {
  const { sewn, regions, sash } = draftRobe(spec, body, bind);
  const { points } = sewn;
  const { core } = body.parts;
  const hang = fitted(points, body, new Float64Array(points.length).fill(core));
  hang.leash.fill(-1);
  // 帯和它压住的布是一个整体，绑同一组权重，扭腰时几层布不会互相错开。
  // 帯横跨胸廓转动的关节，一半随骨盆：上身侧弯、扭转时，帯留在腰的正中，裾不会整个跟着歪过去
  const obi = mixSkins(body.skin(0, spec.waist.height, spec.waist.z, core), [[PELVIS, 1]], OBI_SHARE);
  regions.forEach((region, v) => {
    if (region === 'trunk') return;
    // 袖子可以绕着手臂滑，裾不跟着腿走，都不设后挡
    hang.clearance[v] = Infinity;
    if (region === 'hanging') return;
    bindTo(hang, v, region === 'obi' ? obi : armSkin(points[v], body, region));
  });
  const sheet = layOut(sewn.panels, null);
  return { figure, bind, moveSpeed: SLEEVE_SPEED, seamLines: true, sash, cell: spec.cell, ...join(sewn), ...hang, sheet, ...PLAIN };
}

function buildTop(spec: TopSpec, figure: Figure, body: BodyShape, bind: TorsoFrames): Constructed {
  const draft = draftGarment(spec, body, bind);
  const sewn = sew(draft, spec.cell);
  // 没有领座时，领口一圈固定
  if (spec.collar.stand === 0) for (const [name, ids] of sewn.curves) if (name.startsWith('neck-')) for (const v of ids) sewn.pinned.add(v);
  const collar = buildCollar(spec, draft.shell, body, draft.collarFold);
  const belt = spec.belt && buildBelt(spec.belt, draft.beltSeat!, body);
  const sheet = layOut([...sewn.panels, ...[collar, belt].filter((piece) => piece !== null)], spec.quilting);
  const mesh = join(sewn);
  const pieceOf = (name: string) => draft.panels.findIndex((p) => p.name === name);
  const { points, panels } = sewn;
  const { index } = mesh;
  const heights = buttonHeights(spec, draft.nodes.get('C')!.y);
  const split = spec.closing.style === 'placket';
  const { fasteners, overlap } = split
    ? assemblePlacket(spec, heights, points, index, panels[pieceOf('placket-L')], panels[pieceOf('placket-R')])
    : { fasteners: [], overlap: new Uint32Array() };

  // 分层后再记录位置和蒙皮，衣身和袖窿共用点始终绑定躯干，避免举手牵起腰侧。
  // 有袖时袖窿被套在手臂上的袖子带着走，绑定包含三角肌。无袖时袖窿不受手臂牵引，只绑定胸廓与骨盆，
  // 否则举手时腋下的后挡随三角肌翻向外侧，把袖窿和侧缝顶离身体。
  points.forEach((p, i) => p.toArray(mesh.positions, i * 3));
  const { sleeve } = spec;
  const bodice = sleeve ? body.parts.trunk : body.parts.core;
  const binding = new Float64Array(points.length).fill(body.parts.all);
  draft.panels.forEach(({ chart }, i) => {
    if (chart instanceof TorsoChart) for (const v of panels[i].vertices) binding[v] = bodice;
  });
  const hang = fitted(points, body, binding);
  // 没有袖头且未到手腕的袖筒可沿手臂自由滑动。保留袖窿共用点的衣身约束，
  // 其余袖布靠接缝、面料张力和接触传力，避免举手时被逐点拉回蒙皮位置。
  if (sleeve && !sleeve.band && sleeve.reach.arm < SLEEVE_LENGTH.max) {
    draft.panels.forEach(({ chart }, i) => {
      if (!(chart instanceof SleeveChart)) return;
      for (const v of panels[i].vertices) if (binding[v] !== bodice) hang.leash[v] = -1;
    });
  }
  const buttons = split ? Uint32Array.from(fasteners, (f) => f.center) : placeButtons(heights, mesh.positions);
  return {
    fasteners,
    overlap,
    standTop: spec.collar.stand ? sewn.curves.get('stand-top')! : [],
    figure,
    bind,
    cell: spec.cell,
    ...mesh,
    ...hang,
    sheet,
    collar,
    buttons: buttons.map((v) => mesh.cut.vertex.indexOf(v)),
    belt,
    lap: draft.lap && { upper: pieceOf(draft.lap.upper), under: pieceOf(draft.lap.under), width: spec.closing.width },
  };
}

/** 各片合成一张网格。排料（layOut）会移动各片的裁片坐标，要先排好 */
function join({ points, panels, folds, pinned, cuff }: Omit<Sewn, 'curves' | 'panels'> & { panels: ClothPanel[] }) {
  const cutVertex: number[] = [], cutIndex: number[] = [], uv: number[] = [], gather: number[] = [], stiffness: number[] = [], panel: number[] = [];
  panels.forEach((mesh, i) => {
    const base = cutVertex.length;
    for (const v of mesh.vertices) cutVertex.push(v);
    for (const c of mesh.uv) uv.push(c);
    for (const g of mesh.gather) gather.push(g);
    for (const t of mesh.triangles) cutIndex.push(base + t);
    for (let t = 0; t < mesh.triangles.length; t += 3) {
      panel.push(i);
      stiffness.push(mesh.triangles.slice(t, t + 3).reduce((sum, v) => sum + mesh.stiffness[v] / 3, 0));
    }
  });
  const positions = new Float32Array(points.length * 3);
  points.forEach((p, i) => p.toArray(positions, i * 3));
  const flags = (marked: ReadonlySet<number>) => Uint8Array.from(points, (_, v) => (marked.has(v) ? 1 : 0));
  return {
    positions,
    index: Uint32Array.from(cutIndex, (c) => cutVertex[c]),
    cut: { vertex: Uint32Array.from(cutVertex), index: Uint32Array.from(cutIndex), uv: Float32Array.from(uv) },
    gather: Float32Array.from(gather),
    panel: Uint8Array.from(panel),
    stiffness: Float32Array.from(stiffness),
    folds,
    pinned: flags(pinned),
    cuff: flags(cuff),
  };
}

/** 各点怎么跟着人台 */
export interface Hang extends SkinWeights, Pick<GarmentMesh, 'anchors' | 'leash' | 'clearance'> {}

/** 贴身的衣服：各点跟着离它最近的骨骼，离自己在人台上原来的位置不远 */
function fitted(points: Vector3[], body: BodyShape, binding?: Float64Array): Hang {
  const n = points.length;
  const joints = new Uint16Array(n * INFLUENCES), weights = new Float32Array(n * INFLUENCES);
  points.forEach((p, i) =>
    body.skin(p.x, p.y, p.z, binding?.[i]).forEach(([joint, w], k) => {
      joints[i * INFLUENCES + k] = joint;
      weights[i * INFLUENCES + k] = w;
    }),
  );
  return {
    joints,
    weights,
    anchors: Float32Array.from(points.flatMap((p) => [...p])),
    leash: new Float32Array(n).fill(TETHER),
    clearance: Float32Array.from(points, (p, i) => body.distance(p.x, p.y, p.z, binding?.[i])),
  };
}
