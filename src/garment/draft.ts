import { shirtPattern } from './shirtPattern';
import { bisect } from '../math/bisect';
import { Vector3 } from 'three';
import { smoothUnion } from '../math/sdf';
import type { BodyShape } from '../torso/bodyShape';
import { limbName, torsoJoint, type TorsoFrames } from '../torso/skeleton';
import { BICEP_AT, SleeveChart, TORSO_TOP, TORSO_TOP_RADIUS, TorsoChart, type Chart, type Field } from './charts';
import { beltSeat, seatGirth } from './belt';
import { COLLAR_OPENING, type TopSpec } from './garments';

/**
 * 上衣的打版：按衣服的规格在人台上画出各片版片的轮廓。
 *
 * 先定衣服的外形（衣身：躯干外加放松量、从胸到下摆的直筒；袖子：从袖窿到袖口收细的筒），再像立裁一样在外形上画线：
 * 侧缝、肩缝、育克缝、袖窿、领口、门襟、下摆、袖底缝、袖口、领座上沿……线都画在坐标图（charts.ts）上，
 * 线与线相交处是节点。每片版片的轮廓是首尾相接的几条线；相邻两片共用同一条线，缝合处的点完全重合。
 * 衬衫的衣身、袖子、门襟由 shirtPattern.ts 平裁，这些线只决定初始摆放与缝合关系。
 *
 * 衬衫的版片（男衬衫原型）：左右前片、门襟、后片、育克、左右袖片（一片袖，袖山由袖窿的形状决定）、左右袖头、领座。
 * 大衣没有育克（肩缝在肩顶）、没有袖头，左右前片在前中交叠（FrontLap.ts）；羽绒服有育克、拉链门襟，没有袖头。
 */

/** 版片的一条边（缝线或布边）：所在坐标图上的一串参数点（足够密），首尾是节点 */
export interface DraftCurve {
  chart: Chart;
  path: [number, number][];
  /** 首尾节点：同名节点是同一个点 */
  from: string;
  to: string;
  /** 明线压在哪一片上（版片名）；不压明线为 null */
  stitch: string | null;
  /** 内收的省道只参与缝合，布面不外露缝线。 */
  dart?: boolean;
  /** 不是缝线，是一片盖在另一片上的边 */
  lapped: boolean;
  /** 不是缝线，是熨出的一道折痕：不受力时两侧的夹角离展平有多远（弧度，见 Fold），由参数 b 给出；不是折痕为 null */
  fold: ((b: number) => number) | null;
}

export interface DraftPanel {
  name: string;
  chart: Chart;
  /** 轮廓：依次的边（曲线名、是否反向），首尾相接 */
  outline: { curve: string; reverse: boolean }[];
  /** 固定在人台上（领座：衬了衬布，扣在脖子上） */
  pinned: boolean;
  /** 扣在手腕上的袖头：能顺着小臂往上滑，滑不过手 */
  cuff: boolean;
  /** 抗弯刚度相对面料的倍数（门襟、前片交叠处、领座、袖头衬了衬布），由坐标图参数和打版时的空间位置给出；与面料一样为 null */
  stiffness: ((a: number, b: number, point: Vector3) => number) | null;
  /** 裁片上各点比外形多移开的量（米，沿坐标图的参数 a、b 两个方向），由参数 (a, b) 与打版时的空间位置给出；与外形一致为 null */
  shift: ((a: number, b: number, point: Vector3) => [number, number]) | null;
  /** 被皮带勒住的地方横向收拢成裁片宽度的多少倍，由高度（参数 b）给出；不收拢为 null */
  gather: ((b: number) => number) | null;
  /** 布面上缝着的线（袋口、省道、门襟），path 为坐标图上的参数 */
  marks: { path: [number, number][]; groove: boolean; stitched: boolean }[];
  /** 绗缝（羽绒服的衣身与袖子；门襟、领座、袖头不绗） */
  quilted: boolean;
}

/** 缝合时按方向及沿线长度比例取平面坐标。同一块裁片的两条边也可以缝在一起。 */
export type PaperLine = (t: number, reverse: boolean) => [number, number];
export type Paper = Record<string, PaperLine>;
export type Measure = (curve: string) => number;

/** 上衣的各片版片与缝在上面的部件 */
export interface Draft {
  paper?: (measure: Measure) => Map<string, Paper>;
  /** 衣身的外形（翻领贴着它） */
  shell: Field;
  /** 领座上沿在绕脖子的角度 a（0 为正前方）处的点（翻领从这里翻下来）；没有领座为 null */
  collarFold: ((a: number, out: Vector3) => Vector3) | null;
  /** 皮带所在的衣身表面（见 BeltMesh）；不系皮带为 null */
  beltSeat: Float32Array | null;
  nodes: Map<string, Vector3>;
  curves: Map<string, DraftCurve>;
  panels: DraftPanel[];
  /** 左右前片交叠时压在上面、下面的版片（名）；缝门襟的为 null */
  lap: { upper: string; under: string } | null;
}

/** 衣身外形：直筒的上端（腋下）高度；直筒的下端在下摆以下这么多 */
const DRAPE_TOP = 1.3;
/** 直筒上端收成扁圆的顶，高这么多（米）：布从肩上斜着搭到胸前、肩胛，接到直筒上没有棱 */
const DRAPE_CAP = 0.16;
/** 在这一段高度里，放松量从胸前的逐渐收到只比布料的厚度多 REST_GAP：布压在肩上、围在颈根，不像胸前那样离开身体 */
const REST_FROM = 1.36;
const REST_TO = 1.46;
const REST_GAP = 0.0015;
const DRAPE_BELOW_HEM = 0.05;
/** 领口：坐标图上找领口时参数的上限（仰角约 85°） */
const NECK_LIMIT = TORSO_TOP + 1.48 * TORSO_TOP_RADIUS;
/** 曲线的参数点数（每条线；版片网格另按边长重新取样） */
const PATH_SAMPLES = 48;
/** 衬布的抗弯、抗压刚度倍率；领座、袖头是两层布夹一层硬衬，自己就立成一圈 */
const PLACKET_STIFFNESS = 3;
export const BAND_STIFFNESS = 20;
/** 衬衫领座由双层面料夹衬，能够随敞开的前襟弯折。 */
export const COLLAR_STIFFNESS = 6;
/** 大衣前中交叠处：两层呢料，里面还有挂面与黏合衬 */
const LAP_STIFFNESS = 10;
/** 版型离人台至少这么远（袖子切进肘部时退到这里） */
const SLEEVE_GAP = 0.006;
/** 加进的布从离中线这么远处起（米，沿布面：前中交叠的两层布以外），均匀摊到侧缝 */
const SPREAD_FROM = 0.035;
/** 加进的布从肩下这一高度起逐渐加宽，到胸围处加足 */
const SPREAD_TOP = 1.4;
const SPREAD_CHEST = 1.26;
/** 被皮带收拢的布在皮带上下各这么宽的一段里放开（米） */
const GATHER_BAND = 0.045;
/** 袖山加高的量到离肩关节这么远处（米）收完 */
const CAP_END = 0.14;

export function draftGarment(spec: TopSpec, body: BodyShape, frames: TorsoFrames): Draft {
  const shell = shellField(spec, body, frames);
  const torso = new TorsoChart(shell);
  const nodes = new Map<string, Vector3>();
  const curves = new Map<string, DraftCurve>();
  const panels: DraftPanel[] = [];
  const p = new Vector3();

  const node = (name: string, chart: Chart, [a, b]: [number, number]): [number, number] => {
    nodes.set(name, chart.point(a, b, new Vector3()));
    return [a, b];
  };
  const curve = (name: string, chart: Chart, path: [number, number][], from: string, to: string, stitch: string | null, dart = false) => {
    curves.set(name, { chart, path, from, to, stitch: spec.topstitch ? stitch : null, dart, lapped: false, fold: null });
  };
  /** 参数从 a0 到 a1 的一段（PATH_SAMPLES 个点），b 由 at(a) 给出 */
  const along = (a0: number, a1: number, at: (a: number) => number): [number, number][] =>
    Array.from({ length: PATH_SAMPLES + 1 }, (_, k) => {
      const a = a0 + ((a1 - a0) * k) / PATH_SAMPLES;
      return [a, at(a)];
    });
  const z = (a: number, b: number) => torso.point(a, b, p).z;
  const x = (a: number, b: number) => torso.point(a, b, p).x;

  // 领口：躯干坐标图上仰角一定的一圈（从胸口上方看颈根）：前中落在锁骨窝、两侧在颈根、后中在第七颈椎，前低后高。
  // 领座上沿：从领口沿脖子竖直向上 stand
  const neckS = TORSO_TOP + ((spec.collar.neckline * Math.PI) / 180) * TORSO_TOP_RADIUS;
  const standTop =
    spec.collar.stand > 0
      ? (a: number) => {
          const height = torso.point(a, neckS, p).y + spec.collar.stand;
          return bisect((b) => torso.point(a, b, p).y - height, neckS, NECK_LIMIT);
        }
      : null;
  // 下摆：前后中最低，两侧升高 hemRise（衬衫的弧形下摆），侧缝处水平
  const hemAt = (a: number) => spec.hem + spec.hemRise * Math.sin(a) ** 2;
  const { closing } = spec;
  const split = closing.style === 'placket';
  const center = (s: string) => split && s === 'R' ? 'C-R' : 'C';
  /** 前中交叠时，上层前片的边在人的哪一侧（男装左压右，边在右侧；女装相反）；缝门襟时两侧都有边 */
  const lapSide = closing.style === 'lap' ? (spec.figure === 'male' ? 'R' : 'L') : null;

  const sides = [
    { s: 'R', sign: -1, side: 'right' as const },
    { s: 'L', sign: 1, side: 'left' as const },
  ];
  /** 各侧的节点参数 */
  const at: Record<string, { neck: number; edgeHem: number; edgeNeck: number; yoke: number; shoulder: number }> = {};
  for (const { s, sign, side } of sides) {
    // 袖窿：坐标图上的一圈，底在侧缝上（腋下），顶在肩点；前后各宽 armhole.width，上半部收窄
    const shoulder = frames.p[torsoJoint(limbName('shoulder', side))];
    // 肩点在肩关节的正上方一带
    const tip = traceDown(shell, sign * spec.armhole.shoulder, shoulder.z);
    const [tipA, tipB] = torso.coords(tip);
    const sideA = (sign * Math.PI) / 2;
    const depth = spec.armhole.depth;
    const middle = (depth + tipB) / 2, half = (tipB - depth) / 2;
    const width = spec.armhole.width / torso.radius(middle);
    const loop = (alpha: number): [number, number] => [
      sideA + ((tipA - sideA) * (1 - Math.cos(alpha))) / 2 - sign * width * Math.sin(alpha) * (1 - 0.3 * Math.max(0, -Math.cos(alpha))),
      middle - half * Math.cos(alpha),
    ];
    const loopPath = (a0: number, a1: number) => along(a0, a1, (alpha) => alpha).map(([alpha]) => loop(alpha));
    // 前片上沿（肩缝）与袖窿、领口的交点：前后位置在 spec.shoulder 处
    const shoulderAlpha = bisect((alpha) => z(...loop(alpha)) - spec.shoulder, Math.PI / 2, Math.PI);
    const neckA = bisect((a) => z(a, neckS) - spec.shoulder, 0, sign * Math.PI);
    // 育克缝与袖窿后侧的交点
    const yokeAlpha = spec.yoke === null ? shoulderAlpha : 2 * Math.PI - Math.acos((middle - spec.yoke) / half);
    node(`A${s}`, torso, loop(0));
    node(`S${s}`, torso, loop(shoulderAlpha));
    // 没有育克时后片直接到肩缝，袖窿后段的终点就是肩点
    const yokeNode = spec.yoke === null ? `S${s}` : `B${s}`;
    if (spec.yoke !== null) node(yokeNode, torso, loop(yokeAlpha));
    node(`N${s}`, torso, [neckA, neckS]);
    node(`H${s}`, torso, [sideA, hemAt(sideA)]);
    const front = `front-${s}`;
    const back = 'back';
    const upper = spec.yoke === null ? back : 'yoke';
    curve(`side-${s}`, torso, along(hemAt(sideA), depth, (b) => b).map(([b]) => [sideA, b]), `H${s}`, `A${s}`, back);
    if (spec.block?.dart) {
      const tip = node(`D${s}`, torso, [sign * 0.73, depth - 0.03]);
      const path = along(0, 1, (t) => t).map(([t]): [number, number] => [sideA + (tip[0] - sideA) * t, depth + (tip[1] - depth) * t]);
      curve(`dart-${s}`, torso, path, `A${s}`, `D${s}`, null, true);
    }
    curve(`armhole-front-${s}`, torso, loopPath(0, shoulderAlpha), `A${s}`, `S${s}`, front);
    curve(`armhole-back-${s}`, torso, loopPath(2 * Math.PI, yokeAlpha), `A${s}`, yokeNode, back);
    if (spec.yoke !== null) curve(`armhole-yoke-${s}`, torso, loopPath(yokeAlpha, shoulderAlpha), `B${s}`, `S${s}`, 'yoke');
    const shoulderPoint = loop(shoulderAlpha);
    curve(`shoulder-${s}`, torso, along(0, 1, (t) => t).map(([t]) => [neckA + (shoulderPoint[0] - neckA) * t, neckS + (shoulderPoint[1] - neckS) * t]), `N${s}`, `S${s}`, upper);
    at[s] = { neck: neckA, edgeHem: 0, edgeNeck: 0, yoke: loop(yokeAlpha)[0], shoulder: shoulderAlpha };

    // 前中的边（门襟的两边，或上层前片的一边）：竖直平面 x = ±width / 2 与衣身的交线
    if (!lapSide || lapSide === s) {
      const edgeX = (sign * closing.width) / 2;
      const onEdge = (b: number) => bisect((a) => x(a, b) - edgeX, 0, sideA);
      const hemA = bisect((a) => x(a, hemAt(a)) - edgeX, 0, sideA);
      const neckEdgeA = bisect((a) => x(a, neckS) - edgeX, 0, neckA);
      node(`EH${s}`, torso, [hemA, hemAt(hemA)]);
      node(`EN${s}`, torso, [neckEdgeA, neckS]);
      const path = along(hemAt(hemA), neckS, (b) => b).map(([b]): [number, number] => [onEdge(b), b]);
      path[0] = [hemA, hemAt(hemA)];
      path[path.length - 1] = [neckEdgeA, neckS];
      curve(`front-edge-${s}`, torso, path, `EH${s}`, `EN${s}`, split ? `placket-${s}` : 'placket');
      curve(`hem-front-${s}`, torso, along(sideA, hemA, hemAt), `H${s}`, `EH${s}`, front);
      curve(`neck-front-${s}`, torso, along(neckA, neckEdgeA, () => neckS), `N${s}`, `EN${s}`, standTop ? 'stand' : front);
      curve(`neck-center-${s}`, torso, along(neckEdgeA, 0, () => neckS), `EN${s}`, center(s), standTop ? 'stand' : 'placket');
      at[s].edgeHem = hemA;
      at[s].edgeNeck = neckEdgeA;
    } else {
      curve(`neck-front-${s}`, torso, along(neckA, 0, () => neckS), `N${s}`, 'C', standTop ? 'stand' : front);
    }

    const { sleeve: sleeveSpec } = spec;
    if (!sleeveSpec) continue;
    // 袖子：袖窿一圈（从袖窿底起，与上面几段同一条线），袖底缝在袖窿底，袖口一圈
    const armhole = along(0, 2 * Math.PI, (alpha) => alpha)
      .slice(0, -1)
      .map(([alpha]) => torso.point(...loop(alpha), new Vector3()));
    const { cap, reach } = sleeveSpec;
    const elbow = frames.p[torsoJoint(limbName('elbow', side))], wrist = frames.p[torsoJoint(limbName('wrist', side))];
    const axisEnd = reach.arm > 1 ? wrist : elbow;
    const span = shoulder.distanceTo(axisEnd);
    const covered = reach.arm > 1 ? span - (2 - reach.arm) * elbow.distanceTo(wrist) : span * reach.arm;
    const length = covered + reach.beyond - sleeveSpec.band;
    const sleeve = new SleeveChart(body, shoulder, axisEnd, { armhole, bicep: sleeveSpec.bicep, end: sleeveSpec.end, length, arm: body.parts.arm[side], gap: SLEEVE_GAP });
    const cuff = sleeveSpec.band > 0 ? `cuff-${s}` : null;
    node(`E${s}`, sleeve, [0, length]);
    curve(`underarm-${s}`, sleeve, along(sleeve.armholeAt(0)[0], length, (t) => t).map(([t]) => [0, t]), `A${s}`, `E${s}`, null);
    curve(`sleeve-end-${s}`, sleeve, along(0, 2 * Math.PI, () => length), `E${s}`, `E${s}`, cuff ?? `sleeve-${s}`);
    // 袖窿沿 α 增大时 ψ 的走向：袖片的轮廓沿袖窿一圈后，袖口一圈要反过来走
    const forward = sleeve.coords(nodes.get(`S${s}`)!)[0] < Math.PI;
    const armholeOutline =
      spec.yoke === null
        ? [
            { curve: `armhole-front-${s}`, reverse: false },
            { curve: `armhole-back-${s}`, reverse: true },
          ]
        : [
            { curve: `armhole-front-${s}`, reverse: false },
            { curve: `armhole-yoke-${s}`, reverse: true },
            { curve: `armhole-back-${s}`, reverse: true },
          ];
    panels.push({
      name: `sleeve-${s}`,
      chart: sleeve,
      outline: [
        ...armholeOutline,
        { curve: `underarm-${s}`, reverse: false },
        { curve: `sleeve-end-${s}`, reverse: forward },
        { curve: `underarm-${s}`, reverse: true },
      ],
      pinned: false,
      cuff: false,
      stiffness: null,
      shift: cap === null ? null : (psi, t) => [
        0,
        sleeveSpec.slack * ramp(t, BICEP_AT, length) - cap * ((1 - Math.cos(psi)) / 2) * (1 - ramp(t, sleeve.armholeAt(psi)[0], CAP_END)),
      ],
      gather: null,
      marks: [],
      quilted: spec.quilting !== null,
    });
    if (cuff) {
      const end = length + sleeveSpec.band;
      node(`F${s}`, sleeve, [0, end]);
      curve(`cuff-seam-${s}`, sleeve, along(length, end, (t) => t).map(([t]) => [0, t]), `E${s}`, `F${s}`, null);
      curve(`cuff-end-${s}`, sleeve, along(0, 2 * Math.PI, () => end), `F${s}`, `F${s}`, cuff);
      panels.push({
        name: cuff,
        chart: sleeve,
        outline: [
          { curve: `sleeve-end-${s}`, reverse: false },
          { curve: `cuff-seam-${s}`, reverse: false },
          { curve: `cuff-end-${s}`, reverse: true },
          { curve: `cuff-seam-${s}`, reverse: true },
        ],
        pinned: false,
        cuff: true,
        stiffness: () => BAND_STIFFNESS,
        shift: null,
        gather: null,
      marks: [],
        quilted: false,
      });
    }
  }

  // 前中、下摆、后领口、育克缝、领座
  node('C', torso, [0, neckS]);
  if (split) node(center('R'), torso, [0, neckS]);
  const { R, L } = at;
  curve('neck-back', torso, along(L.neck, R.neck + 2 * Math.PI, () => neckS), 'NL', 'NR', standTop ? 'stand' : spec.yoke === null ? 'back' : 'yoke');
  curve('hem-back', torso, along(Math.PI / 2, (3 * Math.PI) / 2, hemAt), 'HL', 'HR', 'back');
  if (spec.yoke !== null) {
    const yoke = spec.yoke;
    curve('yoke-seam', torso, along(L.yoke, R.yoke + 2 * Math.PI, () => yoke), 'BL', 'BR', 'yoke');
  }
  const o = (curve: string, reverse = false) => ({ curve, reverse });
  const panel = (name: string, outline: DraftPanel['outline'], options: Partial<DraftPanel>) =>
    panels.push({ name, chart: torso, outline, pinned: false, cuff: false, stiffness: null, shift: null, gather: null, marks: [], quilted: false, ...options });
  const quilted = spec.quilting !== null;
  const seat = spec.belt && beltSeat(spec.belt, torso);
  const gather = seat && beltGather(spec, seat);
  /** 衣身的前后片：切展加布、皮带收拢。middle 为衣身这一面的中线所在的角度 */
  const bodice = (name: string, middle: number, outline: DraftPanel['outline'], stiffness: DraftPanel['stiffness'] = null) =>
    panel(name, outline, { shift: spreadShift(spec, torso, middle), stiffness, gather, quilted });
  /** 前片从侧缝起到领口的一段：侧缝、袖窿、肩缝、领口 */
  const frontSide = (s: string) => [
    o(`side-${s}`),
    ...(spec.block?.dart ? [o(`dart-${s}`), o(`dart-${s}`, true)] : []),
    o(`armhole-front-${s}`), o(`shoulder-${s}`, true), o(`neck-front-${s}`),
  ];
  /** 前片到这一侧的边为止 */
  const frontToEdge = (s: string) => bodice(`front-${s}`, 0, [...frontSide(s), o(`front-edge-${s}`, true), o(`hem-front-${s}`, true)]);
  let lap: Draft['lap'] = null;
  if (lapSide) {
    // 上层前片越过前中线，盖到另一侧的边上
    const upper = lapSide === 'R' ? 'L' : 'R';
    curve('hem-lap', torso, along(upper === 'R' ? -Math.PI / 2 : Math.PI / 2, at[lapSide].edgeHem, hemAt), `H${upper}`, `EH${lapSide}`, `front-${upper}`);
    frontToEdge(lapSide);
    const double = (a: number, b: number) => (Math.abs(x(a, b)) < closing.width / 2 ? LAP_STIFFNESS : 1);
    bodice(`front-${upper}`, 0, [...frontSide(upper), o(`neck-center-${lapSide}`, true), o(`front-edge-${lapSide}`, true), o('hem-lap', true)], double);
    lap = { upper: `front-${upper}`, under: `front-${lapSide}` };
    // 门襟的止口与领边一样压一道明线
    Object.assign(curves.get(`front-edge-${lapSide}`)!, { stitch: lap.upper, lapped: true });
  } else if (split) {
    // 两片从同一张纸样裁出。靠衣身的一边共用前片缝线，对面的止口是独立布边。
    for (const { s } of sides) {
      frontToEdge(s);
      const other = s === 'L' ? 'R' : 'L';
      const name = `placket-${s}`;
      node(`tip-${s}`, torso, [at[other].edgeNeck, neckS]);
      node(`bottom-${s}`, torso, [at[other].edgeHem, hemAt(at[other].edgeHem)]);
      curve(`tab-${s}`, torso, along(0, at[other].edgeNeck, () => neckS), center(s), `tip-${s}`, 'stand');
      const edge = curves.get(`front-edge-${other}`)!;
      curve(`free-${s}`, torso, edge.path, `bottom-${s}`, `tip-${s}`, name);
      curve(`hem-${name}`, torso, along(at[other].edgeHem, at[s].edgeHem, hemAt), `bottom-${s}`, `EH${s}`, name);
      panel(name, [o(`hem-${name}`), o(`front-edge-${s}`), o(`neck-center-${s}`), o(`tab-${s}`), o(`free-${s}`, true)], {
        stiffness: () => PLACKET_STIFFNESS,
      });
    }
  } else {
    curve('hem-placket', torso, along(R.edgeHem, L.edgeHem, hemAt), 'EHR', 'EHL', 'placket');
    for (const s of ['R', 'L']) frontToEdge(s);
    panel('placket', [o('hem-placket'), o('front-edge-L'), o('neck-center-L'), o('neck-center-R', true), o('front-edge-R', true)], { stiffness: () => PLACKET_STIFFNESS, gather });
  }
  if (spec.yoke !== null) {
    bodice('back', Math.PI, [o('hem-back'), o('side-R'), o('armhole-back-R'), o('yoke-seam', true), o('armhole-back-L', true), o('side-L', true)]);
    panel('yoke', [o('yoke-seam'), o('armhole-yoke-R'), o('shoulder-R', true), o('neck-back', true), o('shoulder-L'), o('armhole-yoke-L', true)], { quilted });
  } else {
    bodice('back', Math.PI, [
      o('hem-back'),
      o('side-R'),
      o('armhole-back-R'),
      o('shoulder-R', true),
      o('neck-back', true),
      o('shoulder-L'),
      o('armhole-back-L', true),
      o('side-L', true),
    ]);
  }
  if (standTop) {
    // 衬衫的领座延伸到两条独立止口，前端也要分开，避免在第一颗扣子上方焊住两层。
    const neckSide = (s: string) => [
      o(`neck-front-${s}`),
      ...(!lapSide || lapSide === s ? [o(`neck-center-${s}`)] : []),
      ...(split ? [o(`tab-${s}`)] : []),
    ];
    const neckRing = [...neckSide('L').map(({ curve }) => o(curve, true)).reverse(), o('neck-back'), ...neckSide('R')];
    const end = (s: string, base: number, a: number) => {
      const top = `CT-${s}`, name = `stand-end-${s}`;
      const height = standTop(a);
      node(top, torso, [a, height]);
      // 下端保留整段门襟搭量，上端沿圆角收至翻领起点，给对侧翻下来的领片留出空间。
      const path = split
        ? along(0, Math.PI / 2, (t) => neckS + (height - neckS) * Math.sin(t))
          .map(([t, b]): [number, number] => [a + (base - a) * Math.cos(t), b])
        : along(neckS, height, (b) => b).map(([b]): [number, number] => [a, b]);
      curve(name, torso, path, split ? `tip-${s}` : 'C', top, null);
      return { top, name, a };
    };
    const left = split ? end('L', R.edgeNeck, COLLAR_OPENING) : end('L', 0, 0);
    const right = split ? end('R', L.edgeNeck, -COLLAR_OPENING) : left;
    curve('stand-top', torso, along(left.a, 2 * Math.PI + right.a, standTop), left.top, right.top, 'stand');
    panel('stand', [...neckRing, o(right.name), o('stand-top', true), o(left.name, true)], { pinned: true, stiffness: () => split ? COLLAR_STIFFNESS : BAND_STIFFNESS });
  }
  const collarFold = standTop ? (a: number, out: Vector3) => torso.point(a, standTop(a), out) : null;
  const { block } = spec;
  const paper = block ? (measure: Measure) => shirtPattern(spec, block, measure) : undefined;
  return { paper, shell, collarFold, beltSeat: seat, nodes, curves, panels, lap };
}

/**
 * 衣身的外形：人台躯干（含肩，不含手臂）外加放松量，与从腋下到下摆的椭圆直筒平滑合并
 * （衣服从胸、臀直着垂下来，不贴着腰）。直筒的半宽、半厚从腋下到下摆线性过渡
 */
function shellField(spec: TopSpec, body: BodyShape, frames: TorsoFrames): Field {
  const { drape, hem, ease, fabric } = spec;
  const resting = Math.min(fabric.thickness + REST_GAP, ease);
  const bottom = hem - DRAPE_BELOW_HEM;
  const girdle = GIRDLE.r.clone().setX(Math.abs(frames.p[torsoJoint(limbName('shoulder', 'right'))].x) + GIRDLE.r.x);
  return (x, y, z) => {
    const t = Math.min(Math.max((DRAPE_TOP - y) / (DRAPE_TOP - hem), 0), 1);
    const a = drape.top[0] + (drape.hem[0] - drape.top[0]) * t;
    const b = drape.top[1] + (drape.hem[1] - drape.top[1]) * t;
    // 椭圆的距离近似（同人台的椭球）
    const cap = Math.max(y - DRAPE_TOP, 0) / DRAPE_CAP;
    const k0 = Math.hypot(x / a, z / b, cap);
    const k1 = Math.hypot(x / (a * a), z / (b * b), cap / DRAPE_CAP);
    const tube = Math.max(k1 > 0 ? (k0 * (k0 - 1)) / k1 : -Math.min(a, b), bottom - y);
    const loose = ease + (resting - ease) * ramp(y, REST_FROM, REST_TO);
    const trunk = smoothUnion(body.distance(x, y, z, body.parts.trunk) - loose, tube, 0.05);
    // 肩带：布从肩胛、胸大肌直接搭到三角肌上，不贴进腋窝前后的凹处
    const gx = x / girdle.x, gy = (y - GIRDLE.c.y) / girdle.y, gz = (z - GIRDLE.c.z) / girdle.z;
    const g0 = Math.sqrt(gx * gx + gy * gy + gz * gz);
    const g1 = Math.hypot(gx / girdle.x, gy / girdle.y, gz / girdle.z);
    return smoothUnion(trunk, (g0 * (g0 - 1)) / g1, GIRDLE_BLEND);
  };
}

/** 前后左右每一片加进的布在高度 b 处多宽（米） */
function spreadWidth({ spread, hem }: TopSpec, b: number): number {
  if (!spread) return 0;
  const chest = spread.chest * ramp(-b, -SPREAD_TOP, -SPREAD_CHEST);
  const t = ramp(-b, -SPREAD_CHEST, -hem);
  return chest + t * spread.hem;
}

/**
 * 切展：中线两侧的裁片各向外移开，移开的量从中线旁到侧缝均匀增加到加进的宽度。
 * 布要摊开：集中加在一条线上，皮带一勒就总在那里鼓出一道褶，左右对称；摊开了，褶落在哪里由布自己决定
 */
function spreadShift(spec: TopSpec, torso: TorsoChart, middle: number): DraftPanel['shift'] {
  if (!spec.spread || (spec.spread.chest === 0 && spec.spread.hem === 0)) return null;
  return (a, b) => {
    const turn = Math.atan2(Math.sin(a - middle), Math.cos(a - middle));
    return [Math.sign(turn) * spreadWidth(spec, b) * ramp(Math.abs(turn), SPREAD_FROM / torso.radius(b), Math.PI / 2), 0];
  };
}

/** 皮带勒住的布：衣身一圈（前后片、门襟）在皮带下收拢到它的围度，往上往下逐渐放开 */
function beltGather(spec: TopSpec, seat: Float32Array): DraftPanel['gather'] {
  const { height, girth, width } = spec.belt!;
  const around = seatGirth(seat) + 4 * spreadWidth(spec, height);
  return (b) => {
    const t = 1 - ramp(Math.abs(b - height), width / 2, width / 2 + GATHER_BAND);
    return 1 - (1 - girth / around) * t * t * (3 - 2 * t);
  };
}

/**
 * 衣身外形上的肩带：横跨两肩的扁椭球（版型姿态的人体空间），填平腋窝前后、肩胛与三角肌之间的凹处。
 * 半宽比肩关节再宽出 r.x。衣服在那里是绷着搭过去的；也让躯干的坐标图在袖窿外处处连续（射线不会从后背跳到三角肌的背面）
 */
const GIRDLE = { c: new Vector3(0, 1.37, -0.02), r: new Vector3(0.07, 0.1, 0.11) };
const GIRDLE_BLEND = 0.04;

/** t 从 from 到 to 时由 0 线性增到 1，两端之外不变 */
export const ramp = (t: number, from: number, to: number) => Math.min(Math.max((t - from) / (to - from), 0), 1);

/** 从上方竖直向下找到外形的表面（肩顶） */
function traceDown(field: Field, x: number, z: number): Vector3 {
  let y = 1.9;
  for (let k = 0; k < 200; k++) {
    const d = field(x, y, z);
    if (Math.abs(d) < 1e-6) break;
    y -= d;
  }
  return new Vector3(x, y, z);
}
