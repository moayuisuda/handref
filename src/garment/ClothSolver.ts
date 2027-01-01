import { BUTTON_THICKNESS, COMPRESSED_GAP, PLACKET_GAP, SHANK_LENGTH, SLOT_HALF, SLOT_RADIUS, SHANK_RADIUS } from './placket';
import { MathUtils, Vector3 } from 'three';
import type { BodyShape, ClothRoom } from '../torso/bodyShape';
import type { Figure } from '../torso/figures';
import { fromWords, type PartSet } from '../torso/partSet';
import { copyFrames, createFrames, type TorsoFrames } from '../torso/skeleton';
import { BOARD, STOOL } from '../torso/stool';
import { BodyField } from './BodyField';
import {
  batchWidth, CONTACT_LANES, DISPLACEMENT_SCALE, GRID_TABLE, gridBytes, GROUPS_PER_BATCH, SEARCH_LANES, UNIFORM_STRIDE,
  type BoundKernel, type ClothGpu, type KernelName,
} from './clothGpu';
import { NO_VERTEX, weaveElements, clothTopology, vertexInverseMass, type ClothPattern, type Edges, type Group, type Hinges } from './clothTopology';
import { bendingRigidity, type Fabric } from './garments';
import { GRIP_SPEED, MAX_SUBSTEPS, SUBSTEP, stepDuration } from './clothTime';

/** 重铺预解的模拟时间上限（秒）。布被腿和地面夹紧时，局部张力可能一直无法释放。 */
const RELAX_LIMIT = 1;
/** 穿衣时把已解开的两襟拨向各自一侧。只施加一次短暂的力（牛），松手后完全自由。 */
const RELEASE_STEPS = Math.round(0.4 / SUBSTEP);
const RELEASE_FORCE = 0.045;
/** motion.wgsl 的 Grip 在顶点列表前存目标位置、点数和本子步的抓取冲量信息。 */
export const GRIP_HEADER_FLOATS = 8;
/** 自碰撞的间距不超过网格边长的这一比例，见 selfDistance */
const MESH_SHARE = 0.45;
/**
 * 找接触时额外留的余量（米）：约束互相推挤、加速的位移不体现在预计的移动里。
 * 到下次查找之前，各点偏离预计要走的一段不超过它的一半
 */
const CONTACT_SLACK = 0.003;
/**
 * 除去随整个人台一起移动的，布最多走这么远（米）就重新找一遍可能碰到的布，最快每子步一遍；
 * 再快的布在两遍之间也只走这么远。查找的范围随它变大：太大则每遍要看的布太多，比多找几遍还慢
 */
const MAX_TRAVEL = 0.008;
/**
 * 布绷着时要找得更勤。拖动时每遍查找还要把手的拉力沿布传开（followDrag），隔得久了布会被拉长；
 * 重铺后布从静止弹回，按速度估不出要走多远，两遍之间的行程又有限，隔得久了会一直松不开
 */
const TAUT_TRAVEL = 0.004;
/** 每子步推开几遍 */
const PUSHES = 8;
/** 手臂、坐板推开布的三角形的遍数：相邻三角形的位移取平均，一遍推不到位 */
const FACE_PASSES = 4;
/**
 * 让夹在一起的布跟着人台一起走，每子步做几遍：一处改了会牵连旁边的，一遍传一层。结果在一帧内逐子步接着用；
 * 一帧开头从头算起，多做几遍，要传得过两条腿之间夹着的六层百褶
 */
const TOGETHER = 4;
const TOGETHER_FIRST = 16;
/** 上装贴身绑定，袖料在每个子步都从手臂的位移出发。 */
const SLEEVE_PASSES = 6;
/**
 * 已近于 selfDistance 的两层布，每子步最多推开这么多（米）。裙摆砸到地上，叠着的几层被一起压扁，要赶在间隙缩到
 * 舍入误差以下之前撑开，否则布会翻到另一侧；太大则推开的速度过快，给布注入能量
 */
const RECOVERY = 2e-3;
/** 已经穿插的布，每子步沿交线缩短的方向移动这么多（米） */
const UNTANGLE = 3e-4;
/** 接触和穿插缓冲的基础容量 */
const MIN_CONTACTS = 1 << 17;
const MIN_CROSSINGS = 1 << 12;

/**
 * 折痕锐度为 0、为 1 时的屈服角（弧度，相邻两个三角形之间），之间按对数过渡。
 * 下限要大于衣身绕过身体的自然弧度（网格边长 / 躯干半径，约 0.1），否则平顺的衣身也会折成一块块碎面
 */
const CREASE_ROUND = 0.8;
const CREASE_SHARP = 0.12;

/**
 * 布的内阻尼：每子步消去相邻两点相对速度的这一比例。纱线之间的摩擦很快吃掉布面自身的抖动，整块布一起的摆动不受影响；
 * 没有它，约束互相拉扯（腋下挤在一起的布、绷紧的缝线）产生的速度无处消耗，布像被风吹着一样一直抖
 */
const INTERNAL_DAMPING = 0.3;
/**
 * 受压时的柔度（米/牛）：布几乎拉不长，但一压就塌成小于网格的细褶，只用很小的力抵抗。压缩也按几乎不可伸缩处理时，
 * 肘弯里挤在一起的布没有地方可去，拉伸、弯曲、自碰撞互相拉锯，一直抖动
 */
const COMPRESSION = 0.4;

/** 没有地面时地面的高度（米）：低到碰不到 */
const NO_FLOOR = -1e3;

/** 未合批的着色器工作组大小 */
const WORKGROUP = 64;

/** 人台对各点的牵引（与 positions 同样排列） */
export interface Anchors {
  /** 锚点：固定点就在这里，其余点不离它超过 leash */
  position: Float32Array;
  /** 锚点处衣服的外法线：后挡的方向 */
  normal: Float32Array;
  /** 只能从锚点往这个方向去（袖头）；没有限制的点为 0 */
  slide: Float32Array;
  /** 人台这一帧把布从现在的位置带着走多远（米） */
  carried: Float32Array;
}

/** 已提交、结果还没采用的一帧 */
interface Flight {
  /** 自由点本帧最多下降多少。下帧提交时，这帧可能还没读回。 */
  drop: number;
  /** 这一帧末人台的姿态 */
  pose: TorsoFrames;
  readback: GPUBuffer;
  /** 读回缓冲已映射。只表示数据到了，写进 positions 要等 land 按提交的次序进行 */
  mapped: Promise<void>;
  duration: number;
}

export interface ClothInput extends ClothPattern {
  figure: Figure;
  wrapped: PartSet;
  /** 初始位置（版型姿态） */
  positions: Float32Array;
  collarStart: number;
  fabric: Fabric;
  /** 各点离锚点的最大距离（米） */
  leash: Float32Array;
  /** 人台站在地上（y = 0）、可能坐着凳子：布也落在上面（torso/stool.ts） */
  grounded: boolean;
  /** 人台手臂、腿上的圆台个数（BodyShape.sweptLimbs）：布面也不能被它们穿过 */
  limbs: number;
  /** 身前叠着几层布（GarmentMesh.layers） */
  layers?: number;
  open: ReadonlySet<number>;
  /** 后挡：各点沿锚点法线的反方向最多移动的距离（米） */
  backstop: Float32Array;
}

/** 穿好站定时的布形，以及门襟已经拨开到第几步 */
export interface Standing {
  positions: Float32Array;
  releaseStep: number;
}

/**
 * 布料模拟：扩展的基于位置的动力学（XPBD），在显卡上做小步长迭代（着色器见 shaders/）。
 *   - 机织布（weave.wgsl）：每个三角形按纸样经纬联合求解两个拉伸和剪切，每子步正反各扫两遍。
 *   - 其他面料（stretch.wgsl）：网格每条边的长度约束，静止长度取自展平的裁片，几乎不可伸长；受压时阻力很小（COMPRESSION），
 *     布向面外拱起成褶子。每子步正反各扫一遍（对称 Gauss–Seidel），只朝一个方向扫时误差被一路推到末端、不断放大；
 *   - 弯曲（bend.wgsl）：相邻两个三角形的二面角趋向展平（离散薄壳，Grinspun 2003）：布是平的，衣服的立体全靠裁剪与缝合（拉伸约束），
 *     版型曲面上衣身与袖筒交接处的折角不是布本身的形状，保留下来会在胸前留一道横棱。
 *     刚度取面料的抗弯刚度、按网格尺寸换算，与网格疏密无关；挺括的面料褶子大而少、面与面之间是平整的大块。
 *     折角超过屈服角之后弯矩不增反降（浆过的布、纸折出一道棱之后就顺着那道棱弯）：弯折集中到少数几条边上，面与面之间保持平整。
 *     sharpness 越大，屈服角越小、屈服之前越硬。回弹面料在大弯折下仍有回复弯矩，锐度控制从曲率抗弯过渡到线性角弹簧；
 *     熨出的折痕（百褶、裤线）趋向的不是展平，而是熨好的角度；
 *   - 地面与凳子（motion.wgsl）：布落在上面、从凳边垂下去，同样有摩擦；与人台夹着布时以人台为准；
 *   - 碰撞（bodyContact.wgsl、motion.wgsl）：人台的距离场，保持布料厚度的距离，接触处按摩擦系数抵消相对人台表面的切向滑动；
 *   - 自碰撞（contactFind.wgsl、contactSolve.wgsl）：布面不穿过自己，袖子不会穿进衣身、褶子的两面不会互相穿过；
 *   - 固定点（领座）跟随人台，各点与锚点的距离不超过 leash（长程约束，防止大幅动作后衣服脱落）；
 *   - 后挡：各点沿锚点法线的反方向最多移动 backstop，不会陷进人台太深。碰撞只沿最近的表面推出去，
 *     被夹住、越过手臂中线的点会从另一侧出来，手臂就从袖子里露出来；后挡总是把它推回原来的一侧。
 *
 * 自碰撞：两块三角形网格要互相穿过，必定先有一个点穿过一个三角形，或一条边穿过另一条边，只要这两种接触都守住，布就不会穿插。
 *   1. 查找：布每移动 MAX_TRAVEL 就找出接下来可能碰到的点面对、边边对；
 *   2. 推开：普通布面按 selfDistance 推开，重叠的门襟在扣脚压力下可压缩到压实间距；
 *   3. 上限：每个点在一个子步里（相对人台带着走的位移）最多移动到离最近那层布的一半，两层布相向而行也碰不到
 *      （Chen 2025「Offset Geometric Contact」的思路），于是每个子步结束时都没有穿插；
 *   4. 解缠：动作太猛时仍会漏进去几处，那里的接触暂停，改为沿交线缩短的方向慢慢退出来。每帧开头查一次。
 *
 * 拉伸、弯曲约束按互不共用顶点分组（clothTopology.ts），组内并行、组间依次。一帧的全部子步一次提交，算完读回位置与速度。
 * step 等这一帧算完；stream 提交这一帧后只等上一帧，显卡不必空等 CPU 准备下一帧。
 * 坐标为人体空间（米）。
 */
export class ClothSolver {
  readonly count: number;
  /** 当前位置与速度（step 完成后更新） */
  readonly positions: Float32Array;
  readonly velocity: Float32Array;
  /** 有一帧在途时，按上一帧末的速度推算它结束时的位置，见 start */
  private readonly ahead: Float32Array;
  private flight: Flight | null = null;
  /** 用完的读回缓冲。连续提交时两帧交替使用 */
  private readonly spare: GPUBuffer[] = [];
  /** 各点另受的加速度（风，Wind.ts），每次 step 之前写入 */
  readonly push: Float32Array;
  /** 各点接触的人台部位掩码（与 positions 同时更新），0 表示没有接触 */
  readonly touched: Float64Array;
  private readonly field: BodyField;
  /** 自碰撞时两层布之间保持的距离（米）：由面料的 layerGap 给出，默认各占一个布料厚度；不超过网格边长的一半，再大平整的布会被相邻的格子撑开 */
  readonly selfDistance: number;
  /**
   * 人台给布让出的地方。缝正好夹得下两层布，各自离开缝壁 thickness，彼此相距 selfDistance；
   * 贴地处每层布在地上对折成两层，上下两面各离人台、地面 thickness
   */
  readonly room: ClothRoom;

  private fabric: Fabric;
  private readonly leash: Float32Array;
  private readonly grounded: boolean;
  private readonly limbs: number;
  /** 上一帧末凳面的高度 */
  private stool = 0;
  private readonly edges: Edges;
  private readonly hinges: Hinges;
  private readonly faceCount: number;
  private readonly collarStart: number;

  /** 本帧的锚点，每次 step 之前写入 */
  readonly anchors: Anchors;
  private releaseStep = 0;
  private readonly backstop: Float32Array;
  private readonly inverseMass: Float32Array;
  /** 写给显卡、从显卡读回的每点 4 个数的数据 */
  private readonly staging: Float32Array<ArrayBuffer>;

  private readonly device: GPUDevice;
  private readonly owned: GPUBuffer[] = [];
  private readonly buffers: ReturnType<ClothSolver['createBuffers']>;
  private readonly passes: ReturnType<ClothSolver['createPasses']>;

  constructor(
    private readonly gpu: ClothGpu,
    input: ClothInput,
  ) {
    const { positions, index, fabric, leash, grounded, limbs, layers = 1, backstop } = input;
    this.device = gpu.device;
    this.collarStart = input.collarStart;
    this.count = positions.length / 3;
    this.positions = positions.slice();
    this.velocity = new Float32Array(positions.length);
    this.ahead = new Float32Array(positions.length);
    this.push = new Float32Array(positions.length);
    const empty = () => new Float32Array(positions.length);
    this.anchors = { position: empty(), normal: empty(), slide: empty(), carried: empty() };
    this.staging = new Float32Array(this.count * 4);
    this.backstop = backstop;
    this.fabric = fabric;
    this.leash = leash;
    this.grounded = grounded;
    this.limbs = limbs;
    const { edges, hinges } = clothTopology(input, input.positions, input.collarStart, fabric);
    this.edges = edges;
    this.hinges = hinges;
    this.faceCount = index.length / 3;
    const meanEdge = edges.length.reduce((sum, l) => sum + l, 0) / edges.length.length;
    this.selfDistance = Math.min(fabric.layerGap ?? 2 * fabric.thickness, MESH_SHARE * meanEdge);
    this.touched = new Float64Array(this.count);
    this.room = {
      wrapped: input.wrapped,
      crevice: this.selfDistance / 2 + fabric.thickness,
      underfoot: 2 * fabric.thickness + (2 * layers - 1) * this.selfDistance,
    };
    this.field = new BodyField(input.figure, this.room);
    this.inverseMass = vertexInverseMass(input, fabric.density, input.collarStart);
    this.buffers = this.createBuffers(index, input.overlap, input.open);
    this.passes = this.createPasses(input);
  }

  /** 每子步两层布各自移动半个间距，仍能在接触前找到彼此。 */
  contactTravel(duration: number): number {
    return 0.5 * this.selfDistance * duration / SUBSTEP;
  }

  /** 当前的布形，可以交给同样裁片、面料的另一次穿衣，见 adopt */
  get standing(): Standing {
    return { positions: this.positions.slice(), releaseStep: this.releaseStep };
  }

  /** 从已经站好的布形开始，速度为零 */
  adopt({ positions, releaseStep }: Standing, stool: number): void {
    this.positions.set(positions);
    this.releaseStep = releaseStep;
    this.reset(stool);
  }

  /** 重新铺布时沿用裁片、质量和约束，清掉旧姿势的速度和接触。 */
  reset(stool: number, dressed = false): void {
    this.discard();
    // 存档里的门襟已经解开，不重复施加穿衣时拨开门襟的力。
    if (dressed) this.releaseStep = RELEASE_STEPS;
    this.stool = stool;
    this.velocity.fill(0);
    this.touched.fill(0);
    const { device: { queue }, buffers, staging } = this;
    staging.fill(0);
    queue.writeBuffer(buffers.velocity, 0, staging);
    this.packPositions(staging);
    queue.writeBuffer(buffers.x, 0, staging);
    queue.writeBuffer(buffers.previous, 0, staging);
  }

  /** 从现有布面起步，以给定的提布初速度预解到释放时刻。腰头等固定点始终跟着人台。 */
  async lift(body: BodyShape, duration: number, acceleration: Vector3): Promise<void> {
    const { velocity, staging } = this;
    this.push.fill(0);
    staging.fill(0);
    for (let i = 0; i < this.count; i++) {
      for (let k = 0; k < 3; k++) staging[4 * i + k] = velocity[3 * i + k];
    }
    this.device.queue.writeBuffer(this.buffers.velocity, 0, staging);
    // 布内张力和接触可能使布面提前回落。重力抛升每批检查一次质心，
    // 停止上升就结束预解并清零速度。无重力的提布按指定时长完成。
    const gravityLift = acceleration.lengthSq() > 0;
    const steps = Math.round(duration / SUBSTEP);
    for (let i = 0; i < steps; i += MAX_SUBSTEPS) {
      // 每次查找接触会写回带动量。人台在整个提布过程中不动。
      this.anchors.carried.fill(0);
      await this.step(Math.min(MAX_SUBSTEPS, steps - i) * SUBSTEP, acceleration, body, 'lift');
      if (gravityLift && this.falling(acceleration)) break;
    }
    this.reset(body.pose.stool);
  }

  /** 总动量在重力方向的投影。按质量加权，避免密缝和里片的布点数主导放手时机。 */
  private falling(gravity: Vector3): boolean {
    const { velocity, inverseMass } = this;
    let momentum = 0;
    for (let i = 0; i < inverseMass.length; i++) {
      if (inverseMass[i] === 0) continue;
      const v = 3 * i;
      momentum += (velocity[v] * gravity.x + velocity[v + 1] * gravity.y + velocity[v + 2] * gravity.z) / inverseMass[i];
    }
    return momentum >= 0;
  }

  private packPositions(out: Float32Array): void {
    for (let i = 0; i < this.count; i++) {
      for (let k = 0; k < 3; k++) out[i * 4 + k] = this.positions[i * 3 + k];
      out[i * 4 + 3] = this.inverseMass[i];
    }
  }

  /** 布面按边长计算拉伸的均方根，受压起褶的部分不能抵消拉伸。
   * 自由边另量总伸长，避免裙摆的张力被整张布平均掉。 */
  private overstretched(limit: number): boolean {
    const { positions: x, edges: { pairs, length, opposite } } = this;
    let excess = 0, rest = 0, borderLength = 0, borderStretch = 0;
    for (let i = 0; i < length.length; i++) {
      const a = 3 * pairs[2 * i], b = 3 * pairs[2 * i + 1];
      const distance = Math.hypot(x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2]);
      const stretch = Math.max(0, distance - length[i]);
      if (opposite[2 * i + 1] === NO_VERTEX && this.inverseMass[pairs[2 * i]] > 0) {
        borderLength += length[i];
        borderStretch += stretch;
      }
      excess += stretch ** 2;
      rest += length[i] ** 2;
    }
    return excess > limit ** 2 * rest || borderStretch > limit * borderLength;
  }

  /** 张力已降低时，布面仍可能在整体回弹。用均方根速度估计下一批子步内的位移。 */
  private stillMoving(dt: number): boolean {
    let sum = 0;
    for (const v of this.velocity) sum += v * v;
    return sum * dt ** 2 > this.count * this.fabric.thickness ** 2;
  }

  /** 铺开时的几何变形不应带入实际运动。在固定人台上无外力地释放预拉伸，保留自碰撞和折痕。 */
  async relax(body: BodyShape, limit: number): Promise<void> {
    const unloaded = new Vector3();
    this.push.fill(0);
    this.reset(body.pose.stool);
    const dt = MAX_SUBSTEPS * SUBSTEP;
    let elapsed = 0;
    while (elapsed < RELAX_LIMIT && (this.stillMoving(dt) || this.overstretched(limit))) {
      this.anchors.carried.fill(0);
      await this.land(this.submit(dt, unloaded, body, { taut: true }));
      elapsed += dt;
    }
    if (elapsed > 0) this.reset(body.pose.stool);
  }

  /** 推进 dt 秒，完成后 positions 为新的位置。gravity：人体空间中的重力加速度；body：本帧姿态下的人台 */
  async step(dt: number, gravity: Vector3, body: BodyShape, grip?: Float32Array<ArrayBuffer> | 'lift'): Promise<void> {
    await this.finish();
    await this.land(this.submit(dt, gravity, body, { grip }));
  }

  /**
   * 提交这一帧，等到上一帧算完即返回：positions 是上一帧末的布形，返回值是它对应的人台姿态。
   * 之前没有在途的帧时布形不变，返回 null。
   */
  async stream(dt: number, gravity: Vector3, body: BodyShape): Promise<TorsoFrames | null> {
    const last = this.flight;
    const next = this.submit(dt, gravity, body);
    if (last) await this.land(last);
    // 等待期间重置过布形，这一帧已经作废
    if (next !== this.flight) return null;
    const { ahead, positions, velocity } = this;
    for (let i = 0; i < ahead.length; i++) ahead[i] = positions[i] + velocity[i] * next.duration;
    return last && last.pose;
  }

  /** 换面料的软硬、折痕，从下一帧起生效。它们只进每帧的参数（params），布形、速度和接触照旧 */
  tune({ rigidity, sharpness }: Fabric): void {
    this.fabric = { ...this.fabric, rigidity, sharpness };
  }

  /** 采用在途的一帧，之后 positions 是最新的布形，返回它对应的人台姿态。没有在途的帧时返回 null */
  async finish(): Promise<TorsoFrames | null> {
    const { flight } = this;
    if (flight) await this.land(flight);
    return flight && flight.pose;
  }

  /** 下一帧开始时各点的位置，供 CPU 准备它的人台接触、牵引和风。有一帧在途时是推算的，显卡上的布从实际位置接着算 */
  get start(): Float32Array {
    return this.flight ? this.ahead : this.positions;
  }

  /** taut：布绷着，从静止弹回 */
  private submit(dt: number, gravity: Vector3, body: BodyShape,
    { grip, taut = false }: { grip?: Float32Array<ArrayBuffer> | 'lift'; taut?: boolean } = {}): Flight {
    const substeps = Math.round(stepDuration(dt) / SUBSTEP);
    const duration = substeps * SUBSTEP;
    const gripSpeed = grip ? GRIP_SPEED : 0;
    const rise = body.pose.stool - this.stool;
    // 有腿的人台、凳面还会顶着布走，见 bodyContact.wgsl 的 lead
    const lead = this.grounded && (rise !== 0 || !body.stationary);
    const drift = body.drift;
    const { own, led } = this.pace(duration, drift, lead ? Math.max(body.strayed(drift), Math.abs(rise)) : 0);
    const loose = Math.max(gripSpeed, own) * SUBSTEP, together = led * SUBSTEP;
    const most = grip || taut ? TAUT_TRAVEL : MAX_TRAVEL;
    const interval = MathUtils.clamp(Math.floor(most / (loose + together)), 1, substeps);
    const travel = Math.min(loose * interval + CONTACT_SLACK, most);
    this.upload(substeps, interval, travel, together * interval, drift, gravity, body, gripSpeed * duration);
    if (grip && grip !== 'lift') this.device.queue.writeBuffer(this.buffers.grip, 0, grip);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const drop = grip || body.pose.board || lead ? Infinity : this.dropBound(substeps, interval, travel);
    const follow = !Number.isFinite(drop) || (this.grounded && this.nearFloor(drop + (this.flight?.drop ?? 0)));
    this.findBody(pass);
    this.encode(pass, substeps, interval, follow, body.pose.board, grip && grip !== 'lift' ? 'grab' : grip);
    pass.end();
    return this.collect(encoder, duration, body, drop);
  }

  /** 布形由 reset 给定时，不推进模拟，只求它与人台的接触 */
  async locate(body: BodyShape): Promise<void> {
    this.field.move(body, 0);
    this.device.queue.writeBuffer(this.buffers.body, 0, this.field.data);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.findBody(pass);
    pass.end();
    await this.land(this.collect(encoder, 0, body));
  }

  private findBody(pass: GPUComputePassEncoder): void {
    const { pipeline, group } = this.passes.findBody;
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(this.count / WORKGROUP));
  }

  /** 提交，读回位置、速度与接触 */
  private collect(encoder: GPUCommandEncoder, duration: number, body: BodyShape, drop = 0): Flight {
    const { x, velocity, touched } = this.buffers;
    const readback = this.spare.pop() ?? this.createReadback();
    encoder.copyBufferToBuffer(x, 0, readback, 0, x.size);
    encoder.copyBufferToBuffer(velocity, 0, readback, x.size, velocity.size);
    encoder.copyBufferToBuffer(touched, 0, readback, x.size + velocity.size, touched.size);
    this.device.queue.submit([encoder.finish()]);
    const mapped = readback.mapAsync(GPUMapMode.READ);
    // 换衣服、丢失设备会中断映射。还有人等它时由 land 抛出，没人等的不算未处理的错误。
    mapped.catch(() => {});
    return this.flight = { drop, readback, mapped, duration, pose: copyFrames(body.pose, createFrames(body.pose.figure)) };
  }

  /** 等一帧算完，写入 positions、velocity 与 touched */
  private async land(flight: Flight): Promise<void> {
    const { readback, mapped } = flight;
    await mapped;
    const data = readback.getMappedRange();
    const values = new Float32Array(data, 0, this.count * 8);
    for (let i = 0; i < this.count; i++) {
      for (let k = 0; k < 3; k++) {
        this.positions[i * 3 + k] = values[i * 4 + k];
        this.velocity[i * 3 + k] = values[(this.count + i) * 4 + k];
      }
    }
    const touched = new Uint32Array(data, values.byteLength);
    for (let i = 0; i < this.count; i++) this.touched[i] = fromWords(touched[2 * i], touched[2 * i + 1]);
    this.release(readback);
    if (this.flight === flight) this.flight = null;
  }

  /** 布形另有来源时作废在途的一帧。显卡上随后写入的位置排在它之后，不受影响 */
  private discard(): void {
    const { flight } = this;
    this.flight = null;
    if (flight) flight.mapped.then(() => this.release(flight.readback), () => {});
  }

  private release(readback: GPUBuffer): void {
    readback.unmap();
    this.spare.push(readback);
  }

  /** 换下这件衣服时释放显存 */
  dispose(): void {
    for (const buffer of this.owned) buffer.destroy();
  }

  /**
   * 人台静止时，lead 只会投影或衰减牵引。followTogether 用加权平均减去各点牵引，
   * 修正量至多是最大牵引的两倍。逐对取整前连半个定点单位都不到时，传递任意次仍为零。
   * 保留原始牵引供其余约束使用。无法排除传递时返回 Infinity，照常求解。
   */
  private dropBound(substeps: number, interval: number, travel: number): number {
    const { carried } = this.anchors;
    // 为单精度投影、加权和取整保留舍入余量。
    const limit = (1 - Math.sqrt(2 ** -23)) * substeps / (4 * DISPLACEMENT_SCALE);
    for (let o = 0; o < carried.length; o += 3) {
      if (carried[o] ** 2 + carried[o + 1] ** 2 + carried[o + 2] ** 2 >= limit * limit) return Infinity;
    }
    // applyPushes 把自由点限制在每段查找的预测行程加半份余量内，另一半覆盖上述微小牵引。
    return Math.ceil(substeps / interval) * (travel + CONTACT_SLACK);
  }

  /** 按最后读回的位置计入在途帧的行程。固定点由锚点定位，另查高度。 */
  private nearFloor(reach: number): boolean {
    const { positions, anchors: { position } } = this;
    for (let y = 1; y < positions.length; y += 3) {
      if (positions[y] <= reach || position[y] <= reach) return true;
    }
    return false;
  }

  /** 一帧的全部计算 */
  private encode(pass: GPUComputePassEncoder, substeps: number, interval: number, follow: boolean, seated: boolean, drive: 'grab' | 'lift' | undefined): void {
    const { passes, count, faceCount, edges } = this;
    // 同一约束各颜色组只换绑定，流水线保持不变。
    let active: GPUComputePipeline | undefined;
    const run = ({ pipeline, group }: BoundKernel, size: number, width = WORKGROUP) => {
      if (active !== pipeline) {
        pass.setPipeline(pipeline);
        active = pipeline;
      }
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(size / width));
    };
    const sweep = (groups: { kernel: BoundKernel; count: number; width?: number }[]) =>
      groups.forEach(({ kernel, count, width }) => run(kernel, count, width));
    const grabbed = drive === 'grab';
    const woven = typeof this.fabric.stretch !== 'number';
    // 抓取约束与布面约束交替求解，每次抓取后都让布传递张力。手不能覆盖最后的抗拉结果。
    const stretchWithGrip = (groups: typeof passes.stretchBackward) => {
      if (grabbed) run(passes.holdFabric, 1);
      sweep(groups);
    };
    const buildGrid = (enroll: BoundKernel, size: number) => {
      run(passes.clearGrid, GRID_TABLE);
      run(enroll, size);
      run(passes.allocateGrid, GRID_TABLE);
      run(passes.packGrid, size);
    };
    const edgeCount = edges.length.length;
    for (let s = 0; s < substeps; s++) {
      if (drive === 'grab') run(passes.pullFabric, 1);
      // 跳过共同位移时仍要清掉上一子步留下的 led.w（布点静止标记）。
      else if (!drive && (s === 0 || !this.grounded || !follow)) run(passes.followAnchors, count);
      if (s % interval === 0) {
        // 预测抓取带动的布层时先沿经纬传递张力。查找与后续接触沿用同一段预测。
        if (drive) {
          run(passes.followDrag, count);
          sweep(passes.transport);
        }
        if (s === 0) run(passes.clearCrossings, count);
        buildGrid(passes.gridVertices, count);
        run(passes.findCrowded, SEARCH_LANES * count);
        buildGrid(passes.gridFaces, faceCount);
        // 接触守住时不会有新的穿插，漏进去的也要许多帧才退得出来，不必每次查找都把所有边和三角形求交一遍
        if (s === 0) run(passes.findCrossings, SEARCH_LANES * edgeCount);
        run(passes.findFaceContacts, SEARCH_LANES * count);
        buildGrid(passes.gridEdges, edgeCount);
        run(passes.findEdgeContacts, SEARCH_LANES * edgeCount);
        run(passes.limitCounts, 1);
      }
      run(passes.integrate[s], count);
      if (passes.release && this.releaseStep < RELEASE_STEPS) {
        run(passes.release.kernels[s], passes.release.count);
        this.releaseStep++;
      }
      sweep(passes.stretchFirst);
      sweep(passes.bends);
      // 经向比纬向容易压缩时，固定的分组顺序会让纵向相邻边一松一紧，正反各解一份取平均。
      if (passes.mirror) run(passes.mirror.fork, count);
      sweep(passes.stretchBackward);
      if (passes.mirror) {
        sweep(passes.mirror.stretch);
        run(passes.mirror.merge, count);
      }
      // 机织单元靠双向迭代传递经纬张力。沿边解算的面料只在抓取时补这一轮。
      if (grabbed || woven) {
        stretchWithGrip(passes.stretchForward);
        stretchWithGrip(passes.stretchBackward);
      }
      // 机织单元允许剪切，不能用三角形斜边限制它的形变。
      if (grabbed && !woven) stretchWithGrip(passes.limitStretch);
      if (passes.buttons) run(passes.buttons.kernel, passes.buttons.count);
      run(passes.constrain[s], count);
      // 在逐点推离人台之后：手臂四周各点的切平面朝旁边散开，放在前面会被它们拉回去
      for (const solid of [passes.limbs, seated && passes.board]) {
        for (let k = 0; solid && k < FACE_PASSES; k++) {
          run(k === 0 ? solid.push[s] : solid.repeat[s], faceCount);
          run(solid.apply, count);
        }
      }
      // 放在最后：推离人台时，挤在腋下、肘窝里的布会被推到一起，先分开再推又会挤穿
      run(passes.measureStart, CONTACT_LANES * count);
      const iterations = this.grounded ? (s === 0 ? TOGETHER_FIRST : TOGETHER) : SLEEVE_PASSES;
      for (let k = 0; follow && k < iterations; k++) {
        run(passes.followTogether, CONTACT_LANES * count);
        run(passes.applyTogether[s], count);
      }
      run(passes.boundMoves, CONTACT_LANES * count);
      run(passes.untangle, count);
      for (let k = 0; k < PUSHES; k++) {
        run(passes.pushApart, CONTACT_LANES * count);
        run(passes.applyPushes[s], count);
      }
      if (drive) {
        run(passes.sweepDrag, count);
        run(passes.limitDrag, count);
      }
      run(passes.updateVelocity, count);
      run(passes.dampContacts, CONTACT_LANES * count);
      run(passes.applyDamping, count);
      sweep(passes.internalDamping);
    }
  }

  /** 写入这一帧的参数、锚点与人台的姿态 */
  private upload(substeps: number, interval: number, travel: number, spread: number, drift: Vector3, gravity: Vector3, body: BodyShape, reach: number): void {
    const { buffers, staging, anchors } = this;
    const { stool, board } = body.pose;
    const { queue } = this.device;
    const pack = (buffer: GPUBuffer, xyz: Float32Array, w?: Float32Array, divisor = 1) => {
      for (let i = 0; i < this.count; i++) {
        for (let k = 0; k < 3; k++) staging[i * 4 + k] = xyz[i * 3 + k] / divisor;
        staging[i * 4 + 3] = w ? w[i] : 0;
      }
      queue.writeBuffer(buffer, 0, staging);
    };
    pack(buffers.anchor, anchors.position, this.backstop);
    pack(buffers.anchorNormal, anchors.normal, this.leash);
    pack(buffers.slide, anchors.slide);
    pack(buffers.push, this.push);
    pack(buffers.carried, anchors.carried, undefined, substeps);
    this.field.move(body, reach);
    queue.writeBuffer(buffers.body, 0, this.field.data);
    if (this.limbs) queue.writeBuffer(buffers.limbs, 0, body.sweptLimbs());
    queue.writeBuffer(buffers.params, 0, this.params(substeps, interval, travel, spread, drift, gravity, stool, board));
    this.stool = stool;
  }

  /** 与 common.wgsl 的 Params 逐项对应 */
  private params(substeps: number, interval: number, travel: number, spread: number, drift: Vector3, gravity: Vector3, stool: number, board: boolean): ArrayBuffer {
    const h2 = SUBSTEP * SUBSTEP;
    const { fabric, selfDistance } = this;
    // 取布此刻的样子：拉长了的边按原长分格子会漏找，从那里穿过去
    const longest = longestEdge(this.start, this.edges.pairs);
    const { sharpness } = fabric;
    // 两点各自走 travel、被带着走 spread 以内，相对的移动至多两倍
    const reach = selfDistance + CONTACT_SLACK + 2 * (travel + spread);
    const data = new ArrayBuffer(UNIFORM_STRIDE);
    const floats = [
      ...gravity,
      SUBSTEP,
      Math.max(0, 1 - fabric.damping * SUBSTEP),
      typeof fabric.stretch === 'number' ? fabric.stretch / h2 : 0,
      COMPRESSION / h2,
      1 / (bendingRigidity(fabric) * h2),
      CREASE_ROUND * (CREASE_SHARP / CREASE_ROUND) ** sharpness,
      fabric.thickness,
      fabric.friction,
      this.grounded ? 0 : NO_FLOOR,
      INTERNAL_DAMPING,
      selfDistance,
      CONTACT_SLACK,
      RECOVERY,
      UNTANGLE,
      longest,
      interval,
      travel,
      // 格子边长不小于两个图元可能碰到时中心的最大距离：三角形的中心离顶点不超过最长边的 2/3，边的中心离端点 1/2
      Math.hypot(reach, longest / Math.SQRT2),
      Math.max(reach + (2 / 3) * longest, (7 / 6) * longest),
      reach + longest,
    ];
    new Float32Array(data).set(floats);
    new Uint32Array(data, floats.length * 4).set([this.count, this.faceCount, this.edges.length.length, this.collarStart]);
    new Float32Array(data).set([
      substeps, board ? BOARD.z : STOOL.z, STOOL.radius, STOOL.round, this.stool, stool,
      PLACKET_GAP, COMPRESSED_GAP, SHANK_LENGTH, this.releaseStep, RELEASE_STEPS, RELEASE_FORCE,
      BOARD.width / 2, BOARD.height / 2, BOARD.depth / 2, board ? BOARD.round : 0,
      GRIP_SPEED * SUBSTEP, this.room.underfoot, fabric.warpCompression ?? 1, sharpness,
      drift.x / substeps, drift.y / substeps, drift.z / substeps,
    ], floats.length + 4);
    return data;
  }

  /**
   * 布点最快走多快（米 / 秒）：布自己相对带着它走的人台的 own，人台带着走的 led。都不算整个人台一起移动的 drift：
   * 布和人台一起挪，层与层之间没有靠近，不必为此多找几遍接触。pushed 为人台顶着布走的距离
   */
  private pace(duration: number, drift: Vector3, pushed: number): { own: number; led: number } {
    const { velocity: v, anchors: { carried } } = this;
    let own = 0, led = pushed;
    for (let o = 0; o < v.length; o += 3) {
      const x = carried[o], y = carried[o + 1], z = carried[o + 2];
      own = Math.max(own, Math.hypot(v[o] - x / duration, v[o + 1] - y / duration, v[o + 2] - z / duration));
      led = Math.max(led, Math.hypot(x - drift.x, y - drift.y, z - drift.z));
    }
    return { own, led: led / duration };
  }

  private buffer(data: ArrayBufferView<ArrayBuffer> | number, usage = GPUBufferUsage.STORAGE): GPUBuffer {
    const size = typeof data === 'number' ? data : data.byteLength;
    const buffer = this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (typeof data !== 'number') this.device.queue.writeBuffer(buffer, 0, data);
    this.owned.push(buffer);
    return buffer;
  }

  private createReadback(): GPUBuffer {
    const readback = this.device.createBuffer({ size: this.buffers.x.size + this.buffers.velocity.size + this.buffers.touched.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.owned.push(readback);
    return readback;
  }

  private createBuffers(index: Uint32Array, overlap: Uint32Array, open: ReadonlySet<number>) {
    const { count, faceCount, edges, hinges, positions, inverseMass } = this;
    const edgeCount = edges.length.length;
    const x = new Float32Array(count * 4), faces = new Uint32Array(faceCount * 4), edgeRest = new Float32Array(edgeCount * 4);
    this.packPositions(x);
    for (let t = 0; t < faceCount; t++) faces.set(index.subarray(t * 3, t * 3 + 3), t * 4);
    for (let e = 0; e < edgeCount; e++) edgeRest.set([edges.length[e], inverseMass[edges.pairs[e * 2]], inverseMass[edges.pairs[e * 2 + 1]], edges.stiffness[e]], e * 4);
    const restPosition = x.slice();
    for (let i = 0; i < count; i++) restPosition[i * 4 + 3] = 1;
    for (let e = 0; e < edgeCount; e++) {
      const a = edges.pairs[e * 2], b = edges.pairs[e * 2 + 1];
      const longer = edges.length[e] / Math.hypot(...[0, 1, 2].map((k) => positions[a * 3 + k] - positions[b * 3 + k]));
      for (const v of [a, b]) restPosition[v * 4 + 3] = Math.max(restPosition[v * 4 + 3], longer);
    }
    for (const v of overlap) restPosition[v * 4 + 3] = 0;
    // 未穿过扣眼的扣面留在两片布之间，参与层间接触。
    for (const v of open) restPosition[v * 4 + 3] = -(BUTTON_THICKNESS + SHANK_LENGTH);
    // 长款百褶裙落地时多层堆叠，接触对数随布片网格增长。
    const capacity = this.grounded ? Math.max(MIN_CONTACTS, 36 * count) : MIN_CONTACTS;
    const perVertex = count * 16;
    return {
      params: this.buffer(UNIFORM_STRIDE, GPUBufferUsage.UNIFORM),
      x: this.buffer(x),
      restPosition: this.buffer(restPosition),
      previous: this.buffer(x),
      velocity: this.buffer(perVertex),
      mirrored: this.buffer(perVertex),
      anchor: this.buffer(perVertex),
      anchorNormal: this.buffer(perVertex),
      slide: this.buffer(perVertex),
      carried: this.buffer(perVertex),
      push: this.buffer(perVertex),
      grip: this.buffer((GRIP_HEADER_FLOATS + 2 * count) * Float32Array.BYTES_PER_ELEMENT),
      led: this.buffer(perVertex),
      moves: this.buffer(perVertex * 2),
      searched: this.buffer(perVertex),
      plane: this.buffer(2 * perVertex),
      sweep: this.buffer(2 * perVertex),
      body: this.buffer(this.field.data.byteLength),
      touched: this.buffer(count * 8),
      faces: this.buffer(faces),
      edges: this.buffer(edges.pairs as Uint32Array<ArrayBuffer>),
      opposite: this.buffer(edges.opposite as Uint32Array<ArrayBuffer>),
      edgeRest: this.buffer(edgeRest),
      hinges: this.buffer(hinges.vertices as Uint32Array<ArrayBuffer>),
      hingeWeight: this.buffer(hinges.weight as Float32Array<ArrayBuffer>),
      grid: this.buffer(gridBytes(Math.max(count, faceCount, edgeCount))),
      balls: this.buffer(Math.max(faceCount, edgeCount) * 16),
      flags: this.buffer(count * 4),
      separationAtStart: this.buffer(capacity * 4),
      gapAtStart: this.buffer(capacity * 16),
      contacts: this.buffer(capacity * 16),
      touching: this.buffer(capacity * 16),
      // 长裙在地面堆叠时可同时有数千处边面相交，按边数预留，求解只遍历实际记录。
      crossings: this.buffer(Math.max(MIN_CROSSINGS, edgeCount) * 8),
      counts: this.buffer(8),
      limbs: this.buffer(Math.max(this.limbs, 1) * 64),
      affected: this.buffer(count * Uint32Array.BYTES_PER_ELEMENT),
      sum: this.buffer(perVertex),
      bound: this.buffer(new Uint32Array(count).fill(0xffffffff)),
    };
  }

  private createPasses(input: ClothInput) {
    const { fasteners: all, open, fabric } = input;
    const { buffers, edges, hinges } = this;
    const bind = (name: KernelName, extra = {}) => this.gpu.bind(name, { ...buffers, ...extra });
    /** 每次派发占一个对齐的 uniform 段 */
    const uniforms = (values: number[][]) => {
      const data = new Uint32Array((values.length * UNIFORM_STRIDE) / 4);
      values.forEach((v, i) => data.set(v, (i * UNIFORM_STRIDE) / 4));
      const buffer = this.buffer(data, GPUBufferUsage.UNIFORM);
      return values.map((_, i): GPUBufferBinding => ({ buffer, offset: i * UNIFORM_STRIDE, size: UNIFORM_STRIDE }));
    };
    const edgeRanges = uniforms(edges.groups.map(({ start, count }) => [start, count]));
    const substeps = uniforms(Array.from({ length: MAX_SUBSTEPS }, (_, s) => [s + 1]));
    const repeats = uniforms(Array.from({ length: MAX_SUBSTEPS }, (_, s) => [s + 1, 1]));
    const solidPasses = (name: 'pushLimbs' | 'pushBoard') => ({
      push: substeps.map((substep) => bind(name, { substep })),
      repeat: repeats.map((substep) => bind(name, { substep })),
      apply: bind('applyFaces'),
    });
    const perGroup = (name: KernelName, groups: Group[], ranges: GPUBufferBinding[], extra = {}) =>
      groups.map(({ count }, g) => ({ kernel: bind(name, { ...extra, range: ranges[g] }), count }));
    // storageBarrier 只同步一个工作组。大组单独派发，连续的小组按原顺序逐组同步。
    const width = batchWidth(this.device);
    const grouped = (name: KernelName, groups: Group[], extra = {}, first = false) => {
      const batches: Group[][] = [];
      for (const group of groups) {
        const last = batches.at(-1);
        if (last && last.length < GROUPS_PER_BATCH && last[0].count <= width && group.count <= width) last.push(group);
        else batches.push([group]);
      }
      const ranges = uniforms(batches.map((batch) =>
        batch.flatMap(({ start, count }) => [start, count, Number(first), batch.length])));
      return batches.map((batch, i) => ({
        kernel: bind(name, { ...extra, ranges: ranges[i] }),
        count: Math.max(...batch.map((group) => group.count)),
        width,
      }));
    };
    const membrane = () => {
      if (typeof fabric.stretch === 'number') {
        const edgesPass = perGroup('solveStretch', edges.groups, edgeRanges, { value: buffers.x });
        return { first: edgesPass, repeat: edgesPass, backward: [...edgesPass].reverse() };
      }
      // 统一两种网格的受压能量。等边三角网格在双向等量压缩 ε 时，每条边由两面共用，
      // 单位面积储能为 √3 ε² / COMPRESSION。边约束正反各施力一次，机织布在子步内累计乘子，
      // 因此按两次独立投影的小变形近似折算单位面积的抗压柔度。
      const { groups, elements } = weaveElements(input, fabric.stretch, SUBSTEP, COMPRESSION / (2 * Math.sqrt(3)));
      const storage = { elements: this.buffer(elements) };
      return {
        first: grouped('solveWeave', groups, storage, true),
        repeat: grouped('solveWeave', groups, storage),
        // 反向遍历也要在分批前反转，保证批内顺序一致。
        backward: grouped('solveWeave', [...groups].reverse(), storage),
      };
    };
    const { first: stretchFirst, repeat: stretchForward, backward: stretchBackward } = membrane();
    const mirrored = { value: buffers.x, mirrored: buffers.mirrored };
    const mirror = typeof fabric.stretch === 'number' && (fabric.warpCompression ?? 1) !== 1 ? {
      fork: bind('forkStretch', mirrored),
      stretch: perGroup('solveStretch', edges.groups, edgeRanges, { value: buffers.mirrored }),
      merge: bind('mergeStretch', mirrored),
    } : null;
    const transport = perGroup('transport', edges.groups, edgeRanges, { value: buffers.led });
    // 每颗扣子独占两片门襟上各三行顶点，孔沿随外片转动。不把扣脚当成三角网格边。
    const fasteners = all.filter((f) => !open.has(f.button));
    let buttons: { kernel: BoundKernel; count: number } | null = null;
    if (fasteners.length) {
      const ids = new Uint32Array(fasteners.length * 20);
      const sizes = new Float32Array(ids.buffer);
      fasteners.forEach(({ eyeRows, buttonRows }, i) => {
        ids.set([...eyeRows, ...buttonRows].flatMap(({ center, minus, plus }) => [center, minus, plus]), 20 * i);
        sizes.set([SLOT_HALF, SLOT_RADIUS - SHANK_RADIUS], 20 * i + 18);
      });
      buttons = { kernel: bind('solveButtons', { closures: this.buffer(ids) }), count: fasteners.length };
    }
    let release = null;
    if (open.size) {
      const pulls = this.buffer(Uint32Array.from(all.filter((f) => open.has(f.button))
        .flatMap(({ center, button, eyeEdge, buttonEdge }) => [center, button, eyeEdge, buttonEdge])));
      release = { kernels: substeps.map((substep) => bind('releaseButtons', { pulls, substep })), count: open.size };
    }
    return {
      limbs: this.limbs > 0 && solidPasses('pushLimbs'),
      // 布的边比坐板的厚度短时只推顶点就够：不会有边横穿坐板
      board: this.grounded && edges.length.some((length) => length > BOARD.height) && solidPasses('pushBoard'),
      buttons,
      release,
      clearCrossings: bind('clearCrossings'),
      clearGrid: bind('clearGrid'),
      allocateGrid: bind('allocateGrid'),
      packGrid: bind('packGrid'),
      gridVertices: bind('gridVertices'),
      findCrowded: bind('findCrowded'),
      gridFaces: bind('gridFaces'),
      findCrossings: bind('findCrossings'),
      findFaceContacts: bind('findFaceContacts'),
      gridEdges: bind('gridEdges'),
      findEdgeContacts: bind('findEdgeContacts'),
      limitCounts: bind('limitCounts'),
      pullFabric: bind('pullFabric'),
      holdFabric: bind('holdFabric'),
      findBody: bind('findBody'),
      integrate: substeps.map((substep) => bind('integrate', { substep })),
      constrain: substeps.map((substep) => bind('constrain', { substep })),
      limitStretch: typeof fabric.stretch === 'number' ? perGroup('limitStretch', edges.groups, edgeRanges, { value: buffers.x }) : [],
      mirror,
      stretchFirst,
      stretchForward,
      stretchBackward,
      bends: grouped(fabric.bending === 'elastic' ? 'solveElasticBends' : 'solveBends', hinges.groups),
      internalDamping: grouped('dampInternal', edges.groups, { value: buffers.velocity }),
      followAnchors: bind('followAnchors'),
      followDrag: bind('followDrag'),
      transport: [...transport, ...transport.slice().reverse()],
      sweepDrag: bind('sweepDrag'),
      limitDrag: bind('limitDrag'),
      measureStart: bind('measureStart'),
      followTogether: bind('followTogether'),
      applyTogether: substeps.map((substep) => bind('applyTogether', { substep })),
      boundMoves: bind('boundMoves'),
      pushApart: bind('pushApart'),
      untangle: bind('untangle'),
      applyPushes: substeps.map((substep) => bind('applyPushes', { substep })),
      updateVelocity: bind('updateVelocity'),
      dampContacts: bind('dampContacts'),
      applyDamping: bind('applyDamping'),
    };
  }
}

/** 布面上最长的一条边（米） */
function longestEdge(x: Float32Array, pairs: Uint32Array): number {
  let longestSquared = 0;
  for (let e = 0; e < pairs.length; e += 2) {
    const a = pairs[e] * 3, b = pairs[e + 1] * 3;
    const dx = x[a] - x[b], dy = x[a + 1] - x[b + 1], dz = x[a + 2] - x[b + 2];
    longestSquared = Math.max(longestSquared, dx * dx + dy * dy + dz * dz);
  }
  return Math.sqrt(longestSquared);
}
