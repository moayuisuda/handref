import { BUTTON_THICKNESS, PLACKET_GAP, SHANK_LENGTH, SLOT_HALF, SLOT_RADIUS, SHANK_RADIUS } from './placket';
import { MathUtils, Vector3 } from 'three';
import type { BodyShape, ClothRoom } from '../torso/bodyShape';
import type { Figure } from '../torso/figures';
import { fromWords, type PartSet } from '../torso/partSet';
import { copyFrames, createFrames, type TorsoFrames } from '../torso/skeleton';
import { BOARD, STOOL } from '../torso/stool';
import { BodyField } from './BodyField';
import { GRID_TABLE, gridBytes, SEARCH_LANES, type BoundKernel, type ClothGpu, type KernelName } from './clothGpu';
import { NO_VERTEX, clothTopology, membraneElements, pinRiders, vertexInverseMass, type ClothPattern, type Edges, type Hinges } from './clothTopology';
import { bendingRigidity, type Fabric } from './garments';
import { NeuralOptimizer } from './nedo/NeuralOptimizer';
import { GRIP_SPEED, MOTION, maxSubsteps, stepDuration, type Tempo } from './clothTime';

/** 重铺预解的模拟时间上限（秒）。布被腿和地面夹紧时，局部张力可能一直无法释放。 */
const RELAX_LIMIT = 1;
/** 穿衣时把已解开的两襟拨向各自一侧。只施加一次短暂的力（牛），松手后完全自由。 */
const RELEASE_STEPS = Math.round(0.4 * MOTION.rate);
const RELEASE_FORCE = 0.045;
/** motion.wgsl 的 Grip 在顶点列表前存指针的位置、点数，以及各子步里手的位置和拉力。 */
export const GRIP_HEADER_FLOATS = 12;
/** 自碰撞的间距不超过网格边长的这一比例，见 selfDistance */
const MESH_SHARE = 0.45;
/**
 * 找接触时额外留的余量（米）：约束互相推挤、加速的位移不体现在预计的移动里。
 * 到下次查找之前，各点偏离预计要走的一段不超过它的一半
 */
const CONTACT_SLACK = 0.003;
/**
 * 布移动这么远（米）就重新找一遍可能碰到的布，最快每子步一遍；再快的布在两遍之间也只走这么远。
 * 查找的范围随它变大：范围大了，平整的布上相邻的格子也都算进来，接触成倍增加，反而更慢，还会超过接触缓冲容量
 */
const MAX_TRAVEL = 0.007;
/** 扣子拉紧时的刚度（牛 / 米） */
const BUTTON = 400;
/** 固定点带着布走时，前面的布让开，传过几层 */
const WAY_PASSES = 3;
/** 已经穿插的布，每子步沿交线缩短的方向移动这么多（米） */
const UNTANGLE = 3e-4;
/**
 * 接触缓冲按每个布点这么多对分配。多层堆叠又动得快时最多，百褶裙铺开回弹的一刻每点约 40 对。
 * 装不下的会随线程的先后任意丢掉几对：布从那里穿过去，每次运行的结果也不一样
 */
const CONTACTS_PER_VERTEX = 80;
/** 穿插缓冲的基础容量 */
const MIN_CROSSINGS = 1 << 12;

/**
 * 折痕锐度为 0、为 1 时的屈服角（弧度，相邻两个三角形之间），之间按对数过渡。
 * 下限要大于衣身绕过身体的自然弧度（网格边长 / 躯干半径，约 0.1），否则平顺的衣身也会折成一块块碎面
 */
const CREASE_ROUND = 0.8;
const CREASE_SHARP = 0.12;

/**
 * 布的内阻尼：相邻两点相对运动的阻力，以「两点的等效质量 / 子步长」为单位。纱线之间的摩擦很快吃掉布面自身的抖动，整块布一起的摆动不受影响；
 * 没有它，互相拉扯的地方（腋下挤在一起的布、绷紧的缝线）产生的速度无处消耗，布像被风吹着一样一直抖；
 * 太小时，蹲下后落地的裙摆一折起来就堆在脚边，来不及向四周铺开
 */
const INTERNAL_DAMPING = 0.5;
/**
 * 纱线之间的干摩擦（米/秒²，重力的一成）。真布靠它停住：剩下的力推不动时就不再动。
 * 只有随速度变小的阻尼时，长裙站好两秒后仍以每秒一到三厘米的速度漂，怎么都停不稳
 */
const YARN_FRICTION = 1;

/** 没有地面时地面的高度（米）：低到碰不到 */
const NO_FLOOR = -1e3;

/** 各着色器的工作组大小 */
const WORKGROUP = 64;
/** uniform 缓冲中各段的起点要对齐到 256 字节 */
const UNIFORM_STRIDE = 256;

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
  /** 这一帧末人台的姿态 */
  pose: TorsoFrames;
  readback: GPUBuffer;
  /** 读回缓冲已映射。只表示数据到了，写进 positions 要等 land 按提交的次序进行 */
  mapped: Promise<void>;
  duration: number;
}

export interface ClothInput extends ClothPattern {
  figure: Figure;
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
  tempo: Tempo;
  /** 布分开包住的肢体（limbContact.ts） */
  wrapped: PartSet;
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
 * 布料模拟：隐式积分，由神经优化器 NeDO（nedo/）代替牛顿法求每个子步的极小点，在显卡上运行（着色器见 shaders/）。
 * 每子步求 ½ m |x − goal|² / h² + 下面各种能量之和的极小点，goal 为只受重力、风时到达的位置：
 *   - 拉伸（membrane.wgsl）：每个三角形按裁片上的形状求伸长，经、纬、剪切各有刚度；
 *     受压时阻力很小（Fabric.compression），布向面外拱起成褶子；
 *   - 弯曲（bend.wgsl）：相邻两个三角形的二面角趋向展平（离散薄壳，Grinspun 2003）：布是平的，衣服的立体全靠裁剪与缝合，
 *     版型曲面上衣身与袖筒交接处的折角不是布本身的形状，保留下来会在胸前留一道横棱。
 *     刚度取面料的抗弯刚度、按网格尺寸换算，与网格疏密无关；挺括的面料褶子大而少、面与面之间是平整的大块。
 *     折角超过屈服角之后弯矩不增反降（浆过的布、纸折出一道棱之后就顺着那道棱弯）：弯折集中到少数几条边上，面与面之间保持平整。
 *     面料的 sharpness 越大，屈服角越小、屈服之前越硬，折痕越锐；为 0 时屈服角大到碰不到，弯折均匀散开成圆弧；
 *     熨出的折痕（百褶、裤线）趋向的不是展平，而是熨好的角度；
 *   - 自碰撞（contactSolve.wgsl）：近于 selfDistance 的两层布互相推开，相对滑动时有摩擦；
 *   - 扣子（button.wgsl）。
 * 网络只看梯度和上一次迭代，给出下一次的位移；下面这些限制是硬性的，每次迭代之后投影回去（motion.wgsl）：
 *   - 人台（bodyContact.wgsl）、地面与凳子：保持布料厚度的距离，接触处有库仑摩擦；
 *   - 固定点（领座）跟随人台，各点与锚点的距离不超过 leash（长程约束，防止大幅动作后衣服脱落）；
 *   - 后挡：各点沿锚点法线的反方向最多移动 backstop，不会陷进人台太深。碰撞只沿最近的表面推出去，
 *     被夹住、越过手臂中线的点会从另一侧出来，手臂就从袖子里露出来；后挡总是把它推回原来的一侧。
 *
 * 布面不穿过自己：两块三角形网格要互相穿过，必定先有一个点穿过一个三角形，或一条边穿过另一条边，只要这两种接触都守住，布就不会穿插。
 *   1. 查找（contactFind.wgsl）：布每移动 MAX_TRAVEL 就找出接下来可能碰到的点面对、边边对；
 *   2. 截断：每次迭代的位移不越过每一对之间的分界面（Divide and Truncate），于是每一步都没有穿插；
 *   3. 解缠：动作太猛时仍会漏进去几处，那里的接触暂停，改为沿交线缩短的方向慢慢退出来。每帧开头查一次。
 *
 * 一帧的全部子步一次提交，算完读回位置与速度。step 等这一帧算完；stream 提交这一帧后只等上一帧，显卡不必空等 CPU 准备下一帧。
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
  private readonly tethers: Float32Array<ArrayBuffer>;

  private readonly device: GPUDevice;
  private readonly owned: GPUBuffer[] = [];
  private readonly optimizer: NeuralOptimizer;
  private readonly tempo: Tempo;
  /** 子步长（秒） */
  private readonly h: number;
  private readonly buffers: ReturnType<ClothSolver['createBuffers']>;
  private readonly passes: ReturnType<ClothSolver['createPasses']>;

  constructor(
    private readonly gpu: ClothGpu,
    input: ClothInput,
  ) {
    const { positions, index, fabric, leash, grounded, limbs, wrapped, layers = 1, backstop } = input;
    this.device = gpu.device;
    this.tempo = input.tempo;
    this.h = 1 / input.tempo.rate;
    this.collarStart = input.collarStart;
    this.count = positions.length / 3;
    this.positions = positions.slice();
    this.velocity = new Float32Array(positions.length);
    this.ahead = new Float32Array(positions.length);
    this.push = new Float32Array(positions.length);
    const empty = () => new Float32Array(positions.length);
    this.anchors = { position: empty(), normal: empty(), slide: empty(), carried: empty() };
    this.staging = new Float32Array(this.count * 4);
    this.tethers = new Float32Array(this.count * 16);
    this.backstop = backstop;
    this.fabric = fabric;
    this.leash = leash;
    this.grounded = grounded;
    this.limbs = limbs;
    const { edges, hinges } = clothTopology(input, input.positions, input.collarStart);
    this.edges = edges;
    this.hinges = hinges;
    this.faceCount = index.length / 3;
    const meanEdge = edges.length.reduce((sum, l) => sum + l, 0) / edges.length.length;
    this.selfDistance = Math.min(fabric.layerGap ?? 2 * fabric.thickness, MESH_SHARE * meanEdge);
    this.touched = new Float64Array(this.count);
    this.room = {
      crevice: this.selfDistance / 2 + fabric.thickness,
      underfoot: 2 * fabric.thickness + (2 * layers - 1) * this.selfDistance,
      wrapped,
    };
    this.field = new BodyField(input.figure, this.room);
    this.inverseMass = vertexInverseMass(input, fabric.density, input.collarStart);
    const free = this.inverseMass.reduce((n, w) => n + Number(w > 0), 0);
    this.optimizer = new NeuralOptimizer(gpu, this.count, edges.pairs, free, CONTACT_SLACK / 2);
    this.buffers = this.createBuffers(input);
    this.passes = this.createPasses(input);
  }

  /** 人台每子步带着布走一个间距以内，查找接触的范围（MAX_TRAVEL）仍盖得住。 */
  contactTravel(duration: number): number {
    return this.selfDistance * duration / this.h;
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
    this.optimizer.reset();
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
    // 布内张力和接触可能使布面提前回落。重力抛升每批检查一次质心，停止上升就结束预解。无重力的提布按指定时长完成。
    const gravityLift = acceleration.lengthSq() > 0;
    const steps = Math.round(duration / this.h), batch = maxSubsteps(this.tempo);
    for (let i = 0; i < steps; i += batch) {
      // 每次查找接触会写回带动量。人台在整个提布过程中不动。
      this.anchors.carried.fill(0);
      await this.step(Math.min(batch, steps - i) * this.h, acceleration, body, 'lift');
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
    const dt = maxSubsteps(this.tempo) * this.h;
    let elapsed = 0;
    while (elapsed < RELAX_LIMIT && (this.stillMoving(dt) || this.overstretched(limit))) {
      this.anchors.carried.fill(0);
      await this.step(dt, unloaded, body);
      elapsed += dt;
    }
    if (elapsed > 0) this.reset(body.pose.stool);
  }

  /** 推进 dt 秒，完成后 positions 为新的位置。gravity：人体空间中的重力加速度；body：本帧姿态下的人台 */
  async step(dt: number, gravity: Vector3, body: BodyShape, grip?: Float32Array<ArrayBuffer> | 'lift'): Promise<void> {
    await this.finish();
    await this.land(this.submit(dt, gravity, body, grip));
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

  private submit(dt: number, gravity: Vector3, body: BodyShape, grip?: Float32Array<ArrayBuffer> | 'lift'): Flight {
    const duration = stepDuration(dt, this.tempo), substeps = Math.round(duration / this.h);
    const gripSpeed = grip ? GRIP_SPEED : 0;
    const rise = body.pose.stool - this.stool;
    // 有腿的人台、凳面还会顶着布走，见 bodyContact.wgsl 的 lead
    const lead = this.grounded && (rise !== 0 || !body.stationary);
    const drift = body.drift;
    const { own, led } = this.pace(duration, drift, lead ? Math.max(body.strayed(drift), Math.abs(rise)) : 0);
    const loose = Math.max(gripSpeed, own) * this.h, together = led * this.h;
    const interval = MathUtils.clamp(Math.floor(MAX_TRAVEL / (loose + together)), 1, substeps);
    const travel = Math.min(loose * interval + CONTACT_SLACK, MAX_TRAVEL);
    // 整个人台一起移动时布层之间没有靠近，不必多找几遍；但夹住的点会落在后面，查找的范围要算上
    const spread = (together + drift.length() / substeps) * interval;
    // 提起衣服时整片布一起走，纱线之间不搓动
    this.upload(substeps, interval, travel, spread, gravity, body, gripSpeed * duration, grip === 'lift' ? 0 : YARN_FRICTION);
    if (grip && grip !== 'lift') this.device.queue.writeBuffer(this.buffers.grip, 0, grip);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.findBody(pass);
    this.encode(pass, substeps, interval, body.pose.board, !!grip && grip !== 'lift', !body.stationary);
    pass.end();
    return this.collect(encoder, duration, body);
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
  private collect(encoder: GPUCommandEncoder, duration: number, body: BodyShape): Flight {
    const { x, velocity, touched } = this.buffers;
    const readback = this.spare.pop() ?? this.createReadback();
    encoder.copyBufferToBuffer(x, 0, readback, 0, x.size);
    encoder.copyBufferToBuffer(velocity, 0, readback, x.size, velocity.size);
    encoder.copyBufferToBuffer(touched, 0, readback, x.size + velocity.size, touched.size);
    this.device.queue.submit([encoder.finish()]);
    const mapped = readback.mapAsync(GPUMapMode.READ);
    // 换衣服、丢失设备会中断映射。还有人等它时由 land 抛出，没人等的不算未处理的错误。
    mapped.catch(() => {});
    return this.flight = { readback, mapped, duration, pose: copyFrames(body.pose, createFrames(body.pose.figure)) };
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
    this.optimizer.dispose();
    for (const buffer of this.owned) buffer.destroy();
  }

  /** 一帧的全部计算 */
  private encode(pass: GPUComputePassEncoder, substeps: number, interval: number, seated: boolean, grabbed: boolean, carrying: boolean): void {
    const { passes, count, faceCount, edges, hinges, optimizer } = this;
    // 连着用同一个程序时只换绑定
    let active: GPUComputePipeline | undefined;
    const dispatch = ({ pipeline, group }: BoundKernel, groups: number) => {
      if (active !== pipeline) {
        pass.setPipeline(pipeline);
        active = pipeline;
      }
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(groups);
    };
    const run = (kernel: BoundKernel, size: number) => dispatch(kernel, Math.ceil(size / WORKGROUP));
    const buildGrid = (enroll: BoundKernel, size: number) => {
      run(passes.clearGrid, GRID_TABLE);
      run(enroll, size);
      run(passes.allocateGrid, GRID_TABLE);
      run(passes.packGrid, size);
    };
    const edgeCount = edges.length.length;
    /** 从现在的位置走向 candidate：先满足硬性限制，碰到别的布就沿它滑动，最后截断到不穿过为止 */
    const move = (s: number, commit: BoundKernel) => {
      run(passes.slideAlong, count);
      run(passes.applyDetour[s], count);
      run(passes.truncate, count);
      run(commit, count);
    };
    for (let s = 0; s < substeps; s++) {
      if (grabbed) run(passes.aimGrip, 1);
      if (s % interval === 0) {
        if (s === 0) run(passes.clearCrossings, count);
        buildGrid(passes.gridVertices, count);
        run(passes.findCrowded, count);
        buildGrid(passes.gridFaces, faceCount);
        // 接触守住时不会有新的穿插，漏进去的也要许多帧才退得出来，不必每次查找都把所有边和三角形求交一遍
        if (s === 0) run(passes.findCrossings, SEARCH_LANES * edgeCount);
        run(passes.findFaceContacts, SEARCH_LANES * count);
        buildGrid(passes.gridEdges, edgeCount);
        run(passes.findEdgeContacts, SEARCH_LANES * edgeCount);
        run(passes.limitCounts, 1);
      }
      run(passes.predict, count);
      if (passes.release && this.releaseStep < RELEASE_STEPS) {
        run(passes.release.kernels[s], passes.release.count);
        this.releaseStep++;
      }
      if (carrying) {
        run(passes.ride[s], count);
        for (let k = 0; k < WAY_PASSES; k++) {
          run(passes.makeWay, count);
          run(passes.giveWay, count);
        }
        for (let k = 0; k < WAY_PASSES; k++) {
          run(passes.holdBack, count);
          run(passes.shortenRide, count);
        }
        run(passes.commitRide, count);
      }
      run(passes.proposeStart, count);
      run(passes.constrainStart[s], count);
      move(s, passes.commitStart);
      for (let k = 0; k < this.tempo.iterations; k++) {
        if (grabbed) run(passes.holdFabric, 1);
        run(passes.deform, faceCount + hinges.vertices.length / 4);
        if (passes.buttons) run(passes.buttons.kernel, passes.buttons.count);
        if (passes.pressAround) run(passes.pressAround[s], faceCount);
        else run(passes.pressContacts, count);
        run(passes.untangle, count);
        if (seated && passes.board) run(passes.board[s], faceCount);
        run(passes.gatherGradient[s], count);
        optimizer.encode(dispatch);
        run(passes.propose[s], count);
        move(s, passes.commit);
      }
      run(passes.updateVelocity, count);
    }
  }

  /** 写入这一帧的参数、锚点与人台的姿态 */
  private upload(substeps: number, interval: number, travel: number, spread: number, gravity: Vector3, body: BodyShape, reach: number, yarnFriction: number): void {
    const { buffers, staging, tethers, anchors } = this;
    const { stool, board } = body.pose;
    const { queue } = this.device;
    /** 每点 stride 个四维向量，写其中第 slot 个 */
    const pack = (out: Float32Array, stride: number, slot: number, xyz: Float32Array, w?: Float32Array, divisor = 1) => {
      for (let i = 0, o = 4 * slot; i < this.count; i++, o += 4 * stride) {
        for (let k = 0; k < 3; k++) out[o + k] = xyz[i * 3 + k] / divisor;
        out[o + 3] = w ? w[i] : 0;
      }
    };
    // 次序与 common.wgsl 的 Tether 一致
    pack(tethers, 4, 0, anchors.position, this.backstop);
    pack(tethers, 4, 1, anchors.normal, this.leash);
    pack(tethers, 4, 2, anchors.slide);
    pack(tethers, 4, 3, anchors.carried, undefined, substeps);
    queue.writeBuffer(buffers.tethers, 0, tethers);
    pack(staging, 1, 0, this.push);
    queue.writeBuffer(buffers.push, 0, staging);
    this.field.move(body, reach);
    queue.writeBuffer(buffers.body, 0, this.field.data);
    if (this.limbs) queue.writeBuffer(buffers.limbs, 0, body.sweptLimbs());
    queue.writeBuffer(buffers.params, 0, this.params(substeps, interval, travel, spread, gravity, yarnFriction, stool, board));
    this.stool = stool;
  }

  /** 与 common.wgsl 的 Params 逐项对应 */
  private params(substeps: number, interval: number, travel: number, spread: number, gravity: Vector3, yarnFriction: number, stool: number, board: boolean): ArrayBuffer {
    const { fabric, selfDistance } = this;
    // 取布此刻的样子：拉长了的边按原长分格子会漏找，从那里穿过去
    const longest = longestEdge(this.start, this.edges.pairs);
    const { sharpness } = fabric;
    // 两点各自走 travel、被带着走 spread 以内，相对的移动至多两倍
    const reach = selfDistance + CONTACT_SLACK + 2 * (travel + spread);
    const data = new ArrayBuffer(UNIFORM_STRIDE);
    const floats = [
      ...gravity,
      this.h,
      Math.max(0, 1 - fabric.damping * this.h),
      bendingRigidity(fabric),
      CREASE_ROUND * (CREASE_SHARP / CREASE_ROUND) ** sharpness,
      fabric.thickness,
      fabric.friction,
      this.grounded ? 0 : NO_FLOOR,
      INTERNAL_DAMPING,
      yarnFriction,
      selfDistance,
      CONTACT_SLACK,
      fabric.contact,
      BUTTON,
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
      PLACKET_GAP, SHANK_LENGTH, this.releaseStep, RELEASE_STEPS, RELEASE_FORCE,
      BOARD.width / 2, BOARD.height / 2, BOARD.depth / 2, board ? BOARD.round : 0,
      GRIP_SPEED * this.h, this.room.underfoot, Number(fabric.bending === 'elastic'), sharpness,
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

  private createBuffers({ index, overlap, open, ...pattern }: ClothInput) {
    const { count, faceCount, edges, hinges, positions, optimizer, fabric } = this;
    const edgeCount = edges.length.length;
    const x = new Float32Array(count * 4), faces = new Uint32Array(faceCount * 4);
    this.packPositions(x);
    for (let t = 0; t < faceCount; t++) faces.set(index.subarray(t * 3, t * 3 + 3), t * 4);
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
    const { stretch, compression, warpCompression = 1 } = fabric;
    const press = { weft: compression, warp: compression / warpCompression };
    const capacity = CONTACTS_PER_VERTEX * count;
    const perVertex = count * 16;
    return {
      ...optimizer.buffers,
      params: this.buffer(UNIFORM_STRIDE, GPUBufferUsage.UNIFORM),
      x: this.buffer(x),
      restPosition: this.buffer(restPosition),
      previous: this.buffer(x),
      velocity: this.buffer(perVertex),
      goal: this.buffer(perVertex),
      candidate: this.buffer(perVertex),
      force: this.buffer(count * 12),
      detour: this.buffer(perVertex),
      fraction: this.buffer(new Float32Array(count).fill(1)),
      tethers: this.buffer(perVertex * 4),
      push: this.buffer(perVertex),
      riders: this.buffer(pinRiders(edges, this.inverseMass)),
      grip: this.buffer((GRIP_HEADER_FLOATS + 2 * count) * Float32Array.BYTES_PER_ELEMENT),
      moves: this.buffer(perVertex * 2),
      searched: this.buffer(perVertex),
      bodies: this.buffer(perVertex * 4),
      body: this.buffer(this.field.data.byteLength),
      touched: this.buffer(count * 8),
      faces: this.buffer(faces),
      edges: this.buffer(edges.pairs as Uint32Array<ArrayBuffer>),
      opposite: this.buffer(edges.opposite as Uint32Array<ArrayBuffer>),
      elements: this.buffer(membraneElements({ index, overlap, ...pattern }, { ...stretch, press })),
      hinges: this.buffer(hinges.vertices as Uint32Array<ArrayBuffer>),
      hingeWeight: this.buffer(hinges.weight as Float32Array<ArrayBuffer>),
      grid: this.buffer(gridBytes(Math.max(count, faceCount, edgeCount))),
      balls: this.buffer(Math.max(faceCount, edgeCount) * 16),
      flags: this.buffer(count * 4),
      contacts: this.buffer(capacity * 16),
      // 长裙在地面堆叠时可同时有数千处边面相交，按边数预留，求解只遍历实际记录。
      crossings: this.buffer(Math.max(MIN_CROSSINGS, edgeCount) * 8),
      counts: this.buffer(8),
      limbs: this.buffer(Math.max(this.limbs, 1) * 64),
    };
  }

  private createPasses({ fasteners: all, open }: ClothInput) {
    const { buffers } = this;
    const bind = (name: KernelName, extra = {}) => this.gpu.bind(name, { ...buffers, ...extra });
    // 第几个子步（从 1 开始）
    const most = maxSubsteps(this.tempo);
    const numbers = new Uint32Array((most * UNIFORM_STRIDE) / 4);
    for (let s = 0; s < most; s++) numbers[(s * UNIFORM_STRIDE) / 4] = s + 1;
    const buffer = this.buffer(numbers, GPUBufferUsage.UNIFORM);
    const perSubstep = (name: KernelName, extra = {}) =>
      Array.from({ length: most }, (_, s) => bind(name, { ...extra, substep: { buffer, offset: s * UNIFORM_STRIDE, size: 16 } }));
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
      buttons = { kernel: bind('fastenButtons', { closures: this.buffer(ids) }), count: fasteners.length };
    }
    let release = null;
    if (open.size) {
      const pulls = this.buffer(Uint32Array.from(all.filter((f) => open.has(f.button))
        .flatMap(({ center, button, eyeEdge, buttonEdge }) => [center, button, eyeEdge, buttonEdge])));
      release = { kernels: perSubstep('releaseButtons', { pulls }), count: open.size };
    }
    return {
      board: this.grounded && this.edges.length.some((length: number) => length > BOARD.height) && perSubstep('pushBoard'),
      buttons,
      release,
      pressAround: this.limbs > 0 && perSubstep('pressAround'),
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
      findBody: bind('findBody'),
      aimGrip: bind('aimGrip'),
      holdFabric: bind('holdFabric'),
      predict: bind('predict'),
      deform: bind('deform'),
      pressContacts: bind('pressContacts'),
      untangle: bind('untangle'),
      gatherGradient: perSubstep('gatherGradient'),
      ride: perSubstep('ride'),
      proposeStart: bind('proposeStart'),
      propose: perSubstep('propose'),
      constrainStart: perSubstep('constrainStart'),
      makeWay: bind('makeWay'),
      giveWay: bind('giveWay'),
      holdBack: bind('holdBack'),
      shortenRide: bind('shortenRide'),
      commitRide: bind('commitRide'),
      slideAlong: bind('slideAlong'),
      applyDetour: perSubstep('applyDetour'),
      truncate: bind('truncate'),
      commitStart: bind('commitStart'),
      commit: bind('commit'),
      updateVelocity: bind('updateVelocity'),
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
