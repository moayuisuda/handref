import { Vector3 } from 'three';
import { wrappedLimbs } from './limbContact';
import { TORSO_AXIS_Z } from './charts';
import { BodyShape } from '../torso/bodyShape';
import { directlyClear } from '../torso/approach';
import { PELVIS, TORSO_JOINT_COUNT, copyFrames, createFrames, interpolateFrames, torsoForwardKinematics, type TorsoFrames } from '../torso/skeleton';
import { createTorsoPose, torsoPoseFromAngles } from '../torso/joints';
import { standInFront } from '../torso/stool';
import { SKIRT_STRETCH } from './skirtDrape';
import { poseArrays, readPose, type ClothShape, type ClothGrab } from './clothProtocol';
import type { ClothGpu } from './clothGpu';
import { CollarFit } from './CollarFit';
import { EasedShape } from './EasedShape';
import { FINISH, GRIP_SPEED, MOTION, stepDuration } from './clothTime';
import { GRIP_HEADER_FLOATS, type Standing } from './ClothSolver';
import { BeltFit } from './BeltFit';
import { Buttonholes } from './Buttonholes';
import { ClothSurface, type DenseCloth } from './ClothSurface';
import { FrontLap } from './FrontLap';
import type { Fabric } from './garments';
import type { GarmentMesh } from './pattern';
import { refineGarment, type Refinement } from './refineGarment';
import { AT_REST, FINISHED, NEARLY_AT_REST } from './RestDetector';
import { CALM, type WindState } from './Wind';
import { WornCloth } from './WornCloth';

/** 人台一帧内移动不超过这么多（米）算作不动：姿势的平滑过渡收尾时移动量指数衰减，不必等到零 */
const BODY_REST = 2e-5;
/**
 * 人台表面移动的最高速度（米 / 秒，按模拟的时间算）。再快的动作慢慢跟到位：布在一个子步里只来得及传递几毫米的位移，
 * 人台走得更快时衣服被硬扯过去，几层布会互相穿过。模拟跟不上画面时，一步里要走完几帧的动作，也在这里分开走
 */
const BODY_SPEED = 2;

/**
 * 一件衣服穿在人台上的布料模拟（在 Worker 中运行，见 cloth.worker.ts）：
 * 每帧给出人台的姿态与重力，推进模拟，得到显示用的曲面。布料静止且人台不动时停止模拟。
 * 动作、吹风、拖动都在粗网格上算；停稳后换到一分为四的细网格上，补上细褶再停住（GarmentMesh.refined）。
 * 显示的曲面本来就把粗网格细分一次，细网格的布点正好是那一层的顶点，所以换网格时显示的网格不变。
 * 坐标为人体空间（米）。
 */
export class ClothSimulation {
  /** 动作用的网格，包含里片和翻领中层 */
  private readonly motion: WornCloth;
  /** 收尾用的细网格，第一次用到时才做 */
  private finish: Finish | null = null;
  /** 正在算的是哪一张 */
  private worn: WornCloth;
  private readonly dense: () => Finish;
  /** 换网格前后显示的布形平滑过渡 */
  private readonly eased = new EasedShape();
  /** 显示用的人台形体，姿态为衣服当前形状对应的姿态：stream 时比 body 晚一帧 */
  private readonly shown: BodyShape;
  /** 显示用的曲面（每次 step 返回 true 后更新） */
  readonly surface: ClothSurface;
  readonly collar: CollarFit | null;
  readonly holes: Buttonholes | null;
  /** 系在外面的皮带，跟着 surface 走；不系为 null */
  readonly belt: BeltFit | null;
  /** 前片交叠的边，跟着 surface 走；缝门襟的为 null */
  readonly lap: FrontLap | null;
  /** 显示顶点到细分曲面顶点的对应关系（含门襟和扣眼，独立领面接在其后）。 */
  readonly source: Uint32Array;
  /** 手抓着的那块布：抓住时在哪里，手现在把它往哪里带 */
  private grip: { id: number; origin: Vector3; goal: Vector3; data: Float32Array<ArrayBuffer> } | null = null;
  /** 上一步有外力，风停或松手时仍需唤醒。 */
  private driven = false;
  /** 人台还要依次经过的姿态：模拟比画面慢，落后时沿着走过的路线跟上去 */
  private route: TorsoFrames[] = [];
  /** 这一步人台的姿态（受 BODY_SPEED 限制，可能还没到给出的姿态） */
  private readonly next: TorsoFrames;

  constructor(
    gpu: ClothGpu,
    readonly garment: GarmentMesh,
    private fabric: Fabric,
    unbuttoned = 0,
  ) {
    const { bind } = garment;
    this.collar = garment.fasteners.length && garment.collar
      ? new CollarFit(garment.collar, garment.standTop, garment.positions, garment.cell) : null;
    const lined = garment.lined ? { ...garment, ...garment.lined } : garment;
    const sewn = this.collar ? this.collar.sew(lined, new BodyShape(garment.figure).setPose(bind)) : lined;
    // 缓存的纸样始终保留全部纽扣和扣眼。每次穿衣仅选择本次解除约束的钉扣点。
    const open = new Set(sewn.fasteners.filter((_, i) => unbuttoned & (1 << i)).map((f) => f.button));
    // 解开最上方的扣子后，领座前端也要能离开脖子。只保留后颈中缝处的支撑，不改缓存的纸样。
    const openNeck = (unbuttoned & 1) !== 0;
    const { positions, cell } = sewn;
    const pinned = openNeck
      ? sewn.pinned.map((fixed, i) => fixed && positions[3 * i + 2] < TORSO_AXIS_Z && Math.abs(positions[3 * i]) <= cell ? 1 : 0)
      : sewn.pinned;
    const mesh = { ...sewn, pinned };
    const shared = { fabric, open, wrapped: wrappedLimbs(bind, garment.positions, garment.index) };
    const collarStart = lined.positions.length / 3;
    const windward = garment.lined ? garment.index : mesh.index;
    this.motion = this.worn = new WornCloth(gpu, { ...shared, mesh, collarStart, windward, rest: garment.refined ? NEARLY_AT_REST : AT_REST, tempo: { ...MOTION, iterations: mesh.iterations ?? MOTION.iterations } });
    this.dense = () => {
      const refinement = refineGarment(mesh, new Set(garment.panel), collarStart);
      const cloth = new WornCloth(gpu, { ...shared, fabric: this.fabric, mesh: refinement.mesh, collarStart: refinement.collarStart, windward: refinement.mesh.index.subarray(0, 4 * windward.length), rest: FINISHED, tempo: FINISH });
      return { ...refinement, cloth, left: null, last: cloth.solver.positions.slice(), source: this.surface.corresponding(refinement.mesh.index) };
    };
    this.next = createFrames(garment.figure);
    this.shown = new BodyShape(garment.figure, this.motion.body.room).setPose(bind);
    this.surface = new ClothSurface(garment, fabric.thickness);
    // 皮带和搭襟在构造时需要按已经展开的布面绑定。
    this.surface.update(this.positions, this.shown, this.motion.solver.touched);
    this.holes = mesh.fasteners.length ? new Buttonholes(garment, this.surface, open) : null;
    this.belt = mesh.belt && new BeltFit(mesh.belt, this.surface);
    this.lap = mesh.lap && new FrontLap(mesh.lap, mesh, this.surface);
    const { vertex } = this.surface.cut;
    const trim = this.lap ?? this.holes;
    this.source = trim ? Uint32Array.from([...vertex, ...trim.source]) : vertex;
    this.updateTrims(this.positions);
  }

  /** coarse：粗网格各布点显示在哪里 */
  private updateTrims(coarse: Float32Array): void {
    this.collar?.update(coarse);
    this.lap?.update(this.surface);
    this.holes?.update();
  }

  /** 把命中点的重心权重沿细分和领面绑定传回求解顶点。褶子两侧空间上很近，不能按距离选点。 */
  private bindGrip({ id, vertices, weights }: ClothGrab) {
    const points = new Map<number, number>();
    vertices.forEach((v, i) => {
      const add = (vertex: number, w: number) => points.set(vertex, (points.get(vertex) ?? 0) + weights[i] * w);
      if (v < this.source.length) this.surface.influences(this.source[v], add);
      else this.collar!.influences(v - this.source.length, add);
    });
    // 缓冲头之后每项为顶点编号和权重，对应 motion.wgsl 的 Grip。
    const data = new Float32Array(GRIP_HEADER_FLOATS + 2 * points.size);
    const origin = new Vector3(), point = new Vector3();
    data[3] = points.size;
    let at = GRIP_HEADER_FLOATS;
    for (const [v, weight] of points) {
      origin.addScaledVector(point.fromArray(this.positions, 3 * v), weight);
      data[at++] = v;
      data[at++] = weight;
    }
    return { id, origin, goal: origin.clone(), data };
  }

  /** 手移到 grab，null 为松开。返回与上一帧相比有没有变化：抓着不动时布也会停稳，停稳了就不必再算 */
  private hold(grab: ClothGrab | null): boolean {
    const before = this.grip;
    if (!grab) {
      this.grip = null;
      return before !== null;
    }
    const grip = this.grip = before?.id === grab.id ? before : this.bindGrip(grab);
    const goal = grip.origin.clone().add(new Vector3().fromArray(grab.offset)), moved = grip !== before || !goal.equals(grip.goal);
    grip.goal.copy(goal).toArray(grip.data);
    return moved;
  }

  /** 正在算的求解网格 */
  get mesh(): GarmentMesh {
    return this.worn.mesh;
  }

  /** 正在算的网格的编号，存档凭它认出布形属于哪一张 */
  get pattern(): number {
    return this.worn.pattern;
  }

  /** 布料碰撞用的人台形体，姿态为最近提交的一帧的姿态 */
  get body(): BodyShape {
    return this.worn.body;
  }

  /** 正在算的网格各布点的当前位置（与 mesh.positions 同样排列） */
  get positions(): Float32Array {
    return this.worn.solver.positions;
  }

  /** 正在算的网格上的数据，取出粗网格各布点的那些 */
  private coarse(data: Float32Array): Float32Array {
    return this.worn === this.motion ? data : this.finish!.lower(data);
  }

  private get solver() {
    return this.worn.solver;
  }

  private get rest() {
    return this.worn.rest;
  }

  /** 细网格，第一次用到时做好 */
  private get finer(): Finish {
    return this.finish ??= this.dense();
  }

  /** 刚站好时取出，留给下次穿同一件（prepareStanding） */
  get standing(): Standing {
    return this.motion.solver.standing;
  }

  /** 衣服当前形状对应的人台姿态 */
  get pose(): TorsoFrames {
    return this.shown.pose;
  }

  /**
   * 从裁片的绑定姿势走到站立，只在换衣时解算一次。切预设时直接还原这件衣服的站姿。
   * worn：同样的裁片、面料和扣子上次站好的布形，给出时不必再走一遍
   */
  async prepareStanding(gravity: Vector3, worn?: Standing): Promise<(seat?: TorsoFrames) => void> {
    const { motion } = this;
    const { figure, stand, dressing, skirt } = motion.mesh;
    const standing = torsoForwardKinematics(torsoPoseFromAngles(stand, createTorsoPose()), createFrames(figure));
    if (worn) {
      motion.solver.adopt(worn, standing.stool);
      motion.pull(standing);
      await motion.solver.locate(motion.body);
    } else {
      for (const angles of dressing) {
        const next = torsoForwardKinematics(torsoPoseFromAngles(angles, createTorsoPose()), createFrames(figure));
        this.head(next);
        do {
          await this.advance(gravity, 1 / 60, CALM, null);
        } while (this.body.travelTo(next) > BODY_REST);
      }
    }
    const stood = this.standing;
    const restart = (seat?: TorsoFrames) => {
      this.worn = motion;
      motion.solver.adopt(stood, standing.stool);
      if (!seat) {
        this.resetPose(standing);
        // stream 的第一帧还没有新结果，显示的就是这份站姿。不更新会把上一个动作的衣服套在站立的人台上
        return this.updateSurface();
      }
      // 平移整套站姿，保留站立时的褶子，避免凳子从裙子内部穿入。
      const start = copyFrames(standing, createFrames(figure));
      const forward = standInFront(start, seat);
      for (let o = 2; o < this.positions.length; o += 3) this.positions[o] += forward;
      skirt?.gather(start, this.positions);
      this.resetPose(start);
      this.solver.reset(start.stool);
    };
    // 穿衣过程不展示，站姿到位后才细分并更新配件。首次播放也清掉穿衣时产生的速度，与以后重放的起点完全一致。
    restart();
    return restart;
  }

  private resetPose(frames: TorsoFrames): void {
    this.route.length = 0;
    this.grip = null;
    this.driven = false;
    this.eased.settle();
    this.rest.wake();
    this.worn.place(frames);
    this.shown.setPose(frames);
  }

  /** 从正在穿的布形提起再放手，清除旧风速和拖动，保留每个点在身体周围的位置。 */
  async redrape(gravity: Vector3): Promise<void> {
    await this.solver.finish();
    this.coarsen();
    const { mesh: { skirt, pinned, bind }, solver, body: { pose } } = this;
    this.resetPose(pose);
    this.worn.pull(pose);
    const { velocity } = solver;
    velocity.fill(0);
    if (skirt) {
      // 坐姿也从当前布形提起，臀下布料能否滑出由接触和摩擦决定。
      const duration = skirt.lift(bind, pose, this.positions, pinned, velocity, GRIP_SPEED);
      await solver.lift(this.body, duration, new Vector3());
    } else {
      // 袖管和裤管套在四肢上，沿重力反向提起，最多预解到自由抛升的最高点。
      if (!gravity.lengthSq()) throw new Error('提起衣物需要重力方向');
      const up = gravity.clone().normalize().multiplyScalar(-GRIP_SPEED);
      for (let i = 0; i < pinned.length; i++) if (!pinned[i]) up.toArray(velocity, i * 3);
      await solver.lift(this.body, GRIP_SPEED / gravity.length(), gravity);
    }
  }

  /** 换版时新网格无法沿用旧布形，按当前姿势从纸样展开。 */
  async drape(frames: TorsoFrames): Promise<void> {
    this.worn = this.motion;
    const { mesh, solver } = this;
    if (!mesh.skirt) throw new Error('只有裙装能从腰头直接铺开');
    this.resetPose(frames);
    solver.positions.set(mesh.positions);
    mesh.skirt.place(mesh.bind, this.body, solver.positions, mesh.pinned, mesh.cell);
    // 重铺瞬间人台已在目标位置，清掉切姿势产生的骨骼位移。
    this.worn.pull(frames);
    await solver.relax(this.body, SKIRT_STRETCH);
  }

  snapshot(): ClothShape {
    return { pattern: this.pattern, particles: this.positions.slice(), pose: poseArrays(this.pose) };
  }

  /**
   * 直接恢复求解网格，重建接触、细分曲面和辅料。粗、细网格的布形都认得，不给编号时按布点数区分。
   * settled：布形已经停稳，首次受力前保持不动；面料与存下布形时不同则为 false，从它开始接着模拟
   */
  async restore({ pattern, particles, pose }: Omit<ClothShape, 'pattern'> & { pattern?: number }, settled = true): Promise<boolean> {
    const finite = (data: Float32Array, length: number) =>
      data instanceof Float32Array && data.length === length && data.every(Number.isFinite);
    const fits = (cloth: WornCloth) => (pattern === undefined || pattern === cloth.pattern) && finite(particles, cloth.solver.positions.length);
    const worn = fits(this.motion) ? this.motion : this.garment.refined && fits(this.finer.cloth) ? this.finer.cloth : null;
    if (!worn || !finite(pose?.q, 4 * TORSO_JOINT_COUNT) || !finite(pose.p, 3 * TORSO_JOINT_COUNT) || !Number.isFinite(pose.stool)) return false;
    this.worn = worn;
    if (this.finish) this.finish.left = null;
    if (worn !== this.motion) this.finer.last = particles.slice();
    const frames = readPose(pose, createFrames(worn.mesh.figure));
    this.resetPose(frames);
    worn.lay(particles, frames);
    worn.pull(frames);
    await worn.solver.locate(worn.body);
    this.updateSurface();
    this.rest.asleep = settled;
    return true;
  }

  /** 换到细网格上收尾，布形与姿态不变 */
  private refine(): void {
    const { finer, positions, body } = this;
    finer.left = positions.slice();
    finer.last = finer.lift(positions);
    finer.cloth.lay(finer.last, body.pose);
    this.eased.convert(finer.lift);
    this.worn = finer.cloth;
    this.rest.wake();
  }

  /** 回到粗网格，接着动。从收尾之前的布形开始，它肯定没有穿插；布形是还原来的时，取细网格上原有的那些点 */
  private coarsen(): void {
    const { motion, finish, worn } = this;
    if (worn === motion) return;
    const before = finish!.lower(worn.solver.positions);
    motion.lay(finish!.left ?? before, worn.body.pose);
    this.eased.convert(finish!.lower);
    this.eased.depart(before, motion.solver.positions);
    this.worn = motion;
    this.rest.wake();
  }

  /** 要动了就回到粗网格，停稳了就换到细网格（还原来的布形没有模拟过，不算）。返回有没有换。换之前采用在途的一帧 */
  private async changeMesh(wind: WindState, grab: ClothGrab | null): Promise<boolean> {
    const { worn, motion, rest, body: { pose } } = this;
    const goal = this.route.at(-1) ?? pose;
    const still = !this.driven && !this.grip && !wind.speed && !grab && this.body.travelTo(goal) <= BODY_REST && Math.abs(goal.stool - pose.stool) <= BODY_REST;
    const ready = worn === motion ? this.garment.refined && still && rest.asleep && rest.awake > 0 : !still;
    if (!ready) return false;
    await this.solver.finish();
    if (worn === motion) this.refine();
    else this.coarsen();
    return true;
  }

  /** 换面料的软硬、折痕：从现在的布形接着模拟，只有褶子随之变化 */
  tune(fabric: Fabric): void {
    this.fabric = fabric;
    this.coarsen();
    for (const cloth of [this.motion, this.finish?.cloth]) cloth?.solver.tune(fabric);
    this.rest.wake();
  }

  /** 人台接着要到的姿态。目标不动时每帧都会收到同一个，不重复记：走不直的路要逐个检查（prepare），越积越多会越走越慢 */
  head(frames: TorsoFrames): void {
    const last = this.route.at(-1);
    if (last && this.body.travelTo(frames, last) <= BODY_REST && Math.abs(frames.stool - last.stool) <= BODY_REST) return;
    this.route.push(copyFrames(frames, createFrames(frames.figure)));
  }

  /**
   * 推进 dt 秒，人台沿 head 给出的姿态走（这一步实际到的姿态见 pose）。gravity：人体空间中的重力加速度；wind：吹着的风。
   * 返回显示是否有变化：布料已静止、人台不动、没有风时不模拟，返回 false
   */
  async step(gravity: Vector3, dt: number, wind: WindState = CALM, grab: ClothGrab | null = null): Promise<boolean> {
    await this.solver.finish();
    await this.changeMesh(wind, grab);
    if (!await this.advance(gravity, dt, wind, grab) && !this.eased.easing) return false;
    this.show(this.body.pose);
    return true;
  }

  /**
   * 与 step 相同，但不等这一帧算完，显示的是上一帧的布形：显卡算这一帧时 CPU 同时细分上一帧，吞吐量高得多。
   * 拖动要跟手，仍用 step。停下后再调用一次才显示最后一帧
   */
  async stream(gravity: Vector3, dt: number, wind: WindState = CALM): Promise<boolean> {
    // 刚换的网格上还没有在途的帧，这一帧等它算完
    if (await this.changeMesh(wind, null)) return this.step(gravity, dt, wind);
    const moving = this.prepare(dt, wind, null);
    const landed = !moving ? await this.solver.finish() : await this.solver.stream(dt, gravity, this.body);
    if (landed) this.observe(stepDuration(dt));
    else if (moving || !this.eased.easing) return moving;
    this.show(landed ?? this.body.pose);
    return true;
  }

  /** 推进一帧并等它算完 */
  private async advance(gravity: Vector3, dt: number, wind: WindState, grab: ClothGrab | null): Promise<boolean> {
    if (!this.prepare(dt, wind, grab)) return false;
    await this.solver.step(dt, gravity, this.body, this.grip?.data);
    this.observe(stepDuration(dt));
    return true;
  }

  /** 新算完一帧：看它停没停稳。细网格上的移动不直接显示，由显示的布形慢慢跟过去 */
  private observe(duration: number): void {
    const { rest, positions, finish, worn, eased } = this;
    rest.observe(positions, duration);
    if (worn !== finish?.cloth) return;
    eased.depart(finish.last, positions);
    finish.last.set(positions);
  }

  /** 人台走到这一帧的姿态，求出它对布的牵引、风与抓取。布料已静止、不必模拟时返回 false */
  private prepare(dt: number, wind: WindState, grab: ClothGrab | null): boolean {
    const { body, next, route } = this;
    // 能直接过去的就不必绕：跳到路线上最远的、途中手臂碰不到身体的姿态。都过不去时走最近的一个
    let ahead = route.length - 1;
    while (ahead > 0 && !directlyClear(body.pose, route[ahead])) ahead--;
    route.splice(0, ahead);
    // 已经到了的不再停留，走向后面的；最后一个留着，人台停在那里
    while (route.length > 1 && body.travelTo(route[0]) <= BODY_REST) route.shift();
    const frames = route[0];
    const travel = body.travelTo(frames);
    const driven = this.hold(grab) || wind.speed > 0;
    if (travel > BODY_REST || Math.abs(frames.stool - body.pose.stool) > BODY_REST || driven || this.driven) this.rest.wake();
    this.driven = driven;
    if (this.rest.asleep) return false;
    const duration = stepDuration(dt), speed = this.mesh.moveSpeed ?? BODY_SPEED;
    const limit = next.figure.grounded ? Math.min(speed * duration, this.solver.contactTravel(duration)) : speed * duration;
    interpolateFrames(body.pose, frames, Math.min(limit / travel, 1), next);
    // 脚离开凳面投影时，可用高度会突增。限制凳面与骨盆相互靠近的速度，下降时先给腿让路。
    next.stool = Math.max(0, Math.min(next.stool, body.pose.stool + limit + next.p[PELVIS].y - body.pose.p[PELVIS].y));
    this.worn.pull(next);
    this.worn.blow(wind, duration, this.mesh.skirt && next.p[PELVIS].z > next.figure.rest[PELVIS].z ? next : null);
    return true;
  }

  /** 按布形对应的人台姿态更新显示的曲面 */
  private show(pose: TorsoFrames): void {
    this.shown.setPose(pose);
    this.updateSurface();
  }

  private updateSurface(): void {
    const { solver: { touched }, finish } = this;
    const positions = this.eased.next(this.positions), coarse = this.coarse(positions);
    const dense = this.worn === this.motion ? null : { positions, touched, source: finish!.source } satisfies DenseCloth;
    this.surface.update(coarse, this.shown, touched, dense);
    this.belt?.update(this.surface.positions);
    this.updateTrims(coarse);
  }

  dispose(): void {
    for (const cloth of [this.motion, this.finish?.cloth]) cloth?.solver.dispose();
  }
}

/** 收尾用的细网格 */
interface Finish extends Refinement {
  cloth: WornCloth;
  /** 换过来之前粗网格的布形；布形是还原来的时为 null */
  left: Float32Array | null;
  /** 上一帧各布点的位置 */
  last: Float32Array;
  /** 显示曲面细分一次的各顶点对应哪个布点 */
  source: Uint32Array;
}
