import { Vector3 } from 'three';
import { wrappedLimbs } from './limbContact';
import { TORSO_AXIS_Z } from './charts';
import { BodyShape, limbCones } from '../torso/bodyShape';
import { vertexNormals } from '../math/normals';
import { directlyClear } from '../torso/approach';
import { PELVIS, TORSO_JOINT_COUNT, TORSO_CHILD, copyFrames, createFrames, interpolateFrames, torsoForwardKinematics, type TorsoFrames } from '../torso/skeleton';
import { createTorsoPose, torsoPoseFromAngles } from '../torso/joints';
import { standInFront } from '../torso/stool';
import { SKIRT_STRETCH, smoothSkirt } from './skirtDrape';
import { LinearBlendSkin } from '../torso/skinning';
import { poseArrays, readPose, type ClothShape, type ClothGrab } from './clothProtocol';
import type { ClothGpu } from './clothGpu';
import { CollarFit } from './CollarFit';
import { GRIP_SPEED, stepDuration } from './clothTime';
import { ClothSolver, GRIP_HEADER_FLOATS, type Standing } from './ClothSolver';
import { BeltFit } from './BeltFit';
import { Buttonholes } from './Buttonholes';
import { ClothSurface } from './ClothSurface';
import { FrontLap } from './FrontLap';
import type { Fabric } from './garments';
import { patternId, type GarmentMesh } from './pattern';
import { RestDetector } from './RestDetector';
import { CALM, Wind, type WindState } from './Wind';

/**
 * 后挡允许布陷进人台的深度（米）：叉腰时手腕压着腰，夹在中间的衣身要让进去一些；
 * 小于手腕的半径（2.2cm），布越不过手臂的中线
 */
const BACKSTOP_DEPTH = 0.015;
/** 没有后挡的点（裙子）可以往里移动这么多（米）：比人台还大，等于不限 */
const NO_BACKSTOP = 10;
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
 * 坐标为人体空间（米）。
 */
export class ClothSimulation {
  private readonly solver: ClothSolver;
  /** 裁片网格的编号（patternId） */
  readonly pattern: number;
  /** 布料碰撞用的人台形体，姿态为最近提交的一帧的姿态 */
  readonly body: BodyShape;
  /** 显示用的人台形体，姿态为衣服当前形状对应的姿态：stream 时比 body 晚一帧 */
  private readonly shown: BodyShape;
  private readonly rest = new RestDetector();
  /** 显示用的曲面（每次 step 返回 true 后更新） */
  readonly surface: ClothSurface;
  readonly collar: CollarFit | null;
  /** 包含里片和翻领中层的完整求解网格。 */
  readonly mesh: GarmentMesh;
  private readonly bodice: Float32Array;
  readonly holes: Buttonholes | null;
  /** 系在外面的皮带，跟着 surface 走；不系为 null */
  readonly belt: BeltFit | null;
  /** 前片交叠的边，跟着 surface 走；缝门襟的为 null */
  readonly lap: FrontLap | null;
  /** 显示顶点到细分曲面顶点的对应关系（含门襟和扣眼，独立领面接在其后）。 */
  readonly source: Uint32Array;
  private grip: { id: number; origin: Vector3; data: Float32Array<ArrayBuffer> } | null = null;
  private readonly skin: LinearBlendSkin;
  private readonly wind: Wind;
  /** 上一步有外力，风停或松手时仍需唤醒。 */
  private driven = false;
  private readonly guards: Guards;
  /** 人台还要依次经过的姿态：模拟比画面慢，落后时沿着走过的路线跟上去 */
  private route: TorsoFrames[] = [];
  /** 这一步人台的姿态（受 BODY_SPEED 限制，可能还没到给出的姿态） */
  private readonly next: TorsoFrames;

  constructor(
    gpu: ClothGpu,
    readonly garment: GarmentMesh,
    fabric: Fabric,
    unbuttoned = 0,
  ) {
    // 人台从版型姿态开始（衣服就是在这个姿态下做的）：第一帧的移动也按连续碰撞扫过去
    const pattern = garment.bind;
    this.collar = garment.fasteners.length && garment.collar
      ? new CollarFit(garment.collar, garment.standTop, garment.positions, garment.cell) : null;
    const lined = garment.lined ? { ...garment, ...garment.lined } : garment;
    const mesh = this.collar ? this.collar.sew(lined, new BodyShape(garment.figure).setPose(pattern)) : lined;
    this.mesh = mesh;
    this.pattern = patternId(mesh);
    this.guards = guards(mesh, pattern, fabric.thickness, lined.positions.length);
    // 缓存的纸样始终保留全部纽扣和扣眼。每次穿衣仅选择本次解除约束的钉扣点。
    const open = new Set(mesh.fasteners.filter((_, i) => unbuttoned & (1 << i)).map((f) => f.button));
    // 解开最上方的扣子后，领座前端也要能离开脖子。只保留后颈中缝处的支撑，不改缓存的纸样。
    const openNeck = (unbuttoned & 1) !== 0;
    const { positions, cell } = mesh;
    const pinned = openNeck
      ? mesh.pinned.map((fixed, i) => fixed && positions[3 * i + 2] < TORSO_AXIS_Z && Math.abs(positions[3 * i]) <= cell ? 1 : 0)
      : mesh.pinned;
    const wrapped = wrappedLimbs(pattern, garment.positions, garment.index);
    this.solver = new ClothSolver(gpu, { ...mesh, wrapped, collarStart: lined.positions.length / 3, pinned, fabric, open, grounded: mesh.figure.grounded, limbs: limbCones(mesh.figure).length, layers: mesh.layers, backstop: this.guards.depth });
    this.wind = new Wind(fabric.density, mesh.positions.length);
    this.next = createFrames(mesh.figure);
    this.body = new BodyShape(mesh.figure, this.solver.room).setPose(pattern);
    this.shown = new BodyShape(mesh.figure, this.solver.room).setPose(pattern);
    this.skin = new LinearBlendSkin(pattern, mesh.joints, mesh.weights).setPose(pattern);
    this.bodice = this.solver.positions.subarray(0, garment.positions.length);
    this.surface = new ClothSurface(garment, fabric.thickness);
    // 皮带和搭襟在构造时需要按已经展开的布面绑定。
    this.surface.update(this.bodice, this.shown, this.solver.touched);
    this.holes = mesh.fasteners.length ? new Buttonholes(garment, this.surface, open) : null;
    this.belt = mesh.belt && new BeltFit(mesh.belt, this.surface);
    this.lap = mesh.lap && new FrontLap(mesh.lap, mesh, this.surface);
    const { vertex } = this.surface.cut;
    const trim = this.lap ?? this.holes;
    this.source = trim ? Uint32Array.from([...vertex, ...trim.source]) : vertex;
    this.updateTrims();
  }

  /** 人台这一帧对各点的牵引：版型姿态下的位置、方向按蒙皮权重跟随骨骼，布从现在的位置被骨骼带着走 */
  private pull(frames: TorsoFrames): void {
    this.body.setPose(frames);
    this.skin.setPose(frames);
    const { skin, guards, mesh: { anchors: rest }, solver: { anchors, start: x } } = this;
    for (let o = 0; o < rest.length; o += 3) {
      skin.apply(o / 3, rest[o], rest[o + 1], rest[o + 2], false, anchors.position, o);
      skin.carry(o / 3, x[o], x[o + 1], x[o + 2], anchors.carried, o);
    }
    skinDirections(guards.normals, skin, anchors.normal);
    skinDirections(guards.slide, skin, anchors.slide);
  }

  private updateTrims(): void {
    this.collar?.update(this.positions);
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
    return { id, origin, data };
  }

  /** 布料顶点的当前位置（与版型网格的 positions 同样排列） */
  get positions(): Float32Array {
    return this.solver.positions;
  }

  /** 刚站好时取出，留给下次穿同一件（prepareStanding） */
  get standing(): Standing {
    return this.solver.standing;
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
    const { figure, stand } = this.mesh;
    const standing = torsoForwardKinematics(torsoPoseFromAngles(stand, createTorsoPose()), createFrames(figure));
    if (worn) {
      this.solver.adopt(worn, standing.stool);
      this.pull(standing);
      await this.solver.locate(this.body);
    } else {
      for (const angles of this.mesh.dressing) {
        const next = torsoForwardKinematics(torsoPoseFromAngles(angles, createTorsoPose()), createFrames(figure));
        this.head(next);
        do {
          await this.advance(gravity, 1 / 60, CALM, null);
        } while (this.body.travelTo(next) > BODY_REST);
      }
    }
    const stood = this.solver.standing;
    const restart = (seat?: TorsoFrames) => {
      this.solver.adopt(stood, standing.stool);
      if (!seat) {
        this.resetPose(standing);
        // stream 的第一帧还没有新结果，显示的就是这份站姿。不更新会把上一个动作的衣服套在站立的人台上
        return this.updateSurface();
      }
      // 平移整套站姿，保留站立时的褶子，避免凳子从裙子内部穿入。
      const start = copyFrames(standing, createFrames(figure));
      const forward = standInFront(start, seat);
      for (let o = 2; o < this.positions.length; o += 3) this.positions[o] += forward;
      this.mesh.skirt?.gather(start, this.positions);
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
    this.rest.wake();
    this.body.setPose(frames);
    this.shown.setPose(frames);
    this.skin.setPose(frames);
  }

  /** 从正在穿的布形提起再放手，清除旧风速和拖动，保留每个点在身体周围的位置。 */
  async redrape(gravity: Vector3): Promise<void> {
    const { mesh: { skirt, pinned, bind }, solver, body: { pose } } = this;
    await solver.finish();
    this.resetPose(pose);
    this.pull(pose);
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
    const { mesh, solver } = this;
    if (!mesh.skirt) throw new Error('只有裙装能从腰头直接铺开');
    this.resetPose(frames);
    solver.positions.set(mesh.positions);
    mesh.skirt.place(mesh.bind, this.body, solver.positions, mesh.pinned, mesh.cell);
    // 重铺瞬间人台已在目标位置，清掉切姿势产生的骨骼位移。
    this.pull(frames);
    await solver.relax(this.body, SKIRT_STRETCH);
  }

  snapshot(): ClothShape {
    return { pattern: this.pattern, particles: this.positions.slice(), pose: poseArrays(this.pose) };
  }

  /**
   * 直接恢复求解网格，重建接触、细分曲面和辅料。settled：布形已经停稳，首次受力前保持不动；
   * 面料与存下布形时不同则为 false，从它开始接着模拟
   */
  async restore({ pattern, particles, pose }: ClothShape, settled = true): Promise<boolean> {
    const { solver, mesh } = this;
    const valid = (data: Float32Array, length: number) =>
      data instanceof Float32Array && data.length === length && data.every(Number.isFinite);
    if (pattern !== this.pattern || !valid(particles, solver.positions.length) ||
        !valid(pose?.q, 4 * TORSO_JOINT_COUNT) || !valid(pose.p, 3 * TORSO_JOINT_COUNT) || !Number.isFinite(pose.stool)) return false;
    const frames = readPose(pose, createFrames(mesh.figure));
    this.resetPose(frames);
    solver.positions.set(particles);
    solver.reset(frames.stool, true);
    this.pull(frames);
    await solver.locate(this.body);
    this.updateSurface();
    this.rest.asleep = settled;
    return true;
  }

  /** 换面料的软硬、折痕：从现在的布形接着模拟，只有褶子随之变化 */
  tune(fabric: Fabric): void {
    this.solver.tune(fabric);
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
    if (!await this.advance(gravity, dt, wind, grab)) return false;
    this.show(this.body.pose);
    return true;
  }

  /**
   * 与 step 相同，但不等这一帧算完，显示的是上一帧的布形：显卡算这一帧时 CPU 同时细分上一帧，吞吐量高得多。
   * 拖动要跟手，仍用 step。停下后再调用一次才显示最后一帧
   */
  async stream(gravity: Vector3, dt: number, wind: WindState = CALM): Promise<boolean> {
    const moving = this.prepare(dt, wind, null);
    const landed = !moving ? await this.solver.finish() : await this.solver.stream(dt, gravity, this.body);
    if (landed) {
      this.rest.observe(this.solver.positions);
      this.show(landed);
    }
    return moving || landed !== null;
  }

  /** 推进一帧并等它算完 */
  private async advance(gravity: Vector3, dt: number, wind: WindState, grab: ClothGrab | null): Promise<boolean> {
    if (!this.prepare(dt, wind, grab)) return false;
    await this.solver.step(dt, gravity, this.body, this.grip?.data);
    this.rest.observe(this.solver.positions);
    return true;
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
    const driven = wind.speed > 0 || grab !== null;
    if (travel > BODY_REST || Math.abs(frames.stool - body.pose.stool) > BODY_REST || driven || this.driven) this.rest.wake();
    this.driven = driven;
    if (this.rest.asleep) return false;
    const duration = stepDuration(dt), speed = this.mesh.moveSpeed ?? BODY_SPEED;
    const limit = next.figure.grounded ? Math.min(speed * duration, this.solver.contactTravel(duration)) : speed * duration;
    interpolateFrames(body.pose, frames, Math.min(limit / travel, 1), next);
    // 脚离开凳面投影时，可用高度会突增。限制凳面与骨盆相互靠近的速度，下降时先给腿让路。
    next.stool = Math.max(0, Math.min(next.stool, body.pose.stool + limit + next.p[PELVIS].y - body.pose.p[PELVIS].y));
    this.pull(next);
    const { start: positions, velocity, push } = this.solver;
    const cloth = { positions, velocity, push };
    this.wind.blow(wind, duration, cloth, this.garment.lined ? this.garment.index : this.mesh.index);
    if (this.mesh.skirt && next.p[PELVIS].z > next.figure.rest[PELVIS].z) smoothSkirt(next, cloth);
    if (!grab) this.grip = null;
    else {
      if (this.grip?.id !== grab.id) this.grip = this.bindGrip(grab);
      const { origin, data } = this.grip;
      for (let k = 0; k < 3; k++) data[k] = origin.getComponent(k) + grab.offset[k];
    }
    return true;
  }

  /** 按布形对应的人台姿态更新显示的曲面 */
  private show(pose: TorsoFrames): void {
    this.shown.setPose(pose);
    this.updateSurface();
  }

  private updateSurface(): void {
    this.surface.update(this.bodice, this.shown, this.solver.touched);
    this.belt?.update(this.surface.positions);
    this.updateTrims();
  }

  dispose(): void {
    this.solver.dispose();
  }
}

/** 各点的限位（ClothSolver）在版型姿态下的样子，随蒙皮跟随人台 */
interface Guards {
  /** 后挡的方向：衣服的外法线 */
  normals: Float32Array;
  /** 沿后挡的反方向最多移动的距离（米） */
  depth: Float32Array;
  /** 袖头滑动的方向（小臂指向肘），其余各点为 0 */
  slide: Float32Array;
}

/**
 * 一般的点不能陷进人台太深。袖头是扣好的一圈，比手小：人台没有手，所以限制它只能从原来的位置往肘滑，
 * 并且各点留在手臂自己的这一侧，小臂始终套在圈里——不然袖头一歪，光秃的手腕就从圈里脱出来
 */
function guards({ positions, index, clearance, cuff, joints }: GarmentMesh, pattern: TorsoFrames, thickness: number, bodiceLength: number): Guards {
  const slide = new Float32Array(positions.length);
  const depth = clearance.map((c, i) => Math.min(Math.max(c, 0) + (cuff[i] ? -thickness : BACKSTOP_DEPTH), NO_BACKSTOP));
  for (let i = 0; i < cuff.length; i++) {
    if (!cuff[i]) continue;
    // 权重最大的关节排在第一个（BodyShape.skin），袖头上是肘
    const elbow = joints[i * 4];
    forearm.subVectors(pattern.p[elbow], pattern.p[TORSO_CHILD[elbow]]).normalize().toArray(slide, i * 3);
  }
  const normals = vertexNormals(positions, index, new Float32Array(positions.length));
  // 领面从领座向外翻下后，裁片正面朝向衣身。后挡仍应向人体外侧推。
  for (let o = bodiceLength; o < normals.length; o++) normals[o] *= -1;
  return { normals, depth, slide };
}

/** 各点的方向按蒙皮权重跟随人台的骨骼，保持单位长（没有方向的点为 0） */
function skinDirections(directions: Float32Array, skin: LinearBlendSkin, out: Float32Array): void {
  for (let o = 0; o < directions.length; o += 3) {
    skin.apply(o / 3, directions[o], directions[o + 1], directions[o + 2], true, out, o);
    const length = Math.sqrt(out[o] ** 2 + out[o + 1] ** 2 + out[o + 2] ** 2) || 1;
    for (let k = 0; k < 3; k++) out[o + k] /= length;
  }
}

const forearm = new Vector3();
