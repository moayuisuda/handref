import { Quaternion, Vector3 } from 'three';
import { measureGirth } from '../hand/girth';
import type { HandAsset, RestRig } from '../hand/HandAsset';
import { forwardKinematics } from '../hand/kinematics';
import { DOF_SIZE, poseFromAngles, type JointAngles } from '../hand/joints';
import { copyPose, createPose, type HandPose } from '../hand/pose';
import { CENTER_JOINTS, CENTER_RATIO, FINGERS, FINGER_CHAINS, JOINT_COUNT, LANDMARK_COUNT, LANDMARK_JOINTS, LONG_FINGERS, RIGID_PALM_LANDMARKS, WRIST, jointIndex } from '../hand/skeleton';
import { solveLeastSquares, type LeastSquaresProblem } from '../math/leastSquares';
import { centroid, fitRotation } from '../math/rigidFit';
import type { HandObservation } from './geometry';
import { GLOBAL_PARAMS, buildParamLayout, type ParamLayout } from './handParams';
import { ThumbCollision, ThumbContact } from './collision';
import { DEPTH_REFERENCE, LANDMARK_NOISE, landmarkPositions, restLandmarks } from './landmarks';
import { TemporalPrior, posePrior, typicalAngles, type Prior } from './handPrior';

/** 把当前帧的附加观测并入基础目标，所有候选解和双手联合拟合共用同一个目标。 */
export type FitConstraint = (base: LeastSquaresProblem) => LeastSquaresProblem;

/**
 * 把整只手模型对齐到画面：求整手位姿与各关节角度，使模型关节经针孔相机投影后与 21 个关键点重合（右手空间）。
 *
 * 单目关键点的画面位置可靠，深度只是网络的猜测（按标定尺度换算后仍有约 2cm 的误差，个别帧甚至正负颠倒），被遮挡的弯曲手指尤其不准。
 * 若逐节照搬关键点方向，深度一错手指就会被甩到另一侧；整体拟合是一个最大后验估计（手部追踪的通行做法）：
 *   - 关键点残差按标定的观测噪声归一化（landmarks.ts）：画面误差 3~6mm，深度误差大得多，伸出去的手指在画面上会落到手掌之外，
 *     与画面对不上，自然被排除；
 *   - 关节只在解剖自由度与活动范围内取值（anatomy.ts），反向弯折的解不存在；
 *   - 姿态先验（handPrior.ts，从真实手势数据学得）：深度含糊、被遮挡的部分（如手掌正对镜头时拇指抬起多少）取真实手更常见的姿势；
 *   - 拇指不能穿过其余手指与手掌（collision.ts）：拇指叠在弯曲手指上时，不会被拟合到手指里面；
 *   - 画面中拇指末节压在手掌或其余手指上时，多半贴着它们（collision.ts 的接触先验）：收在掌前的拇指不会浮得太远；
 *   - 追踪中以上一帧的解为时序先验：单帧噪声不再表现为抖动，手指也不会在两种含糊的姿势间跳变。
 * 用 Levenberg–Marquardt 迭代求解。追踪时以上一帧的解为起点，几次迭代即收敛；
 * 刚检测到手（或热启动的结果明显对不上）时从「张开」与「握拳」两个姿势分别出发，逐根手指取误差较小者；
 * 拇指的局部最优最多，再从先验的各个典型姿势分别出发（bestThumb）。
 * 学得的先验是多峰的，热启动的解可能留在错误的峰里（如从放松快速握拳，手指停在半弯），而画面误差未必大到触发重新求解；
 * 所以追踪中还定期（RECHECK_INTERVAL）多起点求解一次作为另一个假设，其代价（最大后验的目标函数）明显更低（超出识别噪声带来的波动）时换上。
 *
 * 用真实的透视投影而非整手统一缩放：手离镜头近时（笔记本摄像头常见 30cm 左右），
 * 手掌与指尖的远近差足以让统一缩放产生明显的角度误差。
 *
 * 参数布局见 handParams.ts（手腕旋转向量相对 anchor）。模型保持自身尺寸，使用者手掌大小的差异折算进远近。
 */
export class HandFitter {
  private readonly layout: ParamLayout;
  /** 每根手指：它的关键点、在参数向量中的范围 [起, 止)、屈曲类（非拇指腕掌）自由度的下标 */
  private readonly fingers: { landmarks: number[]; params: [number, number]; curls: number[] }[];
  /** 能从关键点直接量出弯曲角的关节（见 bendStart） */
  private readonly bends: Bend[];
  private readonly posePrior: Prior;
  private readonly collision: ThumbCollision;
  private readonly contact: ThumbContact;
  private readonly temporal: TemporalPrior;
  /** 当前解（热启动时即上一帧的解） */
  private readonly params: Float64Array;
  /** 手腕朝向基准：参数中的手腕旋转向量是相对它的增量，每次求解后并入，保持增量很小 */
  private readonly anchor = new Quaternion();
  private warm = false;
  /** 上次求解的时刻（毫秒），用于时序先验 */
  private lastTime = 0;
  /** 上次多起点求解的时刻（毫秒） */
  private lastColdStart = -Infinity;
  /** 是否启用鲁棒核：远离解时先用普通最小二乘找到大致姿势（鲁棒核在远处梯度太平，易停在错误姿势），再启用 */
  private robust = true;
  /** 上次求解的拟合误差：关键点在画面平面内的均方根偏差（模型尺寸下的米） */
  private lastError = Infinity;

  private readonly workPose: HandPose;
  private readonly worldQ = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
  private readonly worldP = Array.from({ length: JOINT_COUNT }, () => new Vector3());
  /** 当前参数下模型上的关键点（骨架根空间） */
  private readonly landmarks = Array.from({ length: LANDMARK_COUNT }, () => new Vector3());
  /** 静止姿态下刚性手掌上的关键点，用于整手初值 */
  private readonly restPalm: Vector3[];
  private readonly baseProblem: LeastSquaresProblem;
  private problem: LeastSquaresProblem;
  private residuals: Float64Array;
  private observation!: HandObservation;

  private readonly rig: RestRig;

  /** asset：拟合用的手模，骨架决定关节位置，网格决定各骨段粗细（不穿插约束） */
  constructor(asset: HandAsset) {
    const rig = (this.rig = asset.rig);
    this.workPose = createPose(rig);
    const layout = (this.layout = buildParamLayout());
    this.fingers = FINGERS.map((f) => {
      const joints = FINGER_CHAINS[f].map(jointIndex);
      const own = layout.dofs.filter((d) => joints.includes(d.joint));
      const last = own[own.length - 1];
      return {
        landmarks: joints.map((j) => LANDMARK_JOINTS.indexOf(j)).filter((lm) => lm >= 0),
        params: [own[0].offset, last.offset + DOF_SIZE[last.kind]],
        curls: own.filter((d) => d.kind !== 'opposition').map((d) => d.offset),
      };
    });
    this.params = new Float64Array(layout.size);
    const rest = restLandmarks(rig);
    this.bends = measurableBends(layout, rest);
    this.restPalm = RIGID_PALM_LANDMARKS.map((lm) => rest[lm]);
    this.posePrior = posePrior();
    const girth = measureGirth(asset);
    this.collision = new ThumbCollision(girth);
    this.contact = new ThumbContact(girth);
    this.temporal = new TemporalPrior(layout);
    const priorStart = LANDMARK_COUNT * 3;
    const collisionStart = priorStart + this.posePrior.count;
    const contactStart = collisionStart + this.collision.count;
    const temporalStart = contactStart + this.contact.count;

    this.baseProblem = {
      lower: layout.lower,
      upper: layout.upper,
      residualCount: temporalStart + this.temporal.count,
      residuals: (p, out) => {
        this.computeLandmarks(p);
        const { points, depth } = this.observation;
        const origin = this.landmarks[0];
        for (let i = 0; i < LANDMARK_COUNT; i++) {
          // 关键点在相机坐标系中的位置 = 手腕关键点位置 + 相对它的偏移（FK 已含整手旋转）
          const landmark = this.landmarks[i];
          const x = p[3] + landmark.x - origin.x;
          const y = p[4] + landmark.y - origin.y;
          const relative = landmark.z - origin.z;
          const distance = -(p[5] + relative);
          const o = points[i];
          const noise = LANDMARK_NOISE[i];
          // 画面误差换算成参考远近处的长度（米），使权重不随手的远近变化；各项除以标定的观测噪声
          const ex = ((x / distance - o.x) * depth) / noise.plane;
          const ey = ((y / distance - o.y) * depth) / noise.plane;
          // 深度比较的是与参照点（沿手指的上一个关键点，指根一排为相邻指根）的深度差：MediaPipe 的深度误差成片偏，
          // 相邻两点的深度差要准得多（landmarks.ts 的 DEPTH_REFERENCE）。手腕是深度的参照，没有深度残差
          const reference = DEPTH_REFERENCE[i];
          const ez = i === 0 ? 0 : (relative - (this.landmarks[reference].z - origin.z) - (o.z - points[reference].z)) / noise.depth;
          // 画面与深度分别判断离群：深度常整体猜错，不该连带把看得清的画面位置也当成识别出错
          const plane = this.robust ? robustScale(ex * ex + ey * ey, PLANE_ROBUST_SCALE) : 1;
          const deep = this.robust ? robustScale(ez * ez, DEPTH_ROBUST_SCALE) : 1;
          out[i * 3] = ex * plane;
          out[i * 3 + 1] = ey * plane;
          out[i * 3 + 2] = ez * deep;
        }
        this.posePrior.write(p, out, priorStart);
        // computeLandmarks 已求出当前参数下的各关节位置
        this.collision.write(this.worldP, out, collisionStart);
        this.contact.write(this.worldP, out, contactStart);
        this.temporal.write(p, out, temporalStart);
      },
    };
    this.problem = this.baseProblem;
    this.residuals = new Float64Array(this.problem.residualCount);
  }

  /** 手丢失后调用：下一次求解重新从多个初始姿势出发 */
  reset(): void {
    this.warm = false;
  }

  /** 上次求解的拟合误差（米）：画面中的手与模型对不上的程度，可用来判断假设（如左右手）是否成立 */
  get error(): number {
    return this.lastError;
  }

  /** 拟合一帧观测，time 为该帧时刻（毫秒）。结果由 angles、wristRotation、handCenter、pose 读取 */
  solve(observation: HandObservation, time: number, constrain?: FitConstraint): void {
    // 每帧从基础目标出发，交叠消失后不再保留上一帧的约束。
    this.problem = constrain ? constrain(this.baseProblem) : this.baseProblem;
    if (this.residuals.length !== this.problem.residualCount) {
      this.residuals = new Float64Array(this.problem.residualCount);
    }
    this.observation = observation;
    this.contact.select(observation);
    if (this.warm) {
      this.temporal.follow(this.params, (time - this.lastTime) / 1000);
      solveLeastSquares(this.problem, this.params, WARM_ITERATIONS);
    }
    if (!this.warm || time - this.lastColdStart >= RECHECK_INTERVAL || this.planeError() > REACQUIRE_ERROR) {
      // 重新多起点求解，与热启动的解比较代价（不含时序先验：不受上一帧牵制）
      this.temporal.disable();
      this.coldStart(this.warm);
      this.lastColdStart = time;
    }
    this.lastError = this.planeError();
    this.lastTime = time;
    this.commit();
    this.warm = true;
  }

  /**
   * 双手联合求解（HandInteraction）用：单手的目标函数（与 solve 同一个，含各项先验）与当前解。
   * 联合求解直接改动当前解，改完后调用 commit。
   */
  get objective(): LeastSquaresProblem {
    return this.problem;
  }

  get solution(): Float64Array {
    return this.params;
  }

  /** 各关节在相机坐标系（右手空间）中的位置；p 须是最近一次计算目标函数时的参数 */
  cameraJoints(p: Float64Array, out: Vector3[]): void {
    const origin = this.landmarks[0];
    out.forEach((o, j) => o.set(p[3], p[4], p[5]).add(this.worldP[j]).sub(origin));
  }

  /** 当前解定稿：手腕旋转增量并入基准，下一次求解从零增量开始 */
  commit(): void {
    this.anchor.premultiply(rotationVector(q1, this.params[0], this.params[1], this.params[2])).normalize();
    this.params.fill(0, 0, 3);
  }

  /** 上次拟合的关节角度（joints.ts，与预设、手动微调同一种表示） */
  angles(): JointAngles {
    return Array.from(this.params.subarray(GLOBAL_PARAMS));
  }

  /** 上次拟合的整手朝向（相机坐标系，右手空间）：作用于静止姿态的手腕之上。求解后增量已并入 anchor */
  wristRotation(out: Quaternion): Quaternion {
    return out.copy(this.anchor);
  }

  /** 上次拟合的完整姿态（含手腕朝向） */
  pose(out: HandPose): HandPose {
    return copyPose(out, this.writePose(this.params, this.workPose));
  }

  /**
   * 上次拟合的手部中心（CENTER_JOINTS 比例点）在相机坐标系中的位置（右手空间，模型尺寸）。
   * 两只手都按模型尺寸摆放：画面中一样大的手离镜头一样远，画面中贴在一起的手重建后也贴在一起。
   */
  handCenter(out: Vector3): Vector3 {
    forwardKinematics(this.rig, this.writePose(this.params, this.workPose), this.worldQ, this.worldP);
    const [a, b] = CENTER_JOINTS;
    landmarkPositions(this.worldQ, this.worldP, this.landmarks);
    const offset = out.lerpVectors(this.worldP[a], this.worldP[b], CENTER_RATIO).sub(this.landmarks[0]);
    return offset.add(v2.set(this.params[3], this.params[4], this.params[5]));
  }

  /**
   * 多起点求解：从「张开」「握拳」与「关键点直接量出的弯曲」（bendStart）分别出发求解，
   * 逐根手指挑选误差更小的那个起点的解（如「食指伸直、其余握拳」），拼合后再整体精修。
   * 手指之间通过手掌朝向与姿态先验相互牵连：只从整体张开、握拳出发时，弯着的手指会把伸直的手指也带进弯曲的局部最优
   * （剪刀手的食指、中指被还原成弯的），量出的弯曲则直接从各指各自的姿势附近出发。
   * 已有的热启动解（currentCost 有限时）也参与比较。
   */
  private coldStart(warm: boolean): void {
    // 热启动的解先在同一目标函数（不含时序先验）下收敛，与候选各自收敛后再比：同一个峰里多收敛的一点不算换解
    const current = warm ? this.converge() : null;
    this.initializePalm();
    const palm = { params: this.params.slice(), anchor: this.anchor.clone() };

    this.robust = false;
    const initials: ((p: Float64Array) => void)[] = [
      ...START_CURLS.map((curl) => (p: Float64Array) => this.fingers.forEach((f) => this.curl(p, f.curls, curl))),
      (p) => this.bendStart(p),
    ];
    const starts = initials.map((initial) => {
      this.params.set(palm.params);
      initial(this.params);
      this.anchor.copy(palm.anchor);
      solveLeastSquares(this.problem, this.params, COLD_ITERATIONS);
      this.problem.residuals(this.params, this.residuals);
      return { params: this.params.slice(), anchor: this.anchor.clone(), residuals: this.residuals.slice() };
    });

    // 以总误差最小的起点为底，逐根手指换上该指误差最小的起点的参数
    const total = (r: Float64Array) => r.reduce((sum, x) => sum + x * x, 0);
    const base = starts.reduce((a, b) => (total(b.residuals) < total(a.residuals) ? b : a));
    const combined = base.params.slice();
    // 另一个候选：四指整体沿用最优起点的解，只有拇指换上逐指挑选的结果
    const together = base.params.slice();
    this.fingers.forEach(({ landmarks: rows, params: range }, i) => {
      const fingerCost = (r: Float64Array) => rows.reduce((sum, k) => sum + r[k * 3] ** 2 + r[k * 3 + 1] ** 2 + r[k * 3 + 2] ** 2, 0);
      const pick = starts.reduce((a, b) => (fingerCost(b.residuals) < fingerCost(a.residuals) ? b : a));
      const picked = pick.params.subarray(range[0], range[1]);
      combined.set(picked, range[0]);
      if (FINGERS[i] === 'thumb') together.set(picked, range[0]);
    });

    // 逐指挑选只看各指关键点的误差，不含姿态先验：四指通过先验相互牵连（剪刀手伸直的食指、中指与弯曲的无名指、小指），
    // 逐指拼出的未必更好，与四指整体沿用最优起点的候选按总代价比较，再与热启动的解比较（启用鲁棒核后的同一目标函数）。
    // 拇指被挡住时先验主导，总代价分不清拇指的对错，拇指总用自己关键点误差最小的起点
    // 四指都挑中最优起点时两个候选相同，只解一次
    const same = together.every((x, i) => x === combined[i]);
    let candidate = (same ? [combined] : [combined, together]).map((params) => {
      this.robust = false;
      solveLeastSquares(this.problem, params, COLD_ITERATIONS);
      this.robust = true;
      return { params, cost: solveLeastSquares(this.problem, params, COLD_ITERATIONS) };
    }).reduce((a, b) => (b.cost < a.cost ? b : a));
    const params = this.bestThumb(candidate.params);
    const cost = solveLeastSquares(this.problem, params, COLD_ITERATIONS);
    if (cost < candidate.cost) candidate = { params, cost };
    this.params.set(candidate.params);
    if (!current) return;
    // 与热启动的解比较。代价差 = 画面部分 + 先验部分：先验部分是确定的，画面部分随识别噪声波动，
    // 其标准差为 |两解的代价对观测噪声的梯度之差|（见 noiseGradient）。新解须在扣掉画面部分的一个标准差后仍然更好：
    //   - 两个解对画面的预测差得多、画面只略偏向新解（张开的手侧过去，拇指收与不收）→ 差别在噪声以内，不换，否则就是凭噪声跳变；
    //   - 两个解对画面的预测几乎一样、由先验分出高下（手型变换后拇指的两种摆法）→ 不受噪声影响，照先验换；
    //   - 陷入错误的峰时新解对画面好得多，远超噪声，照换。
    const gradient = this.noiseGradient();
    const deviation = Math.hypot(...gradient.map((g, i) => g - current.gradient[i]));
    if (candidate.cost < current.cost - deviation) return;
    this.params.set(current.params);
    this.anchor.copy(current.anchor);
  }

  /**
   * 其余参数不动，拇指从先验的各个典型姿势分别出发求解，返回总代价最小的一组参数。
   * 掌前的拇指有多组角度能对上同样的画面（贴着手掌、翘在掌前……），各成一个局部最优。只有上面几个起点时，
   * 真实录制中约一半的画面找不到最好的那个，得到的解随视角变来变去。只解拇指的 5 个参数，比整手求解快得多。
   */
  private bestThumb(params: Float64Array) {
    const [from, to] = this.fingers[FINGERS.indexOf('thumb')].params;
    const full = params.slice();
    const problem: LeastSquaresProblem = {
      lower: this.layout.lower.subarray(from, to),
      upper: this.layout.upper.subarray(from, to),
      residualCount: this.problem.residualCount,
      residuals: (thumb, out) => {
        full.set(thumb, from);
        this.problem.residuals(full, out);
      },
    };
    const best = THUMB_STARTS.map((start) => {
      const thumb = Float64Array.from(start);
      return { thumb, cost: solveLeastSquares(problem, thumb, THUMB_ITERATIONS) };
    }).reduce((a, b) => (b.cost < a.cost ? b : a));
    full.set(best.thumb, from);
    return full;
  }

  /** 从当前解出发收敛，返回收敛后的解、朝向基准、代价与代价对观测噪声的梯度 */
  private converge(): { params: Float64Array; anchor: Quaternion; cost: number; gradient: Float64Array } {
    const cost = solveLeastSquares(this.problem, this.params, COLD_ITERATIONS);
    return { params: this.params.slice(), anchor: this.anchor.clone(), cost, gradient: this.noiseGradient() };
  }

  /**
   * 当前解的代价对观测噪声的梯度：关键点移动一个标准差时代价变化多少。代价 c²·ln(1 + d²/c²) 的梯度为 2e / (1 + d²/c²)，
   * e 为该关键点的归一化误差（画面、深度各算各的）、d = |e|。离群点的梯度趋于 0：关键点已偏出几厘米时，再动几毫米代价几乎不变。
   * 若按未经鲁棒核的 2e 计，错得越离谱的解反而越难被换掉（拇指明明弯在掌前，却一直停在伸直外张）。
   */
  private noiseGradient(): Float64Array {
    this.rawResiduals(this.residuals);
    const gradient = this.residuals.slice(0, LANDMARK_COUNT * 3);
    for (let i = 0; i < gradient.length; i += 3) {
      const plane = 2 / (1 + (gradient[i] ** 2 + gradient[i + 1] ** 2) / PLANE_ROBUST_SCALE ** 2);
      gradient[i] *= plane;
      gradient[i + 1] *= plane;
      gradient[i + 2] *= 2 / (1 + gradient[i + 2] ** 2 / DEPTH_ROBUST_SCALE ** 2);
    }
    return gradient;
  }

  /** 把一根手指的屈曲类自由度设为各自活动上限的 curl 倍（多起点求解的起点） */
  private curl(params: Float64Array, curls: readonly number[], curl: number): void {
    for (const k of curls) params[k] = curl * this.layout.upper[k];
  }

  /**
   * 起点：各关节的屈曲取关键点直接量出的弯曲角（相邻两段的夹角，减去静止姿态下同样量出的夹角），限制在活动范围内；
   * 量不出的自由度（侧摆、拇指、掌骨）取 0。深度噪声大，量出的角度只作迭代起点。
   */
  private bendStart(params: Float64Array): void {
    const { points, depth } = this.observation;
    const at = points.map((p) => new Vector3(p.x * depth, p.y * depth, p.z - depth));
    for (const { flex, landmarks, rest } of this.bends) {
      const bend = bendAngle(at, landmarks) - rest;
      params[flex] = Math.min(this.layout.upper[flex], Math.max(this.layout.lower[flex], bend));
    }
  }

  /**
   * 整手初值：按弱透视把刚性手掌点还原到参考远近处，求最优旋转并对齐质心；手指为静止姿态。
   * 只作迭代起点，透视误差由后续拟合消除。
   */
  private initializePalm(): void {
    const { points, depth } = this.observation;
    const rest = this.restPalm;
    const observed = RIGID_PALM_LANDMARKS.map((lm) => new Vector3(points[lm].x * depth, points[lm].y * depth, points[lm].z - depth));
    fitRotation(rest, observed, this.anchor);
    // 手腕关键点是 RIGID_PALM_LANDMARKS 的第一个
    const offset = centroid(rest).sub(rest[0]).applyQuaternion(this.anchor);
    const wrist = centroid(observed).sub(offset);
    this.params.fill(0);
    this.params[3] = wrist.x;
    this.params[4] = wrist.y;
    this.params[5] = Math.min(wrist.z, this.layout.upper[5]);
  }

  /** 当前解的关键点在画面上的均方根误差（换算为参考远近处的米）；按原始误差计算，不经鲁棒核压缩，便于比较不同假设 */
  private planeError(): number {
    const r = this.residuals;
    this.rawResiduals(r);
    let sum = 0;
    for (let i = 0; i < LANDMARK_COUNT; i++) sum += (r[i * 3] ** 2 + r[i * 3 + 1] ** 2) * LANDMARK_NOISE[i].plane ** 2;
    return Math.sqrt(sum / (LANDMARK_COUNT * 2));
  }

  /** 当前解的残差，关键点部分不经鲁棒核压缩 */
  private rawResiduals(out: Float64Array): void {
    const robust = this.robust;
    this.robust = false;
    this.problem.residuals(this.params, out);
    this.robust = robust;
  }

  /** 参数 → 姿态：关节角度与预设、手动微调同一实现（joints.ts），手腕朝向 = 增量旋转 · 基准 · 静止朝向 */
  private writePose(p: Float64Array, pose: HandPose): HandPose {
    poseFromAngles(this.rig, p, pose, GLOBAL_PARAMS);
    pose[WRIST].copy(rotationVector(q1, p[0], p[1], p[2])).multiply(this.anchor).multiply(this.rig.localQuaternions[WRIST]);
    return pose;
  }

  private computeLandmarks(p: Float64Array): void {
    forwardKinematics(this.rig, this.writePose(p, this.workPose), this.worldQ, this.worldP);
    landmarkPositions(this.worldQ, this.worldP, this.landmarks);
  }
}

/** 能从关键点量出弯曲角的关节：屈曲自由度的下标、量角用的三个关键点（前一段起点、关节、后一段终点）、静止姿态下的角度 */
interface Bend {
  flex: number;
  landmarks: readonly [number, number, number];
  rest: number;
}

/**
 * 四指的掌指、指间关节：关节两侧的骨段都有关键点，弯曲角可直接量出。掌骨没有关键点，掌指关节的前一段取手腕 → 指根。
 * 拇指不量：它的掌指、指间关节朝哪个方向弯取决于腕掌关节的对掌姿势，单独量出的角度与对掌不自洽（握拳时拇指被带偏）。
 */
function measurableBends(layout: ParamLayout, rest: readonly Vector3[]): Bend[] {
  return LONG_FINGERS.flatMap((finger) => {
    const chain = FINGER_CHAINS[finger].map(jointIndex);
    // 手腕、指根、近端指间、远端指间、指尖的关键点
    const points = [LANDMARK_JOINTS.indexOf(WRIST), ...chain.slice(1).map((j) => LANDMARK_JOINTS.indexOf(j))];
    return [1, 2, 3].map((k) => {
      const landmarks = [points[k - 1], points[k], points[k + 1]] as const;
      return { flex: layout.offsetOf(chain[k]), landmarks, rest: bendAngle(rest, landmarks) };
    });
  });
}

/** 三个点构成的折角：前一段与后一段方向的夹角（弧度），伸直为 0 */
function bendAngle(points: readonly Vector3[], [a, b, c]: readonly [number, number, number]): number {
  return v1.subVectors(points[b], points[a]).angleTo(v2.subVectors(points[c], points[b]));
}

/**
 * 鲁棒核（Cauchy）：把平方误差 d² 换成 c²·ln(1 + d²/c²)，c 为拐点，返回残差应乘的系数。
 * 误差小时近似不变；误差大时增长变缓——被遮挡手指的关键点常整体偏出几厘米，
 * 不让少数离谱的点拖歪整只手。
 */
function robustScale(squared: number, c: number): number {
  if (squared < 1e-12) return 1;
  const c2 = c * c;
  return Math.sqrt((c2 * Math.log1p(squared / c2)) / squared);
}

/** 旋转向量（轴 × 角度，弧度）→ 四元数 */
function rotationVector(out: Quaternion, x: number, y: number, z: number): Quaternion {
  const angle = Math.hypot(x, y, z);
  if (angle < 1e-12) return out.identity();
  return out.setFromAxisAngle(v1.set(x / angle, y / angle, z / angle), angle);
}

/**
 * 鲁棒核的拐点（以归一化误差计）：偏差超过约这么多个尺度即视为离群。画面的取得更宽（约 1.5cm）：
 * 取 2.5 时，弯着的拇指在画面上偏出 4cm 也扣不了多少分，抵不过「伸直更常见」的先验，会被还原成伸直
 */
const PLANE_ROBUST_SCALE = 4;
const DEPTH_ROBUST_SCALE = 2.5;

const WARM_ITERATIONS = 12;
const COLD_ITERATIONS = 60;
/** 热启动解的画面均方根误差超过此值（米）时，认为陷入了错误的姿势，立即重新多起点求解 */
const REACQUIRE_ERROR = 0.008;
/** 追踪中定期多起点求解的间隔（毫秒）：错误的峰最多持续这么久；一次多起点求解约 70ms，每秒 4 次开销可接受 */
export const RECHECK_INTERVAL = 250;
/** 多起点求解的初始弯曲程度（占各关节屈曲上限的比例）：张开、握拳 */
const START_CURLS = [0, 0.7];
/** 多起点求解时拇指另外的起点，与从每个起点出发的迭代次数：只为选出落在哪个局部最优，选定后整手再求解到收敛 */
const THUMB_STARTS = typicalAngles('thumb');
const THUMB_ITERATIONS = 5;

const q1 = new Quaternion();
const v1 = new Vector3();
const v2 = new Vector3();
