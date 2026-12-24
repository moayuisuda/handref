import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Quaternion, Vector3 } from 'three';
import { ANGLE_COUNT, fingerAngles, poseFromAngles } from '../src/hand/joints';
import { forwardKinematics } from '../src/hand/kinematics';
import { createPose } from '../src/hand/pose';
import { FINGERS, JOINT_COUNT, LANDMARK_COUNT, LANDMARK_JOINTS, LANDMARK_PARENT, RIGID_PALM_LANDMARKS, WRIST, type Finger } from '../src/hand/skeleton';
import { solveLeastSquares, type LeastSquaresProblem } from '../src/math/leastSquares';
import { fitRotation } from '../src/math/rigidFit';
import { GLOBAL_PARAMS, buildParamLayout } from '../src/tracking/handParams';
import { priorCondition } from '../src/tracking/handPrior';
import { landmarkPositions, restLandmarks } from '../src/tracking/landmarks';
import { loadTestAsset } from '../test/assets';

/**
 * 离线学习拟合用的姿态先验（npm run learn-pose-prior），写入 src/tracking/posePrior.json。
 *
 * 数据（bench/data/，均为右手、MediaPipe 的关键点顺序、相对手腕、毫米）：
 * - InterHand2.6M（Moon et al., ECCV 2020，CC BY-NC 4.0）训练集的 3D 关键点标注，多相机三角化得到的真实手势。
 *   interhand-poses.json：完整标注的单只手，左手镜像为右手；另附每个手势所属的采集场次（capture，即不同的被试与录制）。
 * - FreiHAND（Zimmermann et al., ICCV 2019，仅限研究用途）训练集的 3D 关键点，freihand-poses.json，只用于拇指：
 *   InterHand 按固定的手势清单采集，四指伸直、拇指收在掌前的手势很少，这时的拇指分布学不准。
 *
 * 1. 重定向：每个手势按指根间距缩放到模型大小，求模型的整手位姿与关节角度（joints.ts，与拟合器同一参数化、同一活动范围），
 *    使模型关键点（landmarks.ts）与之对上（四指比方向、拇指比位置，见 problem）。
 *    只用关键点与关节范围，不用任何先验，得到的角度分布完全来自数据。
 *    数据集标注的关节点与 MediaPipe 关键点的定义不完全相同（如拇指根部的标注位置），若不处理，定义差异会变成角度的系统偏差、
 *    再被先验带进拟合。所以先标定定义差异：各关键点在所属关节坐标系中加一个固定偏移，与重定向交替求解（同 landmarkCalibration.ts 的做法）。
 *    两个数据集的标注方式不同，各自标定。
 * 2. 每根手指在 [条件, 它自己的关节角度] 空间拟合高斯混合模型（EM，满协方差）。四指没有条件、相互独立；
 *    拇指以食指、中指的弯曲为条件（handPrior.ts 的 priorCondition），见下方 learnFinger。
 *    分量个数按留出场次的对数似然从候选中选取：
 *    同一场次的相邻帧高度相似，按帧随机留出会高估分量多的模型；按场次留出衡量的是对没见过的人、没见过的手势的泛化。
 *
 * 输出每根手指各分量的权重、均值、白化矩阵 W（下三角，|W(z−μ)|² 为马氏距离），供 handPrior.ts 直接作为残差使用。
 * 先验只用训练数据拟合；InterHand 留出场次中随机抽取的手势写入 bench/data/heldout-poses.json，作为追踪基准的「真实手势」真值——
 * 先验没见过这些人和这些手势，基准衡量的是它对真实用户的效果，而不是对手工预设的偏好。
 */

/** 数据集：数据中的 capture 为采集场次（用于按场次留出），没有场次信息的数据集全部用于训练 */
const INTERHAND = { name: 'InterHand2.6M', url: new URL('./data/interhand-poses.json', import.meta.url) };
const FREIHAND = { name: 'FreiHAND', url: new URL('./data/freihand-poses.json', import.meta.url) };
const OUTPUT = new URL('../src/tracking/posePrior.json', import.meta.url);
const HELDOUT_OUTPUT = new URL('./data/heldout-poses.json', import.meta.url);
/** 写入基准的留出手势个数 */
const BENCH_POSES = 24;
/** 重定向误差（各段方向偏差折成模型段长上的距离，均方根，米）超过此值的手势不参与：标注出错或手势超出关节范围 */
const MAX_RETARGET_ERROR = 0.008;
/** 候选的分量个数 */
const COMPONENT_CANDIDATES = [1, 2, 4, 8, 16, 32];
/** 留出场次：InterHand 中编号能被此数整除的场次（约 1/5）用于选分量个数 */
const HOLDOUT_EVERY = 5;
/** 协方差对角线下限（弧度²）：约 2°，防止几乎不动的自由度方差退化为 0 */
const COVARIANCE_FLOOR = (2 * Math.PI / 180) ** 2;
const EM_ITERATIONS = 100;
/** 起点的手指弯曲程度（各自活动上限的比例），与拟合器的多起点相同 */
const START_CURLS = [0, 0.7];
/** 标定定义差异：交替轮数与每轮使用的手势数 */
const DEFINITION_ROUNDS = 4;
const DEFINITION_SAMPLES = 2000;

const D = ANGLE_COUNT;

// ───────────────────────────── 重定向 ─────────────────────────────

const asset = await loadTestAsset();
const { rig } = asset;
const rest = restLandmarks(rig);
/** 缩放用的刚性尺寸：相邻指根关键点的间距之和（不受手腕关键点定义差异的影响） */
const knuckleSpan = (p: readonly Vector3[]) => p[5].distanceTo(p[9]) + p[9].distanceTo(p[13]) + p[13].distanceTo(p[17]);
const modelSpan = knuckleSpan(rest);

const layout = buildParamLayout();
const pose = createPose(rig);
const worldQ = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
const worldP = Array.from({ length: JOINT_COUNT }, () => new Vector3());
const model = Array.from({ length: LANDMARK_COUNT }, () => new Vector3());
const anchor = new Quaternion();
const q = new Quaternion();
const axis = new Vector3();
const shift = new Vector3();
const segment = new Vector3();
const direction = new Vector3();
let target: Vector3[] = [];
/** 按位置（而非方向）对齐的关键点 */
let byPosition: readonly number[] = [];
/** 当前数据集的标注点相对我们关键点定义的偏移（各关键点所属关节的局部坐标系，米），每个数据集各自标定 */
let definition: Vector3[] = [];

/** 参数与拟合器相同：[相对 anchor 的手腕旋转向量 3, 手腕位置 3, 关节角度…] */
const problem: LeastSquaresProblem = {
  lower: layout.lower,
  upper: layout.upper,
  residualCount: LANDMARK_COUNT * 3,
  residuals: (p, out) => {
    poseFromAngles(rig, p, pose, GLOBAL_PARAMS);
    const angle = Math.hypot(p[0], p[1], p[2]);
    q.identity();
    if (angle > 1e-12) q.setFromAxisAngle(axis.set(p[0] / angle, p[1] / angle, p[2] / angle), angle);
    pose[WRIST].copy(q).multiply(anchor).multiply(rig.localQuaternions[WRIST]);
    forwardKinematics(rig, pose, worldQ, worldP);
    landmarkPositions(worldQ, worldP, model);
    model.forEach((m, i) => m.add(shift.copy(definition[i]).applyQuaternion(worldQ[LANDMARK_JOINTS[i]])));
    // 手腕关键点按位置对齐：平移参数取手腕关节的位置（而非手腕关键点），使手腕关键点的定义差异也体现在残差里
    const origin = worldP[WRIST];
    out[0] = p[3] + model[0].x - origin.x - target[0].x;
    out[1] = p[4] + model[0].y - origin.y - target[0].y;
    out[2] = p[5] + model[0].z - origin.z - target[0].z;
    // 其余各段按方向对齐：模型的一段与标注的同一段同向（长度取模型自己的）。只比方向，标注者与模型的手指比例差异
    // 不会被折成关节角度（按位置对齐时，标注里伸直的手指因各节长短不同，会被解释成近端、远端指间关节各弯十几度，
    // 先验便以为「伸直」就是这样，把真正伸直的手指拉弯）
    // 学拇指时，拇指各点改按位置对齐：要学的是拇指离手掌多远，只比方向时各节的长度差异会累积成拇指尖 1cm 以上的偏差
    for (let i = 1; i < LANDMARK_COUNT; i++) {
      if (byPosition.includes(i)) {
        out[i * 3] = p[3] + model[i].x - origin.x - target[i].x;
        out[i * 3 + 1] = p[4] + model[i].y - origin.y - target[i].y;
        out[i * 3 + 2] = p[5] + model[i].z - origin.z - target[i].z;
        continue;
      }
      segment.subVectors(model[i], model[LANDMARK_PARENT[i]]);
      direction.subVectors(target[i], target[LANDMARK_PARENT[i]]).setLength(segment.length());
      out[i * 3] = segment.x - direction.x;
      out[i * 3 + 1] = segment.y - direction.y;
      out[i * 3 + 2] = segment.z - direction.z;
    }
  },
};

/** 一个手势 → 拟合参数与重定向误差（关键点均方根，米）；返回时 problem 的状态（worldQ、残差）对应最优解 */
function retarget(points: Vector3[], residuals: Float64Array): { params: Float64Array; error: number } {
  // 缩放到模型大小，放到镜头前方（参数约定手腕关键点在 −Z 方向）
  const scale = modelSpan / knuckleSpan(points);
  target = points.map((v) => v.clone().multiplyScalar(scale).add(new Vector3(0, 0, -0.5)));
  fitRotation(
    RIGID_PALM_LANDMARKS.map((i) => rest[i]),
    RIGID_PALM_LANDMARKS.map((i) => target[i]),
    anchor,
  );
  let best = { params: new Float64Array(layout.size), cost: Infinity };
  for (const curl of START_CURLS) {
    const params = new Float64Array(layout.size);
    params.set([target[0].x, target[0].y, target[0].z], 3);
    for (const d of layout.dofs) if (d.kind !== 'opposition') params[d.offset] = curl * layout.upper[d.offset];
    solveLeastSquares(problem, params, 60);
    problem.residuals(params, residuals);
    const cost = residuals.reduce((s, r) => s + r * r, 0);
    if (cost < best.cost) best = { params, cost };
  }
  problem.residuals(best.params, residuals);
  return { params: best.params, error: Math.sqrt(best.cost / LANDMARK_COUNT) };
}

const pointsOf = (flat: number[]) =>
  Array.from({ length: LANDMARK_COUNT }, (_, i) => new Vector3(flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]).multiplyScalar(0.001));
const residuals = new Float64Array(problem.residualCount);
const local = new Vector3();
const inverse = new Quaternion();

/** 标定一个数据集的定义差异：均匀抽取的手势上重定向，把各关键点残差转到所属关节坐标系取平均，从偏移中扣除，交替几轮 */
function calibrateDefinition(poses: number[][]): void {
  definition = Array.from({ length: LANDMARK_COUNT }, () => new Vector3());
  for (let round = 0; round < DEFINITION_ROUNDS; round++) {
    const sums = definition.map(() => new Vector3());
    let count = 0;
    let errorSum = 0;
    for (let n = 0; n < poses.length; n += Math.floor(poses.length / DEFINITION_SAMPLES)) {
      const { error } = retarget(pointsOf(poses[n]), residuals);
      if (error > MAX_RETARGET_ERROR) continue;
      errorSum += error;
      count++;
      sums.forEach((sum, i) => {
        inverse.copy(worldQ[LANDMARK_JOINTS[i]]).invert();
        sum.add(local.set(residuals[i * 3], residuals[i * 3 + 1], residuals[i * 3 + 2]).applyQuaternion(inverse));
      });
    }
    definition.forEach((d, i) => d.addScaledVector(sums[i], -1 / count));
    console.log(`  定义差异第 ${round + 1} 轮：重定向误差平均 ${((errorSum / count) * 1000).toFixed(1)}mm`);
  }
  console.log(`  定义差异（毫米）：${definition.map((d) => `[${d.toArray().map((v) => (v * 1000).toFixed(1)).join(', ')}]`).join(' ')}`);
}

/** 重定向后的手势：关节角度与所属采集场次 */
interface Sample {
  angles: Float64Array;
  capture: number | undefined;
}

/** 重定向一个数据集；positions 为按位置对齐的关键点，其余按方向 */
function retargetDataset({ name, url }: typeof INTERHAND, positions: readonly number[]): Sample[] {
  const raw = JSON.parse(readFileSync(fileURLToPath(url), 'utf8')) as { capture?: number[]; poses: number[][] };
  console.log(`${name}：${raw.poses.length} 个手势${positions.length > 0 ? '（拇指按位置对齐）' : ''}`);
  byPosition = positions;
  calibrateDefinition(raw.poses);
  const samples: Sample[] = [];
  const errors: number[] = [];
  const started = performance.now();
  raw.poses.forEach((flat, n) => {
    const { params, error } = retarget(pointsOf(flat), residuals);
    errors.push(error);
    if (error <= MAX_RETARGET_ERROR) samples.push({ angles: params.slice(GLOBAL_PARAMS), capture: raw.capture?.[n] });
    if (n % 5000 === 0) console.log(`  重定向 ${n}/${raw.poses.length}（${((performance.now() - started) / 1000).toFixed(0)}s）`);
  });
  errors.sort((a, b) => a - b);
  const quantileMm = (f: number) => (errors[Math.floor(f * (errors.length - 1))] * 1000).toFixed(1);
  console.log(`  重定向误差 中位 ${quantileMm(0.5)}mm、90% ${quantileMm(0.9)}mm；保留 ${samples.length}/${raw.poses.length}`);
  return samples;
}

// ───────────────────────────── 高斯混合模型 ─────────────────────────────

interface Component {
  weight: number;
  mean: Float64Array;
  /** 协方差的 Cholesky 因子 L（下三角，行优先）：Σ = L·Lᵀ */
  chol: Float64Array;
  logDet: number;
}

/** 对称正定矩阵的 Cholesky 分解（n×n，下三角，行优先） */
function cholesky(a: Float64Array, n: number): Float64Array {
  const l = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i * n + j];
      for (let k = 0; k < j; k++) sum -= l[i * n + k] * l[j * n + k];
      l[i * n + j] = i === j ? Math.sqrt(sum) : sum / l[j * n + j];
    }
  }
  return l;
}

/** 马氏距离²：解 L·y = x − μ，返回 |y|² */
function mahalanobis(c: Component, x: Float64Array): number {
  const n = c.mean.length;
  const y = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    let v = x[i] - c.mean[i];
    for (let k = 0; k < i; k++) v -= c.chol[i * n + k] * y[k];
    y[i] = v / c.chol[i * n + i];
    sum += y[i] * y[i];
  }
  return sum;
}

const LOG_2PI = Math.log(2 * Math.PI);
/** 各分量的对数（权重 × 概率密度） */
function logDensities(gmm: Component[], x: Float64Array, out: Float64Array): void {
  gmm.forEach((c, k) => (out[k] = Math.log(c.weight) - 0.5 * (x.length * LOG_2PI + c.logDet + mahalanobis(c, x))));
}
function logSumExp(v: Float64Array): number {
  const max = Math.max(...v);
  return max + Math.log(v.reduce((s, x) => s + Math.exp(x - max), 0));
}
const meanLogLikelihood = (gmm: Component[], data: Float64Array[]) => {
  const l = new Float64Array(gmm.length);
  return data.reduce((s, x) => (logDensities(gmm, x, l), s + logSumExp(l)), 0) / data.length;
};

/** 由加权样本求一个分量（权重之和为 total，count 为全部样本数） */
function component(data: Float64Array[], resp: (n: number) => number, total: number, count: number): Component {
  const n = data[0].length;
  const mean = new Float64Array(n);
  data.forEach((x, s) => {
    const r = resp(s);
    for (let i = 0; i < n; i++) mean[i] += r * x[i];
  });
  for (let i = 0; i < n; i++) mean[i] /= total;
  const cov = new Float64Array(n * n);
  data.forEach((x, s) => {
    const r = resp(s);
    if (r < 1e-8) return;
    for (let i = 0; i < n; i++) {
      const di = x[i] - mean[i];
      for (let j = 0; j <= i; j++) cov[i * n + j] += r * di * (x[j] - mean[j]);
    }
  });
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) cov[j * n + i] = cov[i * n + j] /= total;
    cov[i * n + i] += COVARIANCE_FLOOR;
  }
  const chol = cholesky(cov, n);
  let logDet = 0;
  for (let i = 0; i < n; i++) logDet += 2 * Math.log(chol[i * n + i]);
  return { weight: total / count, mean, chol, logDet };
}

/** 固定种子的伪随机数 */
function random(seed: number): () => number {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}

/** EM 拟合 K 个分量的高斯混合模型；初值由 k-means++ 选取的中心硬划分得到 */
function fitGmm(data: Float64Array[], K: number): Component[] {
  const rand = random(7);
  const centers = [data[Math.floor(rand() * data.length)]];
  const dist2 = (a: Float64Array, b: Float64Array) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0);
  while (centers.length < K) {
    const d = data.map((x) => Math.min(...centers.map((c) => dist2(x, c))));
    let pick = rand() * d.reduce((s, v) => s + v, 0);
    centers.push(data[d.findIndex((v) => (pick -= v) <= 0)]);
  }
  const label = data.map((x) => centers.reduce((best, c, k) => (dist2(x, c) < dist2(x, centers[best]) ? k : best), 0));
  let gmm = centers.map((_, k) => {
    const total = label.filter((l) => l === k).length;
    return component(data, (n) => (label[n] === k ? 1 : 0), Math.max(total, 1), data.length);
  });

  const resp = data.map(() => new Float64Array(K));
  let previous = -Infinity;
  for (let it = 0; it < EM_ITERATIONS; it++) {
    let likelihood = 0;
    data.forEach((x, n) => {
      logDensities(gmm, x, resp[n]);
      const norm = logSumExp(resp[n]);
      likelihood += norm;
      for (let k = 0; k < K; k++) resp[n][k] = Math.exp(resp[n][k] - norm);
    });
    likelihood /= data.length;
    gmm = gmm.map((_, k) => component(data, (n) => resp[n][k], Math.max(resp.reduce((s, r) => s + r[k], 0), 1e-9), data.length));
    if (likelihood - previous < 1e-5) break;
    previous = likelihood;
  }
  return gmm;
}

/** 下三角矩阵求逆（n×n，行优先） */
function invertLower(l: Float64Array, n: number): Float64Array {
  const inv = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    inv[i * n + i] = 1 / l[i * n + i];
    for (let j = 0; j < i; j++) {
      let sum = 0;
      for (let k = j; k < i; k++) sum += l[i * n + k] * inv[k * n + j];
      inv[i * n + j] = -sum / l[i * n + i];
    }
  }
  return inv;
}

// ───────────────────────────── 逐手指学习、输出 ─────────────────────────────

const heldOut = ({ capture }: Sample) => capture !== undefined && capture % HOLDOUT_EVERY === 0;
const round = (v: number) => Number(v.toPrecision(6));

// 两组数据都齐备后再开始耗时的重定向。
for (const { name, url } of [INTERHAND, FREIHAND]) {
  if (!existsSync(url)) throw new Error(`Missing ${name} input at ${fileURLToPath(url)}. See bench/README.md#pose-prior.`);
}
const fingerSamples = retargetDataset(INTERHAND, []);
const holdout = fingerSamples.filter(heldOut);
const THUMB_LANDMARKS = [1, 2, 3, 4];
const thumbSamples = [INTERHAND, FREIHAND].flatMap((dataset) => retargetDataset(dataset, THUMB_LANDMARKS));

/**
 * 学习一根手指的高斯混合模型，定义在 [条件, 该手指的自由度] 的联合空间（条件见 handPrior.ts 的 priorCondition）。
 * 四指之间不建联合分布：网站上的手势常是刻意摆出的少见组合（握拳只伸小指、摇滚手势……），
 * 联合分布会把少见组合整体判为不可能，把看得清的伸直手指拉弯；手指内部的联动（远端随近端指间关节屈曲等）照样保留。
 * 拇指只取决于食指、中指整体弯了多少，不涉及具体是哪种组合。
 */
function learnFinger(finger: Finger, samples: Sample[]) {
  const indices = fingerAngles(finger);
  const project = ({ angles }: Sample) => Float64Array.from([...priorCondition(finger, angles), ...indices.map((i) => angles[i])]);
  const train = samples.filter((s) => !heldOut(s)).map(project);
  const heldout = samples.filter(heldOut).map(project);
  const models = COMPONENT_CANDIDATES.map((K) => {
    const components = fitGmm(train, K);
    return { components, score: meanLogLikelihood(components, heldout) };
  });
  const { components } = models.reduce((a, b) => (b.score > a.score ? b : a));
  console.log(`${finger}：${models.map((m) => `${m.components.length} 分量 ${m.score.toFixed(2)}`).join('、')} → 选用 ${components.length}`);
  return {
    finger,
    samples: train.length,
    components: components.map((c) => ({
      weight: round(c.weight),
      mean: Array.from(c.mean, round),
      // 白化矩阵 W = L⁻¹（下三角，行优先）：|W(z−μ)|² 为马氏距离
      whiten: Array.from(invertLower(c.chol, c.mean.length), round),
    })),
  };
}

const fingers = FINGERS.map((finger) => learnFinger(finger, finger === 'thumb' ? thumbSamples : fingerSamples));

const output = {
  source: 'InterHand2.6M (Moon et al., ECCV 2020) train split 3D joint annotations, CC BY-NC 4.0; FreiHAND (Zimmermann et al., ICCV 2019) training 3D keypoints, research use only (thumb only); learned by bench/posePrior.ts',
  dimensions: D,
  fingers,
};
writeFileSync(fileURLToPath(OUTPUT), `${JSON.stringify(output)}\n`);
console.log(`已写入 ${fileURLToPath(OUTPUT)}`);

const pick = random(13);
const benchPoses = Array.from({ length: BENCH_POSES }, () => Array.from(holdout[Math.floor(pick() * holdout.length)].angles, (v) => Number(v.toFixed(4))));
writeFileSync(
  fileURLToPath(HELDOUT_OUTPUT),
  `${JSON.stringify({ source: 'InterHand2.6M (Moon et al., ECCV 2020) train split, held-out captures, CC BY-NC 4.0; joint angles retargeted by bench/posePrior.ts', poses: benchPoses })}\n`,
);
console.log(`已写入 ${fileURLToPath(HELDOUT_OUTPUT)}`);
