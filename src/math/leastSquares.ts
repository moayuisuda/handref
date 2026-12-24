/**
 * 有界非线性最小二乘（Levenberg–Marquardt）：在 lower ≤ θ ≤ upper 内求 min Σ rᵢ(θ)²。
 *
 * 每轮用前向差分求雅可比 J，解阻尼正规方程 (JᵀJ + λ·diag(JᵀJ)) δ = −Jᵀr，越界的分量截断到边界；
 * 代价下降则接受并减小阻尼（更接近高斯-牛顿），否则增大阻尼（更接近梯度下降）重试。
 */
export interface LeastSquaresProblem {
  readonly lower: Float64Array;
  readonly upper: Float64Array;
  readonly residualCount: number;
  residuals(params: Float64Array, out: Float64Array): void;
}

/** 差分步长（相对参数量级） */
const DIFF_STEP = 1e-6;
/** 相对下降量小于此值即认为收敛 */
const TOLERANCE = 1e-9;
const MAX_DAMPING = 1e10;

/** 原地优化 params，返回最终代价 Σ r² */
export function solveLeastSquares(problem: LeastSquaresProblem, params: Float64Array, maxIterations: number): number {
  const n = params.length;
  const m = problem.residualCount;
  const r = new Float64Array(m);
  const rProbe = new Float64Array(m);
  const J = new Float64Array(m * n);
  const JtJ = new Float64Array(n * n);
  const g = new Float64Array(n);
  const A = new Float64Array(n * n);
  const delta = new Float64Array(n);
  const trial = new Float64Array(n);
  const nonzero = new Int32Array(n);

  problem.residuals(params, r);
  let cost = sumOfSquares(r);
  let damping = 1e-3;

  for (let iter = 0; iter < maxIterations && cost > 0; iter++) {
    jacobian(problem, params, r, rProbe, J);

    // JᵀJ 与梯度 g = Jᵀr。每个残差通常只依赖少数参数（如双手联合求解中只依赖一只手），只累加非零列
    JtJ.fill(0);
    g.fill(0);
    for (let i = 0; i < m; i++) {
      const row = i * n;
      let count = 0;
      for (let a = 0; a < n; a++) if (J[row + a] !== 0) nonzero[count++] = a;
      for (let u = 0; u < count; u++) {
        const a = nonzero[u];
        const ja = J[row + a];
        g[a] += ja * r[i];
        for (let v = u; v < count; v++) JtJ[a * n + nonzero[v]] += ja * J[row + nonzero[v]];
      }
    }
    for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) JtJ[a * n + b] = JtJ[b * n + a];

    let accepted = false;
    while (damping < MAX_DAMPING) {
      A.set(JtJ);
      for (let a = 0; a < n; a++) A[a * n + a] += damping * Math.max(JtJ[a * n + a], 1e-9);
      for (let a = 0; a < n; a++) delta[a] = -g[a];
      choleskySolve(A, delta, n);
      for (let a = 0; a < n; a++) trial[a] = Math.min(problem.upper[a], Math.max(problem.lower[a], params[a] + delta[a]));
      problem.residuals(trial, rProbe);
      const trialCost = sumOfSquares(rProbe);
      if (trialCost < cost) {
        const decrease = cost - trialCost;
        params.set(trial);
        r.set(rProbe);
        cost = trialCost;
        damping = Math.max(damping / 3, 1e-12);
        accepted = decrease > TOLERANCE * cost;
        break;
      }
      damping *= 4;
    }
    if (!accepted) break;
  }
  return cost;
}

/** 前向差分雅可比（行主序 m×n）；在上界处向内取差分，保证探测点不越界 */
function jacobian(problem: LeastSquaresProblem, params: Float64Array, r: Float64Array, probe: Float64Array, out: Float64Array) {
  const n = params.length;
  for (let j = 0; j < n; j++) {
    const saved = params[j];
    let h = DIFF_STEP * Math.max(1, Math.abs(saved));
    if (saved + h > problem.upper[j]) h = -h;
    params[j] = saved + h;
    problem.residuals(params, probe);
    params[j] = saved;
    for (let i = 0; i < r.length; i++) out[i * n + j] = (probe[i] - r[i]) / h;
  }
}

/** 原地求解对称正定方程 A·x = b（Cholesky 分解，A 被覆盖，结果写回 b） */
function choleskySolve(A: Float64Array, b: Float64Array, n: number): void {
  for (let j = 0; j < n; j++) {
    let d = A[j * n + j];
    for (let k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
    const l = Math.sqrt(Math.max(d, 1e-300));
    A[j * n + j] = l;
    for (let i = j + 1; i < n; i++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = s / l;
    }
  }
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= A[i * n + k] * b[k];
    b[i] = s / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= A[k * n + i] * b[k];
    b[i] = s / A[i * n + i];
  }
}

function sumOfSquares(v: Float64Array): number {
  let s = 0;
  for (const x of v) s += x * x;
  return s;
}
