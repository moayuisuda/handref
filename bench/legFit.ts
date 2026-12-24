import { Vector3 } from 'three';
import { solveLeastSquares } from '../src/math/leastSquares';
import { BodyShape } from '../src/torso/bodyShape';
import { RIB_CUT, lowerFigure, type LegData, type LegShape } from '../src/torso/figures';
import { createTorsoPose, torsoPoseFromAngles, type TorsoAngles } from '../src/torso/joints';
import { LinearBlendSkin } from '../src/torso/skinning';
import { createFrames, restFrames, torsoForwardKinematics } from '../src/torso/skeleton';
import type { LegForm } from './legMesh';

const v = (x: number, y: number, z: number) => new Vector3(x, y, z);
const ellipsoid = (joint: LegShape['joint'], central: boolean, blend: number, c: Vector3, r: Vector3, cut = false): LegShape => ({ joint, central, blend, cut, kind: 'ellipsoid', numbers: [...c, ...r] });
const cone = (joint: LegShape['joint'], central: boolean, blend: number, a: Vector3, b: Vector3, r1: number, r2: number): LegShape => ({ joint, central, blend, cut: false, kind: 'cone', numbers: [...a, ...b, r1, r2] });

/** 基本形的排法：躯干四个，每侧十一个。rest 为右腿各关节的位置 */
const templates = ({ hip, knee, ankle }: LegForm['rest']): LegShape[] => {
  const from = (joint: Vector3, x: number, y: number, z: number) => v(x, y, z).add(joint);
  return [
    ellipsoid('pelvis', true, 0, v(0, 0.9, 0), v(0.16, 0.12, 0.1)),
    ellipsoid('pelvis', true, 0.05, v(0, 0.98, 0), v(0.15, 0.12, 0.1)),
    ellipsoid('pelvis', true, 0.05, v(0, 1.07, 0), v(0.13, 0.12, 0.09)),
    ellipsoid('chest', true, 0.06, v(0, 1.22, 0), v(0.13, 0.15, 0.095), true),
    // 臀
    ellipsoid('pelvis', false, 0.04, v(-0.07, 0.88, -0.05), v(0.08, 0.09, 0.08)),
    // 大腿根由上段和内侧肌肉共同覆盖，屈髋时一起转动，避免在骨盆下方重复占位。
    cone('hip', false, 0.04, from(hip, 0, -0.03, 0), from(hip, 0, -0.2, 0.01), 0.085, 0.075),
    cone('hip', false, 0.04, from(hip, 0, -0.2, 0.01), from(knee, 0, 0.02, 0), 0.075, 0.052),
    ellipsoid('hip', false, 0.04, from(hip, 0.03, -0.12, 0), v(0.055, 0.12, 0.07)),
    // 膝与小腿、腿肚
    cone('knee', false, 0.03, from(knee, 0, -0.02, 0), from(knee, 0, -0.2, -0.01), 0.05, 0.045),
    cone('knee', false, 0.03, from(knee, 0, -0.2, -0.01), from(ankle, 0, 0.02, 0), 0.045, 0.034),
    ellipsoid('knee', false, 0.03, from(knee, 0, -0.13, -0.025), v(0.05, 0.1, 0.045)),
    // 脚：脚跟、脚底、脚背、脚掌与脚趾
    ellipsoid('ankle', false, 0.03, v(ankle.x, 0.037, ankle.z - 0.025), v(0.032, 0.037, 0.042)),
    cone('ankle', false, 0.03, v(ankle.x, 0.029, ankle.z - 0.02), v(ankle.x - 0.01, 0.026, ankle.z + 0.09), 0.029, 0.026),
    cone('ankle', false, 0.03, from(ankle, 0, 0, 0), v(ankle.x - 0.008, 0.034, ankle.z + 0.1), 0.034, 0.026),
    ellipsoid('ankle', false, 0.025, v(ankle.x - 0.012, 0.022, ankle.z + 0.13), v(0.045, 0.022, 0.06)),
  ];
};

/** 取样的间距（米）；拟合的轮数 */
const SAMPLE = 0.022;
const ROUNDS = 30;
/** 各基本形离初值最多移动多远（米）、粗细变到几倍，与留在初值附近的力度：放得太开，个别基本形会缩成薄片藏在别的里面 */
const SHIFT = 0.05;
/** 腿段圆锥台沿前后方向允许的偏移（米）。两段自由错开时，端球会从交叠区顶出大腿前侧或小腿后侧。 */
const LEG_DEPTH_SHIFT = 0.016;
const RADIUS = [0.78, 1.35];
const HOLD = 0.5;
/** 网格露在基本形外面比陷在里面更糟：布贴着基本形，露出来的人台会穿出衣服 */
const OUTSIDE = 5;

/**
 * 用基本形拟合网格：各个姿势下网格（蒙皮后）的顶点都落在基本形合并的表面上。布料的碰撞、衣服的版型用的是这组基本形。
 * errors：各姿势下取样点离表面的距离（米，正的在外面）
 */
export function fitLegs(form: LegForm, poses: TorsoAngles[]): { data: LegData; errors: number[] } {
  const { hip, knee, ankle, toe } = form.rest;
  const joints: LegData['joints'] = { hip: [...hip], knee: [...knee], ankle: [...ankle], toe: [...toe] };
  const layout = templates(form.rest);
  const dataOf = (values: ArrayLike<number>): LegData => {
    let o = 0;
    return { joints, shapes: layout.map((shape) => ({ ...shape, numbers: shape.numbers.map(() => values[o++]) })) };
  };

  // 均匀取样。坐下时两腿的屈曲和外展角度不同，左右都取
  const taken = new Set<string>(), samples: number[] = [];
  for (let i = 0; i < form.positions.length / 3; i++) {
    const [x, y, z] = form.positions.subarray(i * 3, i * 3 + 3);
    const cell = [x, y, z].map((c) => Math.floor(c / SAMPLE)).join();
    if (y > RIB_CUT.point.y - 0.005 || taken.has(cell)) continue;
    taken.add(cell);
    samples.push(i);
  }
  const start = Float64Array.from(layout.flatMap((shape) => shape.numbers));
  const first = lowerFigure(dataOf(start));
  const skin = new LinearBlendSkin(restFrames(first), form.joints, form.weights);
  const posed = poses.map((angles) => {
    const frames = torsoForwardKinematics(torsoPoseFromAngles(angles, createTorsoPose()), createFrames(first));
    skin.setPose(frames);
    const x = new Float32Array(samples.length * 3);
    samples.forEach((i, k) => skin.apply(i, form.positions[i * 3], form.positions[i * 3 + 1], form.positions[i * 3 + 2], false, x, k * 3));
    return { frames, x };
  });
  const distances = (values: ArrayLike<number>, out: Float64Array | number[]) => {
    const body = new BodyShape(lowerFigure(dataOf(values)));
    let n = 0;
    for (const { frames, x } of posed) {
      body.setPose(frames);
      for (let k = 0; k < x.length; k += 3) out[n++] = body.distance(x[k], x[k + 1], x[k + 2]);
    }
  };

  const count = samples.length * posed.length;
  const fitted = start.slice();
  const shift = layout.flatMap(({ kind, central, numbers, joint }) => {
    const legAxis = kind === 'cone' && (joint === 'hip' || joint === 'knee');
    return numbers.map((_, k) => {
      if (k >= (kind === 'cone' ? 6 : 3)) return null; // 半径按比例约束
      if (central && k === 0) return 0;
      return legAxis && k % 3 === 2 ? LEG_DEPTH_SHIFT : SHIFT;
    });
  });
  solveLeastSquares(
    {
      lower: start.map((s, k) => (shift[k] === null ? s * RADIUS[0] : s - shift[k])),
      upper: start.map((s, k) => (shift[k] === null ? s * RADIUS[1] : s + shift[k])),
      residualCount: count + start.length,
      residuals(values, out) {
        distances(values, out);
        for (let k = 0; k < count; k++) out[k] *= out[k] > 0 ? OUTSIDE : 1;
        // 看不出差别的方向上留在初值附近
        values.forEach((value, k) => (out[count + k] = (value - start[k]) * HOLD));
      },
    },
    fitted,
    ROUNDS,
  );
  const data = dataOf(fitted);
  // 跪坐时脚底朝上，会顶住裙摆。脚部网格没有内收，前掌要包住采样点之间的脚尖。
  // 由模板确定前掌，拟合后的脚跟中心也可能越过踝关节。
  const toes = layout.findIndex(({ joint, kind, numbers }) => joint === 'ankle' && kind === 'ellipsoid' && numbers[2] > ankle.z);
  encloseToes(data.shapes[toes], form.positions);
  const errors: number[] = [];
  distances(data.shapes.flatMap((shape) => shape.numbers), errors);
  return { data, errors };
}

/** 固定脚背高度，求出能包住前脚掌底面所有顶点的最小扩张量。左右脚共用镜像的碰撞体。 */
function encloseToes(toes: LegShape, positions: Float32Array): void {
  const [x, y, z, rx, ry, rz] = toes.numbers;
  let margin = 0;
  for (let i = 0; i < positions.length; i += 3) {
    const [px, py, pz] = positions.subarray(i, i + 3);
    if (pz < z || py > y) continue;
    const outside = (m: number) => Math.hypot(
      (Math.abs(px) + x) / (rx + m), (py - y + m / 2) / (ry + m / 2), (pz - z) / (rz + m / 2),
    ) > 1;
    if (!outside(margin)) continue;
    let lo = margin, hi = Math.hypot(px, py, pz) * 2;
    while (hi - lo > 0.00001) {
      const mid = (lo + hi) / 2;
      if (outside(mid)) lo = mid;
      else hi = mid;
    }
    margin = hi;
  }
  toes.numbers = [x, y - margin / 2, z, rx + margin, ry + margin / 2, rz + margin / 2];
}
