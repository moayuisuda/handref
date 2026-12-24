import { MathUtils } from 'three';
import { limbName, torsoJoint } from '../src/torso/skeleton';
import { INFLUENCES } from '../src/torso/skinning';
import type { LegForm } from './legMesh';

/** 从跖骨处接到圆头。截面按 MakeHuman 静姿前掌的轮廓取样，外侧先收，内侧保留脚尖长度。
 * 每行是前后位置、距中线、半宽、底高、顶高（米）。 */
const SECTIONS = [
  [0.126, 0.071, 0.046, 0.001, 0.036],
  [0.143, 0.071, 0.044, 0, 0.030],
  [0.158, 0.068, 0.041, 0, 0.026],
  [0.172, 0.064, 0.035, 0.001, 0.024],
  [0.183, 0.059, 0.026, 0.003, 0.022],
  [0.190, 0.056, 0.015, 0.006, 0.019],
] as const;
const CUT_Z = 0.108;

/** 在四边形网格上截取两脚各自的横截面。截面边和前掌共用顶点，随踝转动。 */
export function roundForefeet(faces: number[][], mesh: Pick<LegForm, 'positions' | 'joints' | 'weights'>) {
  const xyz = [...mesh.positions];
  const index: number[] = [];
  const add = (x: number, y: number, z: number) => xyz.push(x, y, z) / 3 - 1;
  const edges = new Map<number, number[]>(), tips = new Map<number, number>();
  const rail = (a: number, b: number) => {
    const key = a * mesh.positions.length + b;
    if (edges.has(key)) return edges.get(key)!;
    const t = MathUtils.inverseLerp(xyz[3 * a + 2], xyz[3 * b + 2], CUT_Z);
    const x = MathUtils.lerp(xyz[3 * a], xyz[3 * b], t), y = MathUtils.lerp(xyz[3 * a + 1], xyz[3 * b + 1], t);
    const sign = Math.sign(x);
    const row = [add(x, y, CUT_Z)];
    // 沿切口的径向映射到各截面的超椭圆，掌底平缓，两侧圆滑。
    const [, mid, radius] = SECTIONS[0];
    const u = (Math.abs(x) - mid) / radius, v = (y - 0.022) / 0.022;
    const r = (Math.abs(u) ** 3 + Math.abs(v) ** 3) ** (1 / 3);
    for (const [z, center, width, bottom, top] of SECTIONS) {
      const height = MathUtils.lerp(bottom, top, (1 + v / r) / 2);
      row.push(add(sign * (center + width * u / r), height, z));
    }
    if (!tips.has(sign)) tips.set(sign, add(sign * 0.055, 0.012, 0.194));
    row.push(tips.get(sign)!);
    edges.set(key, row);
    return row;
  };
  const ankles = new Set([torsoJoint('ankle-left'), torsoJoint('ankle-right')]);
  const distal = (i: number) => xyz[3 * i + 2] > CUT_Z && ankles.has(mesh.joints[i * INFLUENCES]);
  for (const face of faces) {
    const polygon: number[] = [];
    let from: number[] | undefined, to: number[] | undefined;
    for (let i = 0; i < face.length; i++) {
      const a = face[i], b = face[(i + 1) % face.length];
      const outside = distal(a);
      if (!outside) polygon.push(a);
      if (outside === distal(b)) continue;
      const row = outside ? rail(b, a) : rail(a, b);
      if (outside) to = row;
      else from = row;
      polygon.push(row[0]);
    }
    for (let i = 2; i < polygon.length; i++) index.push(polygon[0], polygon[i - 1], polygon[i]);
    // 沿切口反向缝合相邻两列，最前端收成一个共用的尖点。
    if (!from || !to) continue;
    for (let k = 0; k < from.length - 1; k++) {
      index.push(to[k], from[k], from[k + 1]);
      if (from[k + 1] !== to[k + 1]) index.push(to[k], from[k + 1], to[k + 1]);
    }
  }
  const joints = new Uint16Array(xyz.length / 3 * INFLUENCES), weights = new Float32Array(joints.length);
  joints.set(mesh.joints);
  weights.set(mesh.weights);
  for (let v = mesh.positions.length / 3; v < xyz.length / 3; v++) {
    joints[v * INFLUENCES] = torsoJoint(limbName('ankle', xyz[3 * v] < 0 ? 'right' : 'left'));
    weights[v * INFLUENCES] = 1;
  }
  return { positions: Float32Array.from(xyz), joints, weights, index: Uint32Array.from(index) };
}
