import { readFileSync } from 'node:fs';
import { MathUtils, Matrix4, Quaternion, Vector3 } from 'three';
import { clipMesh } from '../src/math/clip';
import { vertexNormals } from '../src/math/normals';
import { LOWER_SPINE, RIB_CUT } from '../src/torso/figures';
import { SIDES, limbName, torsoJoint, type LegJoint } from '../src/torso/skeleton';
import { INFLUENCES } from '../src/torso/skinning';
import { roundForefeet } from './forefoot';

/**
 * 下半身人台的网格，取自 MakeHuman 的人体（CC0，https://github.com/makehumancommunity/makehuman），各族裔青年女性的平均体型。
 * 原始数据放在 bench/data/makehuman/（不入库）：data/3dobjs/base.obj、data/rigs/default.mhskel 与 default_weights.mhw、
 * data/targets/macrodetails/{caucasian,asian,african}-female-young.target 和同目录的 universal-female-young-averagemuscle-minweight.target
 */
const DATA = new URL('./data/makehuman/', import.meta.url);
const read = (name: string) => readFileSync(new URL(name, DATA), 'utf8');
const ORIGINS = ['caucasian', 'asian', 'african'];

/** 髋关节离地的高度（米）：与上半身人台的骨盆一致 */
const HIP_HEIGHT = 0.9;
/** 静姿的站距（米）：膝踝靠拢，仍给两脚之间留出空隙。 */
const STANCE = { knee: 0.13, ankle: 0.1 };
const TOE_OUT = 0.1;
/** 只取这个高度以下的躯干（米）：人台在肋骨下平切，多留一些由切面切掉 */
const TOP = 1.24;

export interface LegForm {
  positions: Float32Array;
  normals: Float32Array;
  index: Uint32Array;
  joints: Uint16Array;
  weights: Float32Array;
  /** 右侧各关节的静止位置 */
  rest: Record<LegJoint, Vector3>;
}

/** MakeHuman 的骨骼 → 人台的骨架；手臂、头部的骨骼不要 */
function boneJoint(name: string): number | null {
  if (/^(root|spine|pelvis)/.test(name)) return torsoJoint('pelvis');
  const side = name.endsWith('.R') ? 'right' : 'left';
  if (name.startsWith('upperleg')) return torsoJoint(limbName('hip', side));
  if (name.startsWith('lowerleg')) return torsoJoint(limbName('knee', side));
  if (/^(foot|toe)/.test(name)) return torsoJoint(limbName('ankle', side));
  return null;
}

/** 读出一种体型的网格，摆成人台的静止姿态：双腿对称承重，脚掌平踩 */
export function bakeLegs(): LegForm {
  const { points, faces } = readMesh();
  const applyTarget = (file: string, weight: number) => {
    for (const line of read(file).split('\n')) {
      if (!line || line.startsWith('#')) continue;
      const [i, x, y, z] = line.trim().split(/\s+/).map(Number);
      points[i].addScaledVector(p.set(x, y, z), weight);
    }
  };
  for (const origin of ORIGINS) applyTarget(`${origin}-female-young.target`, 1 / ORIGINS.length);
  // 在定位关节前混入 MakeHuman 的成年女性纤细体型，保留原有肌肉量，骨架、蒙皮与碰撞体共用同一网格。
  applyTarget('universal-female-young-averagemuscle-minweight.target', 0.68);
  const { bones, joints: markers } = JSON.parse(read('default.mhskel')) as { bones: Record<string, { head: string; tail: string }>; joints: Record<string, number[]> };
  const marker = (bone: string, end: 'head' | 'tail') => {
    const ids = markers[bones[bone][end]];
    return ids.reduce((sum, i) => sum.add(points[i]), new Vector3()).divideScalar(ids.length);
  };
  const table = JSON.parse(read('default_weights.mhw')).weights as Record<string, [number, number][]>;
  const skin = points.map(() => new Map<number, number>());
  for (const [bone, list] of Object.entries(table)) {
    const joint = boneJoint(bone);
    if (joint !== null) for (const [i, w] of list) skin[i].set(joint, (skin[i].get(joint) ?? 0) + w);
  }
  const part = faces.filter((face) => face.every((i) => [...skin[i].values()].reduce((a, b) => a + b, 0) > 0.5));
  const used = [...new Set(part.flat())];

  // 髋关节放到 z = 0、离地 HIP_HEIGHT；原始单位为分米
  const hip = marker('upperleg01.R', 'head');
  const scale = HIP_HEIGHT / (hip.y - Math.min(...used.map((i) => points[i].y)));
  const place = new Matrix4().makeScale(scale, scale, scale).setPosition(0, HIP_HEIGHT - hip.y * scale, -hip.z * scale);
  for (const q of points) q.applyMatrix4(place);
  const at = { hip: marker('upperleg01.R', 'head'), knee: marker('lowerleg01.R', 'head'), ankle: marker('foot.R', 'head'), toe: marker('toe2-1.R', 'head') };

  // 分开摆大腿、小腿，保持两段骨长和膝盖的前后位置。脚只绕竖轴转，脚底始终平放。
  const heading = Math.atan2(-(at.toe.x - at.ankle.x), at.toe.z - at.ankle.z);
  const turn = new Quaternion().setFromAxisAngle(UP, heading - TOE_OUT);
  const about = (centre: Vector3, to: Vector3, q: Quaternion) => new Matrix4().makeRotationFromQuaternion(q).setPosition(to.clone().sub(centre.clone().applyQuaternion(q)));
  const placeBone = (root: Vector3, end: Vector3, origin: Vector3, spacing: number) => {
    const axis = end.clone().sub(root).applyQuaternion(turn);
    const x = -spacing / 2 - origin.x;
    const target = new Vector3(x, -Math.sqrt(axis.lengthSq() - x * x - axis.z ** 2), axis.z);
    const rotation = new Quaternion().setFromUnitVectors(axis.normalize(), target.normalize()).multiply(turn);
    const matrix = about(root, origin, rotation);
    return { matrix, end: end.clone().applyMatrix4(matrix) };
  };
  const thigh = placeBone(at.hip, at.knee, at.hip, STANCE.knee);
  const shin = placeBone(at.knee, at.ankle, thigh.end, STANCE.ankle);
  const ankle = shin.end;
  const footMatrix = about(at.ankle, ankle, turn);
  const flipped = (m: Matrix4) => new Matrix4().makeScale(-1, 1, 1).multiply(m).multiply(new Matrix4().makeScale(-1, 1, 1));
  const move = new Map<number, Matrix4>([[torsoJoint('pelvis'), new Matrix4()]]);
  for (const side of SIDES) {
    const of = (m: Matrix4) => (side === 'right' ? m : flipped(m));
    move.set(torsoJoint(limbName('hip', side)), of(thigh.matrix));
    move.set(torsoJoint(limbName('knee', side)), of(shin.matrix));
    move.set(torsoJoint(limbName('ankle', side)), of(footMatrix));
  }
  const id = new Map(used.map((i, k) => [i, k]));
  const positions = new Float32Array(used.length * 3), joints = new Uint16Array(used.length * INFLUENCES), weights = new Float32Array(used.length * INFLUENCES);
  used.forEach((i, k) => {
    const top = [...skin[i]].sort((a, b) => b[1] - a[1]).slice(0, INFLUENCES);
    const sum = top.reduce((s, [, w]) => s + w, 0);
    const moved = new Vector3();
    top.forEach(([joint, w], n) => {
      joints[k * INFLUENCES + n] = joint;
      weights[k * INFLUENCES + n] = w / sum;
      moved.addScaledVector(p.copy(points[i]).applyMatrix4(move.get(joint)!), w / sum);
    });
    moved.toArray(positions, k * 3);
  });
  const lowest = positions.reduce((low, y, n) => (n % 3 === 1 ? Math.min(low, y) : low), Infinity);
  // 转动后脚底的高度略有变化：腿的长短不动，整体落回地面
  for (let n = 1; n < positions.length; n += 3) positions[n] -= lowest;
  const down = (v: Vector3) => v.setY(v.y - lowest);
  const quads = part.map((face) => face.map((i) => id.get(i)!)).filter((face) => face.some((v) => positions[v * 3 + 1] < TOP));
  const mesh = roundForefeet(quads, { positions, joints, weights });
  smoothForm(mesh.positions, mesh.index, (v) => {
    const y = mesh.positions[3 * v + 1];
    // 平顺脚背与前掌接缝，在脚底和小腿处渐退，保留承重点。
    if (y < 0.14) return 0.35 * MathUtils.smoothstep(y, 0, 0.016) * (1 - MathUtils.smoothstep(y, 0.08, 0.14));
    return mesh.joints[v * INFLUENCES] === torsoJoint('pelvis') ? mesh.weights[v * INFLUENCES] : 0;
  });
  const lower = cutTop(mesh);
  // MakeHuman 的脊柱原先全部合并到骨盆。腰线上方把权重连续交给胸廓，前屈时腰带仍贴着髋部。
  for (let v = 0; v < lower.positions.length / 3; v++) {
    const y = lower.positions[3 * v + 1];
    if (y <= LOWER_SPINE.y) continue;
    const o = v * INFLUENCES;
    const bend = MathUtils.smoothstep(y, LOWER_SPINE.y, RIB_CUT.point.y);
    lower.joints[o] = torsoJoint('pelvis');
    lower.joints[o + 1] = torsoJoint('chest');
    lower.weights[o] = 1 - bend;
    lower.weights[o + 1] = bend;
  }
  return {
    ...lower,
    rest: { hip: down(at.hip), knee: down(thigh.end), ankle: down(ankle), toe: down(at.toe.applyMatrix4(footMatrix)) },
  };
}

/** 用 Taubin 平滑躯干与脚部，share 给出各点受影响的程度 */
function smoothForm(positions: Float32Array, index: Uint32Array, share: (v: number) => number): void {
  const around = Array.from({ length: positions.length / 3 }, () => new Set<number>());
  for (let t = 0; t < index.length; t += 3) {
    for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
      around[index[t + a]].add(index[t + b]);
      around[index[t + b]].add(index[t + a]);
    }
  }
  for (let round = 0; round < SMOOTHING.rounds * 2; round++) {
    const before = positions.slice(), step = SMOOTHING.steps[round % 2];
    around.forEach((ring, v) => {
      if (ring.size === 0 || positions[v * 3 + 1] > TOP - 0.03) return;
      for (let k = 0; k < 3; k++) {
        const mean = [...ring].reduce((sum, u) => sum + before[u * 3 + k], 0) / ring.size;
        positions[v * 3 + k] += (mean - before[v * 3 + k]) * step * share(v);
      }
    });
  }
}
const SMOOTHING = { rounds: 150, steps: [0.6, -0.61] };

/** 在肋骨下平切、封口 */
function cutTop({ positions, index, joints, weights }: Pick<LegForm, 'positions' | 'index' | 'joints' | 'weights'>): Omit<LegForm, 'rest'> {
  const normals = new Float32Array(positions.length);
  vertexNormals(positions, index, normals);
  const at = new Map<string, number>();
  for (let v = 0; v < positions.length / 3; v++) at.set(positions.subarray(v * 3, v * 3 + 3).join(), v);
  const cut = clipMesh({ positions, normals, index }, RIB_CUT);
  const n = cut.positions.length / 3;
  const out = { joints: new Uint16Array(n * INFLUENCES), weights: new Float32Array(n * INFLUENCES) };
  for (let v = 0; v < n; v++) {
    const from = at.get(cut.positions.subarray(v * 3, v * 3 + 3).join());
    // 切口上新增的点只随骨盆
    if (from === undefined) out.weights[v * INFLUENCES] = 1;
    else for (let k = 0; k < INFLUENCES; k++) {
      out.joints[v * INFLUENCES + k] = joints[from * INFLUENCES + k];
      out.weights[v * INFLUENCES + k] = weights[from * INFLUENCES + k];
    }
  }
  return { ...cut, ...out };
}

function readMesh(): { points: Vector3[]; faces: number[][] } {
  const points: Vector3[] = [], faces: number[][] = [];
  let group = '';
  for (const line of read('base.obj').split('\n')) {
    const [kind, ...rest] = line.trim().split(/\s+/);
    if (kind === 'v') points.push(new Vector3(...rest.map(Number)));
    else if (kind === 'g') group = rest[0];
    else if (kind === 'f' && group === 'body') faces.push(rest.map((corner) => parseInt(corner) - 1));
  }
  return { points, faces };
}

const UP = new Vector3(0, 1, 0);
const p = new Vector3();
