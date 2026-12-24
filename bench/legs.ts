import { writeFileSync } from 'node:fs';
import { BufferAttribute, BufferGeometry, Mesh, Scene, Vector3 } from 'three';
import { ConvexHull } from 'three/addons/math/ConvexHull.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { RIB_CUT, lowerFigure, type Figure } from '../src/torso/figures';
import { TORSO_PRESETS, torsoAnglesById, torsoAnglesFromSpec } from '../src/torso/presets';
import { INFLUENCES, LinearBlendSkin } from '../src/torso/skinning';
import { BodyShape } from '../src/torso/bodyShape';
import { createTorsoPose, torsoPoseFromAngles, type TorsoAngles } from '../src/torso/joints';
import { SIDES, limbName, torsoJoint, baseName, createFrames, restFrames, torsoForwardKinematics } from '../src/torso/skeleton';
import { fitLegs } from './legFit';
import { bakeLegs, type LegForm } from './legMesh';

/** 显示的网格比拟合的表面往里收这么多（米）：基本形贴不紧的地方也不会穿出衣服。脚露在外面、踩在地上，不收 */
const INSET = 0.003;
/** legs.json 中各数的小数位（0.1 毫米） */
const DIGITS = 4;

/**
 * 离线生成女款下半身人台（node scripts/fit-legs.mjs）：public/models/legs.glb 为显示的网格（dressForm.ts），
 * src/torso/legs.json 为关节位置与拟合网格的基本形（figures.ts）。拟合时照顾到全部预设姿势，改了预设要重新生成
 */
export async function generate(): Promise<void> {
  const scene = new Scene();
  const poses = TORSO_PRESETS.lower.map(({ id }) => torsoAnglesById(id));
  const form = bakeLegs();
  // 大腿根的碰撞形需要覆盖手动微调到的深屈髋。用屈膝到底、骨盆少后倾的姿态拟合，
  // 显示网格和脚底支撑点仍按实际预设取样。
  const folded = torsoAnglesFromSpec({
    central: { pelvis: { flexion: -14 } },
    both: {
      hip: { forward: 101, sideways: 2.5, rotation: -1 },
      knee: { flexion: 150 },
      ankle: { dorsiflexion: 35 },
    },
  });
  const samples = TORSO_PRESETS.lower.map(({ id }, index) => id === 'squat' ? folded : poses[index]);
  const { data, errors } = fitLegs(form, samples);
  errors.sort((a, b) => a - b);
  console.log('网格离基本形（毫米）1%、50%、99%：', ...[0.01, 0.5, 0.99].map((q) => (errors[Math.floor(q * errors.length)] * 1000).toFixed(1)));
  const figure = lowerFigure(data);
  const geometry = geometryOf(form, figure, poses);
  scene.add(Object.assign(new Mesh(geometry), { name: 'legs' }));
  const legs = { ...data, support: supportPoints(geometry, figure, poses), contours: legContours(geometry, figure) };
  const round = (_: string, value: unknown) => (typeof value === 'number' ? Number(value.toFixed(DIGITS)) : value);
  writeFileSync(new URL('../src/torso/legs.json', import.meta.url), `${JSON.stringify(legs, round)}\n`);
  // GLTFExporter 用浏览器的 FileReader 读出 Blob，Node 没有
  Object.assign(globalThis, { FileReader: BlobReader });
  const glb = (await new GLTFExporter().parseAsync(scene, { binary: true })) as ArrayBuffer;
  writeFileSync(new URL('../public/models/legs.glb', import.meta.url), new Uint8Array(glb));
}

class BlobReader {
  result: ArrayBuffer | null = null;
  onloadend: () => void = () => {};
  async readAsArrayBuffer(blob: Blob): Promise<void> {
    this.result = await blob.arrayBuffer();
    this.onloadend();
  }
}

/**
 * 在所有预设中量一次实际蒙皮后的外露量。固定内收量覆盖不了大腿根等局部曲面，
 * 只在有需要的顶点沿静姿法线进一步内收，保留脚底与人台上沿。
 */
function geometryOf({ positions, normals, index, joints, weights }: LegForm, figure: Figure, poses: TorsoAngles[]): BufferGeometry {
  const skin = new LinearBlendSkin(restFrames(figure), joints, weights);
  const body = new BodyShape(figure);
  const depth = new Float32Array(positions.length / 3).fill(INSET);
  const point = new Float32Array(3);
  for (const angles of poses) {
    const frames = torsoForwardKinematics(torsoPoseFromAngles(angles, createTorsoPose()), createFrames(figure));
    skin.setPose(frames);
    body.setPose(frames);
    for (let v = 0; v < depth.length; v++) {
      const o = v * 3;
      skin.apply(v, positions[o], positions[o + 1], positions[o + 2], false, point, 0);
      if (positions[o + 1] < RIB_CUT.point.y - INSET) {
        depth[v] = Math.max(depth[v], body.distance(point[0], point[1], point[2]) + INSET);
      }
    }
  }
  const inset = positions.map((x, k) => {
    const v = Math.floor(k / 3);
    let foot = 0;
    for (let n = v * INFLUENCES; n < (v + 1) * INFLUENCES; n++) if (baseName(joints[n]) === 'ankle') foot += weights[n];
    return x - normals[k] * depth[v] * (1 - foot);
  });
  // 法线由网页加载时重新计算，不存。
  const geometry = new BufferGeometry();
  geometry.setIndex(new BufferAttribute(Uint16Array.from(index), 1));
  geometry.setAttribute('position', new BufferAttribute(inset, 3));
  geometry.setAttribute('skinIndex', new BufferAttribute(Uint8Array.from(joints), INFLUENCES));
  geometry.setAttribute('skinWeight', new BufferAttribute(packWeights(weights), INFLUENCES, true));
  return geometry;
}

function packWeights(weights: Float32Array): Uint8Array<ArrayBuffer> {
  // 量化后每点的四个权重仍须恰好合为 255，否则骨骼平移时会多出几毫米的误差。
  const packed = Uint8Array.from(weights, (w) => Math.round(w * 255));
  for (let i = 0; i < packed.length; i += INFLUENCES) {
    let sum = 0, largest = i;
    for (let j = i; j < i + INFLUENCES; j++) {
      sum += packed[j];
      if (packed[j] > packed[largest]) largest = j;
    }
    packed[largest] += 255 - sum;
  }
  return packed;
}

/**
 * 由最终显示的蒙皮网格提取承重点。每个姿势还采样略倾斜的地面，覆盖拖动关节时落地点的转移。
 * 保留原顶点的混合权重，深屈膝时髌骨附近的皮肤同时跟着大腿和小腿走。
 */
function supportPoints(geometry: BufferGeometry, figure: Figure, poses: TorsoAngles[]): number[][] {
  const xyz = geometry.getAttribute('position').array;
  const joints = geometry.getAttribute('skinIndex').array;
  const weights = Float32Array.from(geometry.getAttribute('skinWeight').array, (w) => w / 255);
  const skin = new LinearBlendSkin(restFrames(figure), joints, weights);
  const point = new Float32Array(3);
  const keep = new Set<number>();
  for (const pose of poses) {
    skin.setPose(torsoForwardKinematics(torsoPoseFromAngles(pose, createTorsoPose()), createFrames(figure)));
    const extremes = new Map<number, { height: number; v: number }>();
    for (let v = 0; v < xyz.length / 3; v++) {
      const o = 3 * v;
      skin.apply(v, xyz[o], xyz[o + 1], xyz[o + 2], false, point, 0);
      const [x, y, z] = point;
      // 分侧、分段取样，避免脚尖遮住膝盖的支撑点。
      const segment = joints[v * INFLUENCES];
      for (let k = 0; k < 9; k++) {
        const height = y + 0.35 * ((k % 3 - 1) * x + (Math.floor(k / 3) - 1) * z);
        if (height < (extremes.get(segment * 9 + k)?.height ?? Infinity)) extremes.set(segment * 9 + k, { height, v });
      }
    }
    for (const { v } of extremes.values()) keep.add(v);
  }
  return Array.from(keep, (v) => packedSkinPoint(geometry, v));
}

function packedSkinPoint(geometry: BufferGeometry, v: number): number[] {
  const { position, skinIndex, skinWeight } = geometry.attributes;
  const row = Array.from(position.array.slice(v * 3, v * 3 + 3));
  for (let i = v * INFLUENCES; i < (v + 1) * INFLUENCES; i++) {
    if (skinWeight.array[i]) row.push(skinIndex.array[i], skinWeight.array[i] / 255);
  }
  return row;
}

/** 脚和小腿分开取凸包，保留踝关节弯曲的空间。两段共享踝部的过渡带。 */
export function legContours(geometry: BufferGeometry, figure: Figure) {
  const position = geometry.getAttribute('position');
  return SIDES.map((side) => {
    const hip = figure.rest[torsoJoint(limbName('hip', side))];
    const ankle = figure.rest[torsoJoint(limbName('ankle', side))];
    const knee = figure.rest[torsoJoint(limbName('knee', side))];
    const hull = (low: number, high: number, back = -Infinity, front = Infinity) => {
      const points = new Map<Vector3, number>();
      for (let i = 0; i < position.count; i++) {
        const p = new Vector3().fromBufferAttribute(position, i);
        if (p.x * ankle.x > 0 && p.y >= low && p.y <= high && p.z >= back && p.z <= front) points.set(p, i);
      }
      const vertices = new Set<number>();
      for (const { edge } of new ConvexHull().setFromPoints([...points.keys()]).faces) {
        for (const e of [edge, edge.next, edge.prev]) vertices.add(points.get(e.head().point)!);
      }
      return Array.from(vertices, (v) => packedSkinPoint(geometry, v));
    };
    // 大腿根与骨盆相连，本来就会相贴。取到大腿中段，膝踝处重叠覆盖蒙皮过渡带。
    return {
      thigh: hull(knee.y - 0.04, (hip.y + knee.y) / 2),
      shin: hull(ankle.y, knee.y),
      // 将足弓两侧分开，单个凸包会填平足弓内侧的凹陷，导致两脚提前相撞。
      heel: hull(-Infinity, ankle.y + 0.04, -Infinity, ankle.z + 0.08),
      forefoot: hull(-Infinity, ankle.y + 0.04, ankle.z + 0.04),
    };
  });
}
