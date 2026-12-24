import {
  BufferAttribute,
  BufferGeometry,
  Matrix4,
  Object3D,
  Quaternion,
  SkinnedMesh,
  Uint16BufferAttribute,
  Vector3,
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { JOINT_COUNT, JOINTS, PARENT } from './skeleton';
import { refine, subdivision } from '../math/subdivide';

/**
 * 静止姿态（绑定姿态）下的骨架数据，全部按 JOINTS 顺序排列。
 * 「手部空间」指模型骨架根节点的坐标系（模型资产里所有骨骼都直接挂在根节点下）。
 */
export interface RestRig {
  /** 关节在手部空间中的位置 */
  positions: Vector3[];
  /** 关节在手部空间中的朝向 */
  quaternions: Quaternion[];
  /** 相对父关节的局部朝向；手腕即其在手部空间中的朝向 */
  localQuaternions: Quaternion[];
  /** 关节在父关节坐标系中的位置偏移 */
  localOffsets: Vector3[];
  /** 蒙皮用的绑定逆矩阵 */
  boneInverses: Matrix4[];
}

export interface HandAsset {
  /** 右手几何体（左手通过镜像得到） */
  geometry: BufferGeometry;
  rig: RestRig;
}

/** 细分层数：2 层把约 2.3k 三角形提升到约 3.7 万，足够平滑且实时开销很小 */
const SUBDIVISION_LEVELS = 2;
const WELD_PRECISION = 1e5;
const INFLUENCES = 4;

export async function loadHandAsset(url: string): Promise<HandAsset> {
  const gltf = await new GLTFLoader().loadAsync(url);
  return buildHandAsset(gltf.scene);
}

export function buildHandAsset(scene: Object3D, levels = SUBDIVISION_LEVELS): HandAsset {
  let mesh: SkinnedMesh | undefined;
  scene.traverse((o) => {
    if ((o as SkinnedMesh).isSkinnedMesh) mesh = o as SkinnedMesh;
  });
  if (!mesh) throw new Error('手部模型中没有蒙皮网格');

  // 资产中的骨骼顺序与 JOINTS 不一定一致，统一按名字重排
  const assetBones = mesh.skeleton.bones;
  const toJoint = assetBones.map((b) => JOINTS.indexOf(b.name));
  if (toJoint.some((j) => j < 0) || assetBones.length !== JOINT_COUNT) {
    throw new Error('手部模型骨骼与 WebXR 手部关节定义不匹配');
  }
  const byJoint = JOINTS.map((name) => assetBones.findIndex((b) => b.name === name));

  return {
    rig: buildRestRig(
      byJoint.map((i) => assetBones[i].position.clone()),
      byJoint.map((i) => assetBones[i].quaternion.clone()),
      byJoint.map((i) => mesh!.skeleton.boneInverses[i].clone()),
    ),
    geometry: buildSmoothGeometry(mesh.geometry, toJoint, levels),
  };
}

/** 由各关节在手部空间中的静止位姿建立骨架数据（局部偏移、局部朝向） */
export function buildRestRig(positions: Vector3[], quaternions: Quaternion[], boneInverses: Matrix4[]): RestRig {
  const localQuaternions = quaternions.map((q, i) => {
    const p = PARENT[i];
    return p < 0 ? q.clone() : quaternions[p].clone().invert().multiply(q);
  });
  const localOffsets = positions.map((pos, i) => {
    const p = PARENT[i];
    if (p < 0) return pos.clone();
    const inv = quaternions[p].clone().invert();
    return pos.clone().sub(positions[p]).applyQuaternion(inv);
  });
  return { positions, quaternions, localQuaternions, localOffsets, boneInverses };
}

/**
 * 焊接 UV 接缝处的重复顶点 → Loop 细分 → 重新计算法线与前 4 个最大蒙皮权重。
 * 每个顶点的数据向量为 [x, y, z, w_0 … w_24]（按关节下标展开的稠密权重）。
 */
function buildSmoothGeometry(source: BufferGeometry, toJoint: number[], levels: number): BufferGeometry {
  const pos = source.getAttribute('position');
  const skinIndex = source.getAttribute('skinIndex');
  const skinWeight = source.getAttribute('skinWeight');
  const dim = 3 + JOINT_COUNT;

  // 焊接：位置相同的顶点合并（接缝两侧的顶点权重相同，取首个即可）
  const weld = new Map<string, number>();
  const remap = new Uint32Array(pos.count);
  const welded: number[] = [];
  for (let v = 0; v < pos.count; v++) {
    const key = [pos.getX(v), pos.getY(v), pos.getZ(v)].map((c) => Math.round(c * WELD_PRECISION)).join(',');
    let id = weld.get(key);
    if (id === undefined) {
      id = weld.size;
      weld.set(key, id);
      const row = new Array<number>(dim).fill(0);
      row[0] = pos.getX(v);
      row[1] = pos.getY(v);
      row[2] = pos.getZ(v);
      for (let k = 0; k < INFLUENCES; k++) {
        row[3 + toJoint[skinIndex.getComponent(v, k)]] += skinWeight.getComponent(v, k);
      }
      welded.push(...row);
    }
    remap[v] = id;
  }

  const srcIndex = source.getIndex()!;
  let index = Uint32Array.from({ length: srcIndex.count }, (_, i) => remap[srcIndex.getX(i)]);
  // 位置与每根骨骼的权重拼成一个向量一起做 Loop 细分：曲面更圆润，权重也平滑过渡，弯曲关节处不会出现折痕
  let data = Float32Array.from(welded);
  for (let l = 0; l < levels; l++) {
    const finer = subdivision(index, data.length / dim);
    data = refine(finer, data, dim);
    index = finer.index;
  }
  return toSkinnedGeometry(index, data, dim);
}

function toSkinnedGeometry(index: Uint32Array, data: Float32Array, dim: number): BufferGeometry {
  const count = data.length / dim;
  const positions = new Float32Array(count * 3);
  const joints = new Uint16Array(count * INFLUENCES);
  const weights = new Float32Array(count * INFLUENCES);

  const order = Array.from({ length: JOINT_COUNT }, (_, j) => j);
  for (let v = 0; v < count; v++) {
    const base = v * dim;
    positions.set(data.subarray(base, base + 3), v * 3);

    // 取权重最大的 4 根骨骼并归一化
    const w = data.subarray(base + 3, base + dim);
    const top = order.slice().sort((a, b) => w[b] - w[a]).slice(0, INFLUENCES);
    const sum = top.reduce((s, j) => s + w[j], 0);
    top.forEach((j, k) => {
      joints[v * INFLUENCES + k] = j;
      weights[v * INFLUENCES + k] = w[j] / sum;
    });
  }

  const geometry = new BufferGeometry();
  geometry.setIndex(new BufferAttribute(index, 1));
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute(joints, INFLUENCES));
  geometry.setAttribute('skinWeight', new BufferAttribute(weights, INFLUENCES));
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  return geometry;
}
