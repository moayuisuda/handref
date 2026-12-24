import { Box3, BufferAttribute, BufferGeometry, Color, Matrix3, Matrix4, Uint16BufferAttribute, Vector3 } from 'three';
import { surfaceNets, type DistanceField } from '../math/surfaceNets';
import type { RestRig } from './HandAsset';

/**
 * 由零件拼成的手模（球关节手、块面手）共用的工具：每个零件是在某根骨骼坐标系中建模的距离场，
 * 用 Surface Nets 网格化后变换到手部空间、合并成一个蒙皮几何体。
 */

/** 一个零件：在 frame 坐标系中建模的距离场，及其表面顶点的蒙皮权重 */
export interface Part {
  field: DistanceField;
  bounds: Box3;
  /** 网格化的采样间距（米） */
  cell: number;
  /** 零件坐标 → 手部空间（静止姿态） */
  frame: Matrix4;
  /** 零件坐标中一点的蒙皮权重 [关节, 权重]，权重和为 1 */
  skin: (p: Vector3) => [number, number][];
  /** 零件的颜色（写入顶点色）；一个手模的零件要么都有颜色，要么都没有 */
  color?: Color;
}

/** 骨骼坐标系 → 手部空间（静止姿态） */
export const restFrame = (rig: RestRig, joint: number) => rig.boneInverses[joint].clone().invert();

/** 刚性绑定到一根骨骼、在该骨骼坐标系中建模的零件 */
export function rigidPart(rig: RestRig, joint: number, field: DistanceField, bounds: Box3, cell: number, color?: Color): Part {
  return { field, bounds, cell, frame: restFrame(rig, joint), skin: () => [[joint, 1]], color };
}

export function boxAround(center: Vector3, r: number): Box3 {
  return new Box3(center.clone().subScalar(r), center.clone().addScalar(r));
}

/** 一根掌骨：关节序号与轴线两端（手腕坐标系） */
export interface Metacarpal {
  meta: number;
  heel: Vector3;
  head: Vector3;
}

/**
 * 手掌的蒙皮：按到各掌骨轴线的距离做高斯混合（只看相对距离，离最近掌骨越远权重越小），
 * 握拳时手掌随无名指、小指掌骨略微收拢。falloff 为权重衰减的尺度（米）。
 */
export function palmSkin(bones: readonly Metacarpal[], falloff: number): (p: Vector3) => [number, number][] {
  const scratch = new Vector3();
  return (p) => {
    const distances = bones.map((b) => distanceToSegment(p, b.heel, b.head, scratch));
    const nearest = Math.min(...distances);
    const weights = distances.map((d) => Math.exp(-(((d - nearest) / falloff) ** 2)));
    const sum = weights.reduce((a, b) => a + b, 0);
    return bones.map((b, i) => [b.meta, weights[i] / sum]);
  };
}

/**
 * 两组蒙皮权重按 t 混合（t = 0 全是 from，t = 1 全是 to）。
 * 每个顶点最多受 INFLUENCES 根骨骼影响：只保留权重最大的几根，再归一化。
 */
export function blendSkin(from: [number, number][], to: [number, number][], t: number): [number, number][] {
  const merged = new Map<number, number>();
  for (const [joint, w] of from) merged.set(joint, (merged.get(joint) ?? 0) + w * (1 - t));
  for (const [joint, w] of to) merged.set(joint, (merged.get(joint) ?? 0) + w * t);
  const kept = [...merged].sort((a, b) => b[1] - a[1]).slice(0, INFLUENCES);
  const sum = kept.reduce((s, [, w]) => s + w, 0);
  return kept.map(([joint, w]) => [joint, w / sum]);
}

function distanceToSegment(p: Vector3, a: Vector3, b: Vector3, scratch: Vector3): number {
  const ab = scratch.copy(b).sub(a);
  const t = Math.min(Math.max(p.clone().sub(a).dot(ab) / ab.lengthSq(), 0), 1);
  return p.distanceTo(ab.multiplyScalar(t).add(a));
}

const INFLUENCES = 4;

/** 各零件网格化后变换到手部空间，合并为一个蒙皮几何体；零件有颜色时附带顶点色（color 属性） */
export function mergeParts(parts: readonly Part[]): BufferGeometry {
  const colored = parts.filter((part) => part.color).length;
  if (colored !== 0 && colored !== parts.length) throw new Error('零件要么都有颜色，要么都没有');
  const meshes = parts.map((part) => ({ part, mesh: surfaceNets(part.field, part.bounds, part.cell) }));
  const vertexCount = meshes.reduce((s, { mesh }) => s + mesh.positions.length / 3, 0);
  const indexCount = meshes.reduce((s, { mesh }) => s + mesh.index.length, 0);
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const colors = colored ? new Float32Array(vertexCount * 3) : null;
  const joints = new Uint16Array(vertexCount * INFLUENCES);
  const weights = new Float32Array(vertexCount * INFLUENCES);
  const index = new Uint32Array(indexCount);

  const p = new Vector3();
  const n = new Vector3();
  let vertexBase = 0;
  let indexBase = 0;
  for (const { part, mesh } of meshes) {
    const rotation = new Matrix3().setFromMatrix4(part.frame);
    const count = mesh.positions.length / 3;
    for (let v = 0; v < count; v++) {
      const o = vertexBase + v;
      p.fromArray(mesh.positions, v * 3);
      part.skin(p).forEach(([joint, w], k) => {
        joints[o * INFLUENCES + k] = joint;
        weights[o * INFLUENCES + k] = w;
      });
      p.applyMatrix4(part.frame).toArray(positions, o * 3);
      n.fromArray(mesh.normals, v * 3).applyMatrix3(rotation).toArray(normals, o * 3);
      if (colors) part.color!.toArray(colors, o * 3);
    }
    for (let i = 0; i < mesh.index.length; i++) index[indexBase + i] = mesh.index[i] + vertexBase;
    vertexBase += count;
    indexBase += mesh.index.length;
  }

  const geometry = new BufferGeometry();
  geometry.setIndex(new BufferAttribute(index, 1));
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new BufferAttribute(normals, 3));
  if (colors) geometry.setAttribute('color', new BufferAttribute(colors, 3));
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute(joints, INFLUENCES));
  geometry.setAttribute('skinWeight', new BufferAttribute(weights, INFLUENCES));
  geometry.computeBoundingSphere();
  return geometry;
}
