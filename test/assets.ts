import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import type { Object3D } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { buildHandAsset, type HandAsset } from '../src/hand/HandAsset';
import { buildLegForm, type LegForm } from '../src/torso/dressForm';

/** 从磁盘加载手模（测试与离线学习脚本共用），与网站相同的细分（拟合器的不穿插约束、球关节手都从细分网格量取粗细） */
export const loadTestAsset = async (): Promise<HandAsset> => buildHandAsset(await loadModel('hand-right'));

/** 从磁盘加载下半身人台的网格 */
export const loadTestLegs = async (): Promise<LegForm> => buildLegForm(await loadModel('legs'));

async function loadModel(name: string): Promise<Object3D> {
  const file = readFileSync(fileURLToPath(new URL(`../public/models/${name}.glb`, import.meta.url)));
  return (await new GLTFLoader().parseAsync(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength), '')).scene;
}
