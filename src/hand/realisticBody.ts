import { BufferGeometry, MathUtils, Vector3 } from 'three';
import { Thenar } from './thenar';
import type { HandAsset, RestRig } from './HandAsset';
import { CHILD, FINGER_CHAINS, LONG_FINGERS, PARENT, WRIST, jointIndex } from './skeleton';

// 雕形参数统一用毫米。高斯轮廓让骨点、肌腱和周围软组织之间没有硬边。
const bell = (distance: number, width: number) => Math.exp(-((distance / width) ** 2));
const { smoothstep } = MathUtils;

// 骨点略偏向指根，远侧指间关节更平。相邻指骨在同一关节使用相同的轮廓。
function jointRelief(joint: number, distance: number): number {
  return CHILD[CHILD[joint]] < 0 ? 0.62 * bell(distance + 1, 6) : bell(distance + 1.5, 8);
}

/** 指腹保持圆润，骨点只在指背形成缓坡。 */
function fingerOffset(p: Vector3, joint: number, rig: RestRig): void {
  const child = CHILD[joint];
  const proximal = PARENT[PARENT[joint]] === WRIST;
  const length = rig.localOffsets[child].length() * 1000;
  const { x, y, z } = p;
  const along = -z;
  const dorsal = smoothstep(y, 0, 5);
  const fade = proximal ? smoothstep(along / length, 0.1, 0.6) : 1;

  // 仅在关节侧面保留一点骨突，指身不横向缩放，掌侧指腹保持原样。
  const base = proximal ? 0 : jointRelief(joint, along);
  const end = CHILD[child] < 0 ? 0 : jointRelief(child, along - length);
  const ridge = base + end;
  const side = 0.055 * x * ridge * smoothstep(y, -4, 1);
  // 指背中央形成较平的受光面，越过骨点后向指身自然回落。
  const plane = 0.85 * smoothstep(Math.abs(x), 0, 6) - 0.55;
  p.set(side, dorsal * (plane * fade + 1.85 * ridge), 0);
}

/** 手背的伸肌腱从腕部向四个掌指关节散开。沿腕部平面投影，跨掌骨的顶点也能共享连续的起伏。 */
function palmRelief(rig: RestRig) {
  const heads = LONG_FINGERS.map((finger) => {
    const joint = jointIndex(FINGER_CHAINS[finger][1]);
    return rig.positions[joint].clone().applyMatrix4(rig.boneInverses[WRIST]).multiplyScalar(1000);
  });
  return ({ x, y, z }: Vector3): number => {
    const along = -z;
    const palm = smoothstep(along, 0, 45) * (1 - smoothstep(along, 84, 116));
    // 只改变掌面与手背的高度，不缩放手腕和掌缘。
    const hollow = 4.5 * bell(x, 15) * bell(along - 56, 22) * smoothstep(-y, 12, 23);
    let relief = -2 * palm * smoothstep(y, -12, 5);
    for (const head of heads) {
      const t = z / head.z;
      const back = smoothstep(y - head.y, 2, 11);
      const across = x - head.x * (0.28 + 0.72 * t);
      const tendon = smoothstep(t, 0.02, 0.47) * (1 - smoothstep(t, 0.82, 1.08));
      const knuckle = bell(along + head.z, 10);
      relief += back * (3.4 * tendon * bell(across, 4.5) + 5.4 * knuckle * bell(across, 8));
    }
    return hollow + relief;
  };
}

/**
 * 在绑定姿态生成一次骨感形变目标。滑杆只更新权重，GPU 在蒙皮前插值位置和法线。
 * 显示网格与原手模共享只读的顶点和权重，追踪与碰撞测量仍使用原手模。
 */
export function buildRealisticAsset({ geometry: base, rig }: HandAsset): HandAsset {
  const { skinIndex, skinWeight } = base.attributes;
  const skin = skinIndex.clone();
  const thumbBase = jointIndex(FINGER_CHAINS.thumb[0]);
  const position = base.attributes.position.clone();
  const palm = palmRelief(rig);
  const dorsal = new Vector3(0, 1, 0).applyQuaternion(rig.quaternions[WRIST]);
  const point = new Vector3();
  const local = new Vector3();
  const offset = new Vector3();
  for (let v = 0; v < position.count; v++) {
    point.fromBufferAttribute(position, v);
    local.copy(point).applyMatrix4(rig.boneInverses[WRIST]).multiplyScalar(1000);
    offset.copy(dorsal).multiplyScalar(palm(local));
    for (let k = 0; k < skinWeight.itemSize; k++) {
      const weight = skinWeight.getComponent(v, k);
      if (!weight) break;
      const joint = skinIndex.getComponent(v, k);
      if (joint === thumbBase) skin.setComponent(v, k, Thenar.index);
      if (PARENT[joint] <= WRIST || CHILD[joint] < 0) continue;
      local.copy(point).applyMatrix4(rig.boneInverses[joint]).multiplyScalar(1000);
      fingerOffset(local, joint, rig);
      offset.addScaledVector(local.applyQuaternion(rig.quaternions[joint]), weight);
    }
    point.addScaledVector(offset, 0.001);
    position.setXYZ(v, point.x, point.y, point.z);
  }

  const target = new BufferGeometry().setIndex(base.index).setAttribute('position', position);
  target.computeVertexNormals();
  const geometry = new BufferGeometry().setIndex(base.index);
  geometry.attributes = { ...base.attributes, skinIndex: skin };
  geometry.morphAttributes.position = [position];
  geometry.morphAttributes.normal = [target.attributes.normal];
  geometry.computeBoundingSphere();
  return { geometry, rig };
}
