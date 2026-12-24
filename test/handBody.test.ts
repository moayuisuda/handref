import { Box3, BufferAttribute, BufferGeometry, Color, MeshBasicMaterial, Quaternion, Vector3 } from 'three';
import { beforeAll, describe, expect, it } from 'vitest';
import { HandBodies } from '../src/hand/body';
import { buildDollAsset } from '../src/hand/dollBody';
import type { HandAsset } from '../src/hand/HandAsset';
import { HandModel } from '../src/hand/HandModel';
import { poseFromAngles } from '../src/hand/joints';
import { buildPlanarAsset, COLORS } from '../src/hand/planarBody';
import { POSE_PRESETS, anglesById } from '../src/hand/presets';
import { FINGERS, FINGER_CHAINS, PARENT, WRIST, jointIndex } from '../src/hand/skeleton';
import { surfaceNets } from '../src/math/surfaceNets';
import { loadTestAsset } from './assets';

let asset: HandAsset;

beforeAll(async () => {
  asset = await loadTestAsset();
});

/**
 * 网格封闭且绕序一致：每条有向边都有反向边（没有破洞），同一有向边重复出现（非流形挤压点）的比例不超过 pinchRatio。
 * Surface Nets 不保证处处是流形：小于一个采样格的尖锐特征偶尔会采出挤压点，不影响渲染。
 */
function expectClosed(index: ArrayLike<number>, pinchRatio = 0): void {
  const edges = new Set<string>();
  let repeated = 0;
  for (let t = 0; t < index.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const key = `${index[t + k]},${index[t + ((k + 1) % 3)]}`;
      if (edges.has(key)) repeated++;
      edges.add(key);
    }
  }
  const open = [...edges].filter((key) => !edges.has(key.split(',').reverse().join(','))).length;
  expect(open).toBe(0);
  expect(repeated).toBeLessThanOrEqual(edges.size * pinchRatio);
}

describe('Surface Nets', () => {
  it('球面：顶点贴在表面上，网格封闭，法线朝外', () => {
    const r = 0.01;
    const cell = 0.001;
    const mesh = surfaceNets((x, y, z) => Math.hypot(x, y, z) - r, new Box3(new Vector3(-r, -r, -r), new Vector3(r, r, r)), cell);
    const count = mesh.positions.length / 3;
    expect(count).toBeGreaterThan(100);
    const p = new Vector3();
    for (let v = 0; v < count; v++) expect(Math.abs(p.fromArray(mesh.positions, v * 3).length() - r)).toBeLessThan(cell * 0.05);
    expectClosed(mesh.index);
    const [a, b, c] = [new Vector3(), new Vector3(), new Vector3()];
    for (let t = 0; t < mesh.index.length; t += 3) {
      a.fromArray(mesh.positions, mesh.index[t] * 3);
      b.fromArray(mesh.positions, mesh.index[t + 1] * 3);
      c.fromArray(mesh.positions, mesh.index[t + 2] * 3);
      const normal = b.clone().sub(a).cross(c.clone().sub(a));
      expect(normal.dot(a)).toBeGreaterThan(0);
    }
  });
});

describe('手模', () => {
  it.each([
    ['球关节手', buildDollAsset],
    ['块面手', buildPlanarAsset],
  ])('%s：各零件封闭，蒙皮权重归一', (_, build) => {
    const { geometry } = build(asset);
    expectClosed(geometry.getIndex()!.array, 5e-4);
    const weights = geometry.getAttribute('skinWeight');
    for (let v = 0; v < weights.count; v++) {
      const sum = weights.getX(v) + weights.getY(v) + weights.getZ(v) + weights.getW(v);
      expect(Math.abs(sum - 1)).toBeLessThan(1e-5);
    }
  });

  it('真人手：骨感拉满后保留指身宽度，指间关节与两侧指身平滑过渡', () => {
    const { geometry, rig } = new HandBodies(asset).get('realistic');
    const { skinIndex, position } = geometry.attributes;

    // 在同一关节坐标系中量关节中心和前后 9mm 的宽度，避免把正常的指尖收细当作关节鼓包。
    function profile(vertices: typeof position, joint: number) {
      const points: Vector3[] = [];
      for (let v = 0; v < position.count; v++) {
        const bone = skinIndex.getX(v);
        if (bone !== joint && bone !== PARENT[joint]) continue;
        points.push(new Vector3().fromBufferAttribute(vertices, v).applyMatrix4(rig.boneInverses[joint]).multiplyScalar(1000));
      }
      return [-9, 0, 9].map((z) => {
        const xs = points.filter((p) => Math.abs(p.z - z) < 1.5).map((p) => p.x);
        return Math.max(...xs) - Math.min(...xs);
      });
    }

    for (const finger of FINGERS) {
      for (const name of FINGER_CHAINS[finger].slice(2, -1)) {
        const joint = jointIndex(name);
        const [tipSide, center, palmSide] = profile(geometry.morphAttributes.position![0], joint);
        const [originalTip, , originalPalm] = profile(position, joint);
        expect(Math.abs(tipSide / originalTip - 1), name).toBeLessThan(0.03);
        expect(Math.abs(palmSide / originalPalm - 1), name).toBeLessThan(0.03);
        const ratio = center / ((tipSide + palmSide) / 2);
        expect(ratio, name).toBeGreaterThan(1);
        expect(ratio, name).toBeLessThan(1.1);
      }
    }
  });

  it.each(['victory', 'ok'])('真人手对掌时掌缘只略高于食指根，转腕后轮廓保持不变（%s）', (id) => {
    const body = new HandBodies(asset).get('realistic');
    const hand = new HandModel(body, new MeshBasicMaterial(), 'right');
    const pose = poseFromAngles(body.rig, anglesById(id), hand.pose);
    const point = new Vector3();
    // 在手腕坐标系量手背轮廓，比较大鱼际和食指掌指关节附近的最外缘。
    const prominence = () => {
      hand.applyPose(pose);
      hand.root.updateMatrixWorld(true);
      const wrist = hand.mesh.skeleton.bones[WRIST];
      const toWrist = wrist.matrixWorld.clone().invert().multiply(hand.mesh.matrixWorld);
      let thenar = 0, knuckle = 0;
      for (let i = 0; i < body.geometry.attributes.position.count; i++) {
        hand.mesh.getVertexPosition(i, point).applyMatrix4(toWrist);
        if (-point.z >= 0.035 && -point.z <= 0.065) thenar = Math.max(thenar, -point.x);
        if (-point.z >= 0.075 && -point.z <= 0.09) knuckle = Math.max(knuckle, -point.x);
      }
      return thenar - knuckle;
    };
    const rise = prominence();
    expect(rise).toBeGreaterThan(0);
    expect(rise).toBeLessThan(0.004);
    pose[WRIST].premultiply(new Quaternion().setFromAxisAngle(new Vector3(1, 2, 3).normalize(), 1.4));
    expect(prominence()).toBeCloseTo(rise, 6);
  });

  it('真人手：握拳时骨感连续插值，换回真人后可恢复到原始网格', () => {
    const bodies = new HandBodies(asset);
    const hand = new HandModel(bodies.get('realistic'), new MeshBasicMaterial(), 'right');
    hand.applyPose(poseFromAngles(asset.rig, anglesById('fist'), hand.pose));
    hand.root.updateMatrixWorld(true);
    const vertices = () => {
      const { count } = hand.mesh.geometry.attributes.position;
      return Array.from({ length: count }, (_, i) => hand.mesh.getVertexPosition(i, new Vector3()));
    };
    const original = vertices();
    hand.boniness = 1;
    const full = vertices();
    hand.boniness = 0.5;
    const half = vertices();
    hand.body = bodies.get('planar');
    hand.body = bodies.get('realistic');
    hand.boniness = 0;
    const reset = vertices();

    let displacement = 0;
    let error = 0;
    original.forEach((p, i) => {
      displacement = Math.max(displacement, p.distanceTo(full[i]));
      error = Math.max(error, p.distanceTo(reset[i]), p.clone().lerp(full[i], 0.5).distanceTo(half[i]));
    });
    expect(displacement).toBeGreaterThan(0.002);
    expect(error).toBeLessThan(1e-7);
  });

  /** 大鱼际是柔性的：贴手掌的一边与手掌同样随掌骨，靠近拇指掌指关节的一端随拇指掌骨，中间两者混合 */
  it('块面手：大鱼际从手掌平滑过渡到拇指掌骨', () => {
    const { geometry } = buildPlanarAsset(asset);
    const thumbBase = jointIndex(FINGER_CHAINS.thumb[0]);
    const indexBase = jointIndex(FINGER_CHAINS.index[0]);
    const joints = geometry.getAttribute('skinIndex');
    const weights = geometry.getAttribute('skinWeight');
    const weightOf = (v: number, joint: number) => [0, 1, 2, 3].reduce((w, k) => (joints.getComponent(v, k) === joint ? w + weights.getComponent(v, k) : w), 0);
    let blended = 0;
    for (let v = 0; v < joints.count; v++) {
      if (weightOf(v, thumbBase) > 0.1 && weightOf(v, indexBase) > 0.1) blended++;
    }
    expect(blended).toBeGreaterThan(100);
  });

  /** 大鱼际与手掌只在相贴处有为了不露缝的少量交叠，拇指怎么动（外展、横到掌心前）都不会陷进手掌 */
  it('块面手：各手型下大鱼际都不陷进手掌', () => {
    const { geometry, rig } = buildPlanarAsset(asset);
    const hand = new HandModel({ ...asset, geometry, rig }, new MeshBasicMaterial(), 'right');
    const position = geometry.getAttribute('position');
    const colors = geometry.getAttribute('color');
    const index = geometry.getIndex()!.array;
    const vertexColor = new Color();
    const is = (v: number, color: Color) => vertexColor.fromBufferAttribute(colors, v).getHex() === color.getHex();
    const thenar: number[] = [];
    for (let v = 0; v < position.count; v++) if (is(v, COLORS.thenar)) thenar.push(v);
    const palm = Array.from(index).filter((_, i) => is(index[i - (i % 3)], COLORS.palm));
    const palmVertices = [...new Set(palm)];

    const p = new Vector3();
    const q = new Vector3();
    for (const { id } of POSE_PRESETS) {
      hand.applyPose(poseFromAngles(rig, anglesById(id), hand.pose));
      hand.root.updateMatrixWorld(true);
      hand.mesh.skeleton.update();
      const posed = new Float32Array(position.count * 3);
      for (const v of [...thenar, ...palmVertices]) hand.mesh.getVertexPosition(v, p).toArray(posed, v * 3);
      const surface = new BufferGeometry();
      surface.setAttribute('position', new BufferAttribute(posed, 3));
      surface.setIndex(palm);
      surface.computeVertexNormals();
      const normals = surface.getAttribute('normal');
      // 陷入深度：到手掌表面最近顶点的距离沿该处法线的分量，负为在里面
      let deepest = 0;
      for (let k = 0; k < thenar.length; k += 8) {
        p.fromArray(posed, thenar[k] * 3);
        let nearest = -1;
        let best = Infinity;
        for (const u of palmVertices) {
          const d = (posed[u * 3] - p.x) ** 2 + (posed[u * 3 + 1] - p.y) ** 2 + (posed[u * 3 + 2] - p.z) ** 2;
          if (d < best) [best, nearest] = [d, u];
        }
        q.fromArray(posed, nearest * 3);
        deepest = Math.max(deepest, -p.sub(q).dot(q.fromBufferAttribute(normals, nearest)));
      }
      // 相贴处固定的交叠约 1.1mm（嵌入量加上网格采样误差），不随手型变化；陷进手掌时是几毫米
      expect(deepest * 1000, id).toBeLessThan(1.5);
    }
  });
});
