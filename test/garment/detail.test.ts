import { BufferAttribute, BufferGeometry, DoubleSide, Mesh, MeshBasicMaterial, Raycaster, Vector3 } from 'three';
import { expect, it } from 'vitest';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { DETAIL, GARMENT_KINDS, remeshed } from '../../src/garment/garments';
import { buildGarment } from '../../src/garment/pattern';
import { defaultPose } from '../../src/garment/poses';
import { PosedForm } from '../../src/torso/dressForm';
import { torsoJoint } from '../../src/torso/skeleton';
import { BOARD } from '../../src/torso/stool';
import { loadTestForm } from '../assets';
import { gpu } from '../gpu';
import { selfCrossings } from '../selfIntersection';
import { meshOf, specOf } from './fixtures';
import { playPreset, standUp } from './playback';

it.each(GARMENT_KINDS)('模型精度选性能，点数跟着减，换到默认姿势后布面不穿过自己（%s）', async (kind) => {
  const spec = remeshed(specOf(kind), DETAIL.fast), mesh = buildGarment(spec);
  // 百褶裙的腰头下、过膝处和浴衣的帯里不能太粗，约剩一半，其余约四分之一
  expect(mesh.positions.length / meshOf(kind).positions.length).toBeLessThan(0.55);
  const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
  try {
    await playPreset(cloth, await standUp(cloth, spec.fabric), defaultPose(kind), 30, 120);
    expect(selfCrossings(cloth.positions, mesh.index)).toEqual([]);
  } finally {
    cloth.dispose();
  }
});

it('长裙的格子比坐板还厚时，坐下后裙摆绕过板沿，没有三角形被坐板戳穿', async () => {
  const spec = remeshed(specOf('skirt'), DETAIL.fast), mesh = buildGarment(spec), { index } = mesh;
  const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
  try {
    await playPreset(cloth, await standUp(cloth, spec.fabric), 'sit', 30, 120);
    const { positions: x, pose } = cloth;
    const middle = [0, pose.stool - BOARD.height / 2, BOARD.z], half = [BOARD.width / 2, BOARD.height / 2, BOARD.depth / 2];
    // 陷进板面 8 毫米以上才算戳穿
    const inside = (p: number[]) => p.every((c, k) => Math.abs(c - middle[k]) < half[k] - 0.008);
    let pierced = 0;
    for (let i = 0; i < index.length; i++) {
      const a = index[i] * 3, b = index[i % 3 === 2 ? i - 2 : i + 1] * 3;
      for (let t = 0.05; t < 1; t += 0.05) if (inside([0, 1, 2].map((k) => x[a + k] + (x[b + k] - x[a + k]) * t))) pierced++;
    }
    expect(pierced).toBe(0);
  } finally {
    cloth.dispose();
  }
});

it.each(Object.values(DETAIL))('西裤深屈膝时，从四周看膝盖，腿不从裤子里露出来（精度 %s）', async (detail) => {
  const spec = remeshed(specOf('trousers'), detail), garment = buildGarment(spec);
  const cloth = new ClothSimulation(gpu, garment, spec.fabric), form = new PosedForm(await loadTestForm(garment.figure.mesh!), garment.figure);
  const bothSides = new MeshBasicMaterial({ side: DoubleSide });
  const ray = new Raycaster(), from = new Vector3(), toward = new Vector3();
  try {
    const restart = await standUp(cloth, spec.fabric);
    for (const pose of ['squat', 'wSit', 'seiza']) {
      const { frames } = await playPreset(cloth, restart, pose, 30, 200);
      form.update(cloth.body, frames);
      const { index, positions } = cloth.surface;
      const leg = new Mesh(form.geometry, bothSides);
      const worn = new Mesh(new BufferGeometry().setIndex(new BufferAttribute(index, 1)).setAttribute('position', new BufferAttribute(positions, 3)), bothSides);
      let seen = 0, all = 0;
      for (const knee of (['knee-left', 'knee-right'] as const).map((joint) => frames.p[torsoJoint(joint)])) {
        // 每 15° 一个方向，水平看向膝盖周围 10 厘米见方，每 2 厘米一条视线
        for (let turn = 0; turn < 24; turn++) for (let u = -0.1; u <= 0.1; u += 0.02) for (let v = -0.1; v <= 0.1; v += 0.02) {
          toward.set(-Math.cos(turn * Math.PI / 12), 0, -Math.sin(turn * Math.PI / 12));
          from.copy(knee).addScaledVector(toward, -1).add({ x: toward.z * u, y: v, z: -toward.x * u });
          ray.set(from, toward);
          const [skin] = ray.intersectObject(leg);
          if (!skin || skin.point.distanceTo(knee) > 0.1) continue;
          all++;
          const [cover] = ray.intersectObject(worn);
          if (!cover || cover.distance > skin.distance) seen++;
        }
      }
      // 从敞着的裤口往里看，本来就能看到一点腿
      expect(seen / all, pose).toBeLessThan(0.005);
    }
  } finally {
    cloth.dispose();
  }
});
