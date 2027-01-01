import { readFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { bakedFile, presetFrames } from '../../src/garment/baked';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { poseArrays } from '../../src/garment/clothProtocol';
import { clothTopology, foldAngle } from '../../src/garment/clothTopology';
import { BOTTOM_KINDS, DETAIL, STIFFNESS_RANGE, defaultTuning, remeshed, tunedFabric, type TrousersSpec } from '../../src/garment/garments';
import { buildGarment } from '../../src/garment/pattern';
import { DEFAULT_WIND } from '../../src/garment/Wind';
import { BodyShape } from '../../src/torso/bodyShape';
import { PosedForm } from '../../src/torso/dressForm';
import { torsoAnglesById } from '../../src/torso/presets';
import { torsoJoint } from '../../src/torso/skeleton';
import { loadTestForm } from '../assets';
import { gpu } from '../gpu';
import { selfCrossings } from '../selfIntersection';
import { specOf, meshOf } from './fixtures';
import { coverageAlong, creaseTurn } from './measure';
import { simulate, playPreset, standUp } from './playback';

/** 在当前姿态下调面料，保持风力和模拟时长一致。 */
async function settleStiffness(cloth: ClothSimulation, spec: TrousersSpec, stiffness: number) {
  const gravity = new Vector3(0, -9.8, 0);
  cloth.tune(tunedFabric(spec, { ...defaultTuning('trousers'), stiffness }));
  for (let i = 0; i < 150; i++) {
    cloth.head(cloth.pose);
    await cloth.step(gravity, 1 / 60, DEFAULT_WIND);
  }
}

describe('下装的布料模拟', () => {
  it.each(['fast', 'fine'] as const)('跪姿大腿前外侧的褶子不会沿单条网格边折成尖角（%s）', (level) => {
    const spec = remeshed(specOf('trousers'), DETAIL[level]);
    const mesh = buildGarment(spec), { positions, bind } = mesh;
    const posed = new Float32Array(Uint8Array.from(readFileSync(bakedFile('trousers', level, 'seiza'))).buffer);
    const { vertices, weight } = clothTopology(mesh, positions, positions.length / 3, spec.fabric).hinges;
    const hip = bind.p[torsoJoint('hip-right')], knee = bind.p[torsoJoint('knee-right')];
    const at = (v: number) => new Vector3().fromArray(positions, 3 * v);
    let peak = 0, checked = 0;
    for (let i = 0; i < vertices.length; i += 4) {
      // 在版型上取两侧大腿上半段的外前片，排除有熨痕的边和被夹紧的内侧。
      const [a, b, p, r] = vertices.subarray(i, i + 4);
      const mid = at(a).lerp(at(b), 0.5);
      if (weight[i + 2] !== 0 || mid.y > hip.y || mid.y < (hip.y + knee.y) / 2) continue;
      if (Math.abs(mid.x) < Math.abs(hip.x) || mid.z < hip.z) continue;
      peak = Math.max(peak, Math.abs(foldAngle(posed, a, b, p, r)));
      checked++;
    }
    expect(checked).toBeGreaterThan(0);
    // 当折角超过 120°，相邻等高三角形的两个对角顶点间距已小于一个三角形的高。
    expect(peak).toBeLessThan(2 * Math.PI / 3);
  });

  it.each([
    ['upright', 'fine'], ['seiza', 'fast'], ['seiza', 'fine'], ['squat', 'fine'],
  ] as const)('预存和实时姿势的裆缝、膝窝都能包住人台（%s，%s）', async (id, level) => {
    const spec = remeshed(specOf('trousers'), DETAIL[level]) as TrousersSpec;
    const mesh = buildGarment(spec), { figure } = mesh;
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    const particles = (pose: 'standing' | 'upright' | 'seiza') =>
      new Float32Array(Uint8Array.from(readFileSync(bakedFile('trousers', level, pose))).buffer);
    try {
      // 站姿和跪姿直接取预存首帧，深蹲走实时模拟。两条路径都要经过人台贴合与布面细分。
      if (id !== 'squat') {
        const pose = poseArrays(presetFrames(id, figure));
        expect(await cloth.restore({ pose, pattern: cloth.pattern, particles: particles(id) })).toBe(true);
      } else {
        const gravity = new Vector3(0, -9.8, 0);
        const restart = await cloth.prepareStanding(gravity, { positions: particles('standing'), releaseStep: 0 });
        await playPreset(cloth, restart, id, 30, 135);
        await settleStiffness(cloth, spec, STIFFNESS_RANGE.max);
      }
      const source = await loadTestForm('legs'), legs = new PosedForm(source, figure);
      legs.update(new BodyShape(figure, cloth.body.room), cloth.pose);
      const rest = source.attributes.position, point = new Vector3();
      // 在静止人体上选出髋关节之间的前后裆，避免按变形后的坐标误选折起的腿。
      if (id !== 'squat') {
        const hip = figure.rest[torsoJoint('hip-right')], radius = Math.abs(hip.x);
        const sign = id === 'upright' ? -1 : 1;
        const covered = coverageAlong(cloth.surface, new Vector3(0, 0, sign));
        let checked = 0;
        for (let v = 0; v < rest.count; v++) {
          if (Math.abs(rest.getX(v)) > radius || Math.abs(rest.getY(v) - hip.y) > radius || sign * (rest.getZ(v) - hip.z) <= 0) continue;
          point.fromBufferAttribute(legs.geometry.attributes.position, v);
          expect(covered(point), `裆部露肤顶点 ${v}`).toBe(true);
          checked++;
        }
        expect(checked).toBeGreaterThan(0);
      }
      const knee = figure.rest[torsoJoint('knee-right')].y;
      const radius = (knee - figure.rest[torsoJoint('ankle-right')].y) / 2;
      for (const side of [-1, 1]) {
        const covered = coverageAlong(cloth.surface, new Vector3(side, 0, 0));
        let checked = 0;
        for (let v = 0; v < rest.count; v++) {
          if (rest.getX(v) * side < 0 || Math.abs(rest.getY(v) - knee) > radius) continue;
          point.fromBufferAttribute(legs.geometry.attributes.position, v);
          expect(covered(point), `膝部露肤顶点 ${v}`).toBe(true);
          checked++;
        }
        expect(checked).toBeGreaterThan(0);
      }
      expect(selfCrossings(cloth.surface.positions, cloth.surface.index)).toHaveLength(0);
    } finally {
      cloth.dispose();
    }
  });

  it('西裤深蹲后原地调软硬，膝部随刚度增加弯折减小、急折减少', async () => {
    const spec = remeshed(specOf('trousers'), DETAIL.fast) as TrousersSpec;
    const mesh = buildGarment(spec), cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    const knee = mesh.bind.p[torsoJoint('knee-right')], radius = spec.leg.knee[1];
    try {
      const restart = await standUp(cloth, spec.fabric);
      await playPreset(cloth, restart, 'squat', 30);
      // 在未变形的裁片上选定两膝的同一组边，排除预设的熨痕。
      const { vertices, weight } = clothTopology(mesh, mesh.positions, mesh.positions.length / 3, spec.fabric).hinges;
      const hinges: number[] = [];
      for (let i = 0; i < vertices.length; i += 4) {
        const y = (mesh.positions[3 * vertices[i] + 1] + mesh.positions[3 * vertices[i + 1] + 1]) / 2;
        if (weight[i + 2] === 0 && Math.abs(y - knee.y) <= radius) hinges.push(i);
      }
      expect(hinges.length).toBeGreaterThan(0);
      // 软硬改变抗弯刚度。余长也能被面内压缩吸收，直接测相邻三角形的折角。
      const start = cloth.snapshot();
      const folds = async (stiffness: number) => {
        expect(await cloth.restore(start)).toBe(true);
        await settleStiffness(cloth, spec, stiffness);
        expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
        expect(selfCrossings(cloth.surface.positions, cloth.surface.index)).toHaveLength(0);
        let total = 0, sharp = 0;
        for (const i of hinges) {
          const [a, b, p, q] = vertices.subarray(i, i + 4);
          const angle = Math.abs(foldAngle(cloth.positions, a, b, p, q));
          total += angle;
          if (angle > Math.PI / 2) sharp++;
        }
        return { mean: total / hinges.length, sharp };
      };
      const soft = await folds(STIFFNESS_RANGE.min);
      const softPositions = cloth.positions.slice();
      const normal = await folds(defaultTuning('trousers').stiffness);
      const hard = await folds(STIFFNESS_RANGE.max);
      expect(soft.mean).toBeGreaterThan(normal.mean);
      expect(normal.mean).toBeGreaterThan(hard.mean);
      expect(hard.sharp).toBeLessThan(soft.sharp);

      // 直接比较软、硬两端的同一批布点，膝部平均位移应超过一层布厚。
      const from = new Vector3(), to = new Vector3();
      let travel = 0, count = 0;
      for (let i = 0; i < mesh.positions.length; i += 3) {
        if (Math.abs(mesh.positions[i + 1] - knee.y) > radius) continue;
        travel += from.fromArray(softPositions, i).distanceTo(to.fromArray(cloth.positions, i));
        count++;
      }
      expect(travel / count).toBeGreaterThan(spec.fabric.thickness);
    } finally {
      cloth.dispose();
    }
  });

  it.each(['upright', 'wSit', 'seiza'])('西裤站立和深屈膝时，臀部皮肤被后片覆盖，细分不在臀下推出凹凸（%s）', async (id) => {
    const mesh = meshOf('trousers'), { figure } = mesh;
    const cloth = new ClothSimulation(gpu, mesh, specOf('trousers').fabric);
    try {
      await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      await simulate(cloth, cloth.mesh.stand, [[torsoAnglesById(id), 5, 135]], 30, DEFAULT_WIND);
      // 臀下的裤线被夹进脚跟与膝窝之间的岔口时，模拟网格本身就会逐格折返。
      const hip = figure.rest[torsoJoint('hip-right')];
      expect(creaseTurn(cloth, hip.y - 0.18, hip.y - 0.08, 1), '臀下裤线突折').toBeLessThan(Math.PI / 4);
      const source = await loadTestForm('legs');
      const legs = new PosedForm(source, figure);
      legs.update(new BodyShape(figure, cloth.body.room), cloth.pose);
      // 在绑定姿态选取臀部下缘，避免把弯腿后挡在前面的脚跟也当成臀部。
      const seat = (p: Vector3) => p.y > hip.y - 0.1 && p.y < hip.y && p.z < hip.z - 0.05;
      const covered = coverageAlong(cloth.surface, new Vector3(0, 0, -1));
      const point = new Vector3(), simulated = new Vector3();
      const rest = source.getAttribute('position');
      let checked = 0;
      for (let v = 0; v < rest.count; v++) {
        if (!seat(point.fromBufferAttribute(rest, v))) continue;
        point.fromBufferAttribute(legs.geometry.attributes.position, v);
        if (point.z >= 0) continue;
        expect(covered(point), `臀部顶点 ${v}`).toBe(true);
        checked++;
      }
      expect(checked).toBeGreaterThan(0);
      // 细分保留原顶点序号，显示修正不应把臀部推出半个网格以上。
      let maxShift = -Infinity;
      for (let i = 0; i < mesh.positions.length; i += 3) {
        if (!seat(point.fromArray(mesh.positions, i))) continue;
        point.fromArray(cloth.surface.positions, i);
        maxShift = Math.max(maxShift, point.distanceTo(simulated.fromArray(cloth.positions, i)));
      }
      expect(maxShift).toBeGreaterThanOrEqual(0);
      expect(maxShift).toBeLessThan(mesh.cell / 2);
    } finally {
      cloth.dispose();
    }
  });

  it.each(BOTTOM_KINDS.filter((kind) => kind !== 'pleated'))('切换预设时从站立出发，停稳后布面都不穿过自己（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const restart = await cloth.prepareStanding(new Vector3(0, -9.8, 0));
    for (const id of ['upright', 'sit', 'kneesTogether', 'squat']) {
      await playPreset(cloth, restart, id, 20);
      expect(selfCrossings(cloth.positions, cloth.mesh.index).length, id).toBe(0);
    }
  });
});
