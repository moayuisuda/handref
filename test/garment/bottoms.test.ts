import { Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { BOTTOM_KINDS } from '../../src/garment/garments';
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
import { simulate, playPreset } from './playback';

describe('下装的布料模拟', () => {
  it.each(['wSit', 'seiza'])('西裤深屈膝时，臀部皮肤被后片覆盖，细分不在臀下推出凹凸（%s）', async (id) => {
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
      expect(selfCrossings(cloth.positions, mesh.index).length, id).toBe(0);
    }
  });
});
