import { Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { GARMENT_KINDS, garmentSpec, sizedGarment } from '../../src/garment/garments';
import { CALM } from '../../src/garment/Wind';
import { buildGarment } from '../../src/garment/pattern';
import { torsoAnglesById } from '../../src/torso/presets';
import { gpu } from '../gpu';
import { recutBottom, releasedBottom } from '../../src/migrate/bottoms';
import type { ClothRecord } from '../../src/garment/clothArchive';
import { framesOf, specOf, meshOf } from './fixtures';
import { measureEdges } from './measure';
import { standUp } from './playback';

describe('服装预设起步和布料拉扯', () => {
  it.each(GARMENT_KINDS)('布形存档在新建的模拟中保持原样，受力后可继续解算（%s）', async (kind) => {
    const spec = specOf(kind);
    const gravity = new Vector3(0, -9.8, 0);
    const mesh = meshOf(kind);
    const standing = framesOf(mesh.stand, mesh.figure);
    const original = new ClothSimulation(gpu, mesh, spec.fabric);
    let saved;
    try {
      await standUp(original, spec.fabric);
      original.head(standing);
      for (let i = 0; i < 10; i++) await original.step(gravity, 1 / 30, { speed: 5, azimuth: 90 });
      saved = structuredClone(original.snapshot());
    } finally {
      original.dispose();
    }
    const cloth = new ClothSimulation(gpu, buildGarment(spec), spec.fabric);
    try {
      const restart = await standUp(cloth, spec.fabric);
      const start = cloth.positions.slice();
      const matches = (a: Float32Array) => cloth.positions.every((v, i) => v === a[i]);
      expect(matches(saved.particles)).toBe(false);
      expect(await cloth.restore({ ...saved, pattern: saved.pattern + 1 })).toBe(false);
      expect(matches(start)).toBe(true);
      expect(await cloth.restore(saved)).toBe(true);
      cloth.head(standing);
      expect(await cloth.step(gravity, 1 / 30)).toBe(false);
      expect(matches(saved.particles)).toBe(true);
      expect(await cloth.step(gravity, 1 / 30, { speed: 3, azimuth: -90 })).toBe(true);
      expect(matches(saved.particles)).toBe(false);
      expect(cloth.positions.every(Number.isFinite)).toBe(true);
      restart();
      expect(matches(start)).toBe(true);
    } finally {
      cloth.dispose();
    }
  });

  it('再穿同一件时沿用上次站好的布形，之后的运动与重新穿一遍完全相同', async () => {
    const spec = specOf('shirt'), mesh = meshOf('shirt'), gravity = new Vector3(0, -9.8, 0);
    const pose = framesOf(torsoAnglesById('akimbo'), mesh.figure);
    // 解开的门襟在站好时还没有拨完，拨到第几步也要接上
    const first = new ClothSimulation(gpu, mesh, spec.fabric, 0b11);
    const again = new ClothSimulation(gpu, mesh, spec.fabric, 0b11);
    try {
      await first.prepareStanding(gravity);
      await again.prepareStanding(gravity, first.standing);
      for (const cloth of [first, again]) {
        cloth.head(pose);
        for (let i = 0; i < 20; i++) await cloth.step(gravity, 1 / 60);
      }
      expect(again.positions).toEqual(first.positions);
    } finally {
      first.dispose();
      again.dispose();
    }
  });

  it.each([['pleated', null], ['pleated', 60], ['skirt', null]] as const)('旧人台上的裙子存档换到现在的网格上，布不被扯长，新模拟可直接恢复，再迁移一遍不改动（%s，裙长 %s）', async (kind, pleatedLength) => {
    const spec = sizedGarment(garmentSpec(kind, 'regular', 'female'), pleatedLength), mesh = buildGarment(spec);
    const options = { kind, pleatedLength } as ClothRecord['options'];
    const gravity = new Vector3(0, -9.8, 0);
    const old = new ClothSimulation(gpu, releasedBottom(options), spec.fabric);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    try {
      await old.prepareStanding(gravity);
      const record = { options, shape: old.snapshot() };
      expect(recutBottom(record)).toBe(true);
      const { particles } = record.shape;
      // 点落错地方，连着它的边就会被扯长几厘米。人台的胯围改了，边长本来就差几毫米
      let stretch = 0;
      measureEdges(particles, mesh, (a, b, _, rest) => {
        const length = Math.hypot(particles[a] - particles[b], particles[a + 1] - particles[b + 1], particles[a + 2] - particles[b + 2]);
        stretch = Math.max(stretch, length - rest);
      });
      expect(stretch).toBeLessThan(0.008);
      expect(await cloth.restore(record.shape)).toBe(true);
      expect(recutBottom(record)).toBe(false);
    } finally {
      old.dispose();
      cloth.dispose();
    }
  });

  it.each(['shirt', 'pleated', 'trousers'] as const)('打断上一动作和拉扯，再次起步时姿势、布形和速度一致（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const at = (id: string) => framesOf(torsoAnglesById(id), mesh.figure);
    try {
      const restart = await cloth.prepareStanding(gravity);
      const standing = framesOf(mesh.stand, mesh.figure);
      const first = async () => {
        expect(cloth.body.travelTo(standing)).toBeLessThan(1e-6);
        cloth.head(at(kind === 'shirt' ? 'raise' : 'squat'));
        await cloth.step(gravity, 1 / 30);
        return cloth.positions.slice();
      };
      const expected = await first();
      const other = at(kind === 'shirt' ? 'akimbo' : 'sit');
      cloth.head(other);
      const { index } = cloth.surface.cut;
      const vertices: [number, number, number] = [index[0], index[1], index[2]];
      await cloth.step(gravity, 1 / 30, CALM, { id: 1, vertices, weights: [0.3, 0.3, 0.4], offset: [0.03, 0.02, 0] });
      cloth.head(other);
      restart();
      const again = await first();
      expect(again.reduce((d, x, i) => Math.max(d, Math.abs(x - expected[i])), 0)).toBeLessThan(1e-4);
    } finally {
      cloth.dispose();
    }
  });
});
