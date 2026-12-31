import { MathUtils, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { resizePleats, type PleatedSpec } from '../../src/garment/garments';
import { DEFAULT_WIND } from '../../src/garment/Wind';
import { PATTERN_ANGLES, buildGarment, type GarmentMesh } from '../../src/garment/pattern';
import { torsoAnglesById } from '../../src/torso/presets';
import { gpu } from '../gpu';
import { selfCrossings } from '../selfIntersection';
import { framesOf, specOf, meshOf } from './fixtures';
import { foldDirections, creaseTurn, deepestSink } from './measure';
import { playPreset, simulate, standUp } from './playback';

function foldedShare(x: Float32Array, mesh: GarmentMesh): number {
  return foldDirections(x, mesh).filter((d) => d === 1).length / mesh.folds.length;
}

describe('下装的布料模拟', () => {
  it('长百褶裙垂落后，竖褶沿线没有逐格起伏的锯齿', async () => {
    const spec = resizePleats(specOf('pleated') as PleatedSpec, 78);
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    const stand = mesh.stand;
    try {
      await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      await simulate(cloth, stand, [[stand, 5, 180]], 30);
      expect(creaseTurn(cloth, 0.34, 0.84, 0.8)).toBeLessThan(MathUtils.degToRad(3));
    } finally {
      cloth.dispose();
    }
  });

  it('站立吹风时，未升起的坐板不改变百褶裙各层的运动', async () => {
    const mesh = meshOf('pleated');
    const gravity = new Vector3(0, -9.8, 0);
    const dress = () => new ClothSimulation(gpu, mesh, specOf('pleated').fabric);
    const free = dress(), seated = dress();
    try {
      // 同一站姿，两种支撑设置。带坐板时仍逐轮计算布层共同位移，作为省略零位移迭代的对照。
      const angles = mesh.stand;
      await free.prepareStanding(gravity);
      await seated.prepareStanding(gravity);
      free.head(framesOf(angles, mesh.figure, false));
      seated.head(framesOf(angles, mesh.figure, 'board'));
      const initial = free.positions.slice();
      for (let frame = 0; frame < 24; frame++) {
        const dt = frame % 2 ? 1 / 30 : 1 / 60;
        await free.step(gravity, dt, DEFAULT_WIND);
        await seated.step(gravity, dt, DEFAULT_WIND);
        expect(seated.pose.stool).toBe(0);
        expect(free.positions.every((x, i) => x === seated.positions[i]), `第 ${frame + 1} 帧`).toBe(true);
      }
      expect(free.positions.some((x, i) => Math.abs(x - initial[i]) > mesh.cell)).toBe(true);
    } finally {
      free.dispose();
      seated.dispose();
    }
  });

  it('百褶裙受风时，腰头下第一段折痕不被撑长，细分后的布层不相穿', async () => {
    const mesh = meshOf('pleated');
    const cloth = new ClothSimulation(gpu, mesh, specOf('pleated').fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const p = new Vector3(), q = new Vector3();
    const length = (x: Float32Array, a: number, b: number) => p.fromArray(x, 3 * a).distanceTo(q.fromArray(x, 3 * b));
    const roots = mesh.folds.filter(({ a, b }) => mesh.pinned[a] && !mesh.pinned[b])
      .map(({ a, b }) => ({ a, b, rest: length(mesh.positions, a, b) }));
    try {
      expect(roots).toHaveLength(2 * (specOf('pleated') as PleatedSpec).pleats);
      await cloth.prepareStanding(gravity);
      cloth.head(framesOf(mesh.stand, mesh.figure));
      // 风会把整条褶吹斜，量折痕自身的长度，避免把正常摆动误判成拉伸。
      for (let frame = 1; frame <= 120; frame++) {
        await cloth.step(gravity, 1 / 60, DEFAULT_WIND);
        const stretch = roots.map(({ a, b, rest }) => length(cloth.positions, a, b) / rest);
        expect(Math.max(...stretch), `第 ${frame} 帧`).toBeLessThan(1.25);
        if (frame % 30 === 0) {
          const { positions, index } = cloth.surface;
          expect(selfCrossings(positions, index), `第 ${frame} 帧`).toHaveLength(0);
        }
      }
    } finally {
      cloth.dispose();
    }
  });

  it('百褶裙的褶熨得住：站着、坐下再站起来，折痕大多仍然对折着', async () => {
    const mesh = meshOf('pleated');
    const cloth = new ClothSimulation(gpu, mesh, specOf('pleated').fabric);
    const [upright, sit] = ['upright', 'sit'].map((id) => torsoAnglesById(id));
    await simulate(cloth, PATTERN_ANGLES, [[upright, 5, 240]]);
    expect(foldedShare(cloth.positions, mesh)).toBeGreaterThan(0.9);
    await simulate(cloth, upright, [[sit, 5, 120], [upright, 5, 240]]);
    expect(foldedShare(cloth.positions, mesh)).toBeGreaterThan(0.9);
  });

  it.each(['seiza', 'squat'])('长百褶裙的裙摆落地堆叠时，被压扁的布层不相穿（%s）', async (pose) => {
    const spec = resizePleats(specOf('pleated') as PleatedSpec, 82);
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    try {
      await playPreset(cloth, await standUp(cloth, spec.fabric), pose, 60, 200);
      expect(selfCrossings(cloth.positions, mesh.index)).toEqual([]);
    } finally {
      cloth.dispose();
    }
  });

  it('吹着风蹲下，大腿和小腿之间只夹住裙边，不会整片被吹进去', async () => {
    const mesh = meshOf('pleated'), { fabric } = specOf('pleated');
    const cloth = new ClothSimulation(gpu, mesh, fabric), squat = torsoAnglesById('squat');
    try {
      await standUp(cloth, fabric);
      await simulate(cloth, mesh.stand, [[squat, 7, 120]], 60, DEFAULT_WIND);
      expect(deepestSink(cloth, mesh.index)).toBeLessThan(0.03);
    } finally {
      cloth.dispose();
    }
  });

  it.each(['pleated', 'skirt'] as const)('风从左边吹来，裙摆飘向右边，风停后落回原处、静止（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const upright = torsoAnglesById('upright');
    const hem = () => {
      const { positions: x } = cloth;
      const ys = Array.from({ length: x.length / 3 }, (_, v) => v).sort((a, b) => mesh.positions[a * 3 + 1] - mesh.positions[b * 3 + 1]).slice(0, 100);
      return ys.reduce((sum, v) => sum + x[v * 3], 0) / ys.length;
    };
    await simulate(cloth, PATTERN_ANGLES, [[upright, 5, 240]]);
    const calm = hem();
    await simulate(cloth, upright, [[upright, 5, 120]], 60, { speed: 4, azimuth: 90 });
    // 人的右侧为 −X
    expect(hem()).toBeLessThan(calm - 0.03);
    const { asleepAt } = await simulate(cloth, upright, [[upright, 5, 300]]);
    expect(asleepAt).toBeGreaterThan(0);
    expect(Math.abs(hem() - calm)).toBeLessThan(0.02);
  });
});
