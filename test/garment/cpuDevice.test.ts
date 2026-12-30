import { Vector3 } from 'three';
import { expect, it, vi } from 'vitest';
import { ClothGpu } from '../../src/garment/clothGpu';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { remeshed } from '../../src/garment/garments';
import { buildGarment } from '../../src/garment/pattern';
import { CALM } from '../../src/garment/Wind';
import { torsoAnglesById } from '../../src/torso/presets';
import { instance } from '../webgpu';
import { enableThreads } from '../cpuThreads';
import { framesOf, specOf } from './fixtures';

/** 毫米。两边都是单精度，加法的次序、乘加是否合并不同，动作中会有细小差别 */
const TOLERANCE = 0.5;
const FRAMES = 6;

// 衬衫有扣子、手臂和梭织，西裤有凳子前的下蹲，合起来用到大部分着色器
it.each([['shirt', 'akimbo'], ['trousers', 'squat']] as const)('没有 WebGPU 时由 CPU 运行同样的着色器，%s 的布形与显卡一致，与用几个线程无关', async (kind, pose) => {
  const { fabric } = specOf(kind);
  const mesh = buildGarment(remeshed(specOf(kind), 0.25));
  const gravity = new Vector3(0, -9.8, 0);
  const shape = async (gpu: ClothGpu) => {
    const cloth = new ClothSimulation(gpu, mesh, fabric);
    await cloth.prepareStanding(gravity);
    cloth.head(framesOf(torsoAnglesById(pose), mesh.figure));
    for (let i = 0; i < FRAMES; i++) await cloth.step(gravity, 1 / 60, CALM);
    const { positions } = cloth;
    const copy = positions.slice();
    cloth.dispose();
    return copy;
  };
  const expected = await shape(await ClothGpu.open(instance));
  const actual = await shape(await ClothGpu.openCpu());
  let worst = 0;
  for (let o = 0; o < expected.length; o += 3) {
    worst = Math.max(worst, 1000 * Math.hypot(actual[o] - expected[o], actual[o + 1] - expected[o + 1], actual[o + 2] - expected[o + 2]));
  }
  expect(worst).toBeLessThan(TOLERANCE);
  await enableThreads();
  expect(await shape(await ClothGpu.openCpu())).toEqual(actual);
  vi.unstubAllGlobals();
});
