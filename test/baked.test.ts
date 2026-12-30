import { readFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { simulateStanding } from '../bench/baked';
import { selfCrossings } from './selfIntersection';
import { BAKED_FILES, bakedDress, defaultFrames } from '../src/garment/baked';
import { poseArrays } from '../src/garment/clothProtocol';
import { defaultWind } from '../src/garment/garments';

// Node 的 fetch 不认 file: 地址
beforeEach(() => vi.stubGlobal('fetch', async (url: URL) => new Response(readFileSync(url))));
afterEach(() => vi.unstubAllGlobals());

const furthest = (a: Float32Array, b: Float32Array) => a.reduce((max, v, i) => Math.max(max, Math.abs(v - b[i])), 0);

it.each(BAKED_FILES)('$name 预先算好的布形与现在的版型、面料、姿势、求解器一致，过期时运行 npm run bake-garments', async ({ options }) => {
  const baked = (await bakedDress(options))!;
  const { cloth, standing } = await simulateStanding(options);
  try {
    expect(baked.standing.positions.length).toBe(standing.length);
    expect(furthest(baked.standing.positions, standing)).toBeLessThan(1e-3);
    // 默认姿势的布形放回人台，继续模拟半秒，停稳的只会再垂一点，吹着风的随风摆，都不该被弹开
    const frames = defaultFrames(options.kind, cloth.mesh.figure);
    expect(await cloth.restore({ ...cloth.snapshot(), particles: baked.posed, pose: poseArrays(frames) })).toBe(true);
    cloth.head(frames);
    expect(selfCrossings(baked.posed, cloth.mesh.index)).toEqual([]);
    // 还原后布是静止的，没有风时用感觉不到的微风唤醒
    const wind = defaultWind(options.kind), blown = wind.speed > 0;
    for (let f = 0; f < 30; f++) await cloth.step(new Vector3(0, -9.8, 0), 1 / 60, blown ? wind : { ...wind, speed: 1e-6 });
    expect(furthest(baked.posed, cloth.positions)).toBeLessThan(blown ? 0.15 : 0.015);
  } finally {
    cloth.dispose();
  }
});
