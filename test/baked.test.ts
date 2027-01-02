import { readFileSync } from 'node:fs';
import { Vector3 } from 'three';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { simulateStanding } from '../bench/baked';
import { selfCrossings } from './selfIntersection';
import { BAKED_DRESSES, bakedPose, bakedStanding, presetFrames } from '../src/garment/baked';
import { defaultWind } from '../src/garment/garments';

// Node 的 fetch 不认 file: 地址
beforeEach(() => vi.stubGlobal('fetch', async (url: URL) => new Response(readFileSync(url))));
afterEach(() => vi.unstubAllGlobals());

const furthest = (a: Float32Array, b: Float32Array) => a.reduce((max, v, i) => Math.max(max, Math.abs(v - b[i])), 0);

it.each(BAKED_DRESSES)('$name 预先算好的布形与现在的版型、面料、姿势、求解器一致，过期时运行 npm run bake-garments', async ({ options, presets }) => {
  const stood = (await bakedStanding(options))!;
  const { cloth, standing } = await simulateStanding(options);
  try {
    expect(stood.positions.length).toBe(standing.length);
    expect(furthest(stood.positions, standing)).toBeLessThan(1e-3);
    const wind = defaultWind(options.kind), blown = wind.speed > 0;
    for (const preset of presets) {
      // 放回人台继续模拟半秒，停稳的只会再垂一点（堆在膝前的布角能塌下两三厘米），吹着风的随风摆，都不该被弹开
      const baked = (await bakedPose(options, { preset, wind }))!;
      expect(baked.settled).toBe(true);
      expect(await cloth.restore(baked)).toBe(true);
      const shown = cloth.surface.positions.slice();
      cloth.head(presetFrames(preset, cloth.mesh.figure));
      expect(selfCrossings(baked.particles, cloth.mesh.index), preset).toEqual([]);
      // 还原后布是静止的，没有风时用感觉不到的微风唤醒。唤醒后回到动作用的网格，布点数变了，所以比显示的曲面
      for (let f = 0; f < 30; f++) await cloth.step(new Vector3(0, -9.8, 0), 1 / 60, blown ? wind : { ...wind, speed: 1e-6 });
      expect(furthest(shown, cloth.surface.positions), preset).toBeLessThan(blown ? 0.15 : 0.03);
    }
  } finally {
    cloth.dispose();
  }
});
