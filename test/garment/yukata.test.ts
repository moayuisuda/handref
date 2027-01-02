import { Ray, Vector3 } from 'three';
import type { HandSide } from '../../src/hand/skeleton';
import { describe, expect, it } from 'vitest';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { garmentSpec, type WrapSpec } from '../../src/garment/garments';
import { FIGURES } from '../../src/torso/figures';
import { torsoAnglesById } from '../../src/torso/presets';
import { GARMENT_POSES } from '../../src/garment/poses';
import { gpu } from '../gpu';
import { selfCrossings } from '../selfIntersection';
import { specOf, meshOf } from './fixtures';
import { openings, inside } from './measure';
import { simulate, playPreset, standUp } from './playback';

describe('平裁的衣服', () => {
  const robe = garmentSpec('yukata', 'regular', 'female');
  const wrap = specOf('yukataSkirt') as WrapSpec;

  it.each(['yukata', 'yukataSkirt', 'daxiushan'] as const)('每条缝线两边的裁片逐段等长：没有吃势、省道（%s）', (kind) => {
    const { index, cut, panel } = meshOf(kind);
    const sides = new Map<string, { a: number; b: number; panel: number; length: number }>();
    let sewn = 0;
    for (let t = 0; t < index.length; t++) {
      const u = t % 3 === 2 ? t - 2 : t + 1;
      const [i, j] = index[t] < index[u] ? [t, u] : [u, t];
      const a = cut.index[i], b = cut.index[j];
      const side = { a, b, panel: panel[Math.floor(t / 3)], length: Math.hypot(cut.uv[2 * a] - cut.uv[2 * b], cut.uv[2 * a + 1] - cut.uv[2 * b + 1]) };
      const key = `${index[i]},${index[j]}`, mate = sides.get(key);
      if (!mate) sides.set(key, side);
      else if (mate.a !== a || mate.b !== b) {
        sewn += side.length;
        expect(Math.abs(side.length - mate.length), `${mate.panel}–${side.panel}`).toBeLessThan(0.0005);
      }
    }
    // 浴衣：背、脇、衽、袖付、袖下、衿付け合计；下裳：背、脇、衽；大袖衫：后中、侧缝、袖底、接袖、领襟
    expect(sewn).toBeGreaterThan({ yukata: 11, yukataSkirt: 4.5, daxiushan: 10 }[kind]);
  });

  it('身頃从裾到裾是一整片布，长出来的在腰上折三层，不是上下两截', () => {
    const { cut, index, panel, positions } = meshOf('yukata');
    const corners = Array.from(index.keys()).filter((c) => panel[Math.floor(c / 3)] === 0);
    const down = corners.map((c) => cut.uv[2 * cut.index[c] + 1]);
    expect(Math.max(...down) - Math.min(...down)).toBeCloseTo(2 * robe.body.length, 3);
    /** 左身頃后面离背缝 10 厘米处，从背后看过去有几层布 */
    const layers = (y: number) => {
      const ray = new Ray(new Vector3(0.1, y, -1), new Vector3(0, 0, 1)), [a, b, c] = [new Vector3(), new Vector3(), new Vector3()];
      let count = 0;
      for (let t = 0; t < corners.length; t += 3) {
        [a, b, c].forEach((p, k) => p.fromArray(positions, 3 * index[corners[t + k]]));
        if (ray.intersectTriangle(a, b, c, false, new Vector3())?.z! < 0) count++;
      }
      return count;
    };
    expect(layers(robe.ohashori.bottom + 0.03)).toBe(3);
    expect(layers(robe.ohashori.bottom - 0.1)).toBe(1);
  });

  it('袖口、身八つ口和振り都敞着', () => {
    const { index, positions, panel, sash } = meshOf('yukata');
    const loops = openings(index.subarray(0, 3 * panel.indexOf(sash!)));
    // 袖口左右各一；身八つ口与振り在袖付止まり相接，左右各一圈；其余是裾、衿下、衿外沿连成的一圈
    expect(loops).toHaveLength(5);
    const outer = loops.map((loop) => Math.min(...loop.map((v) => Math.abs(positions[3 * v]))));
    expect(outer.filter((x) => x > 0.5)).toHaveLength(2);
    expect(outer.filter((x) => x > 0.05 && x < 0.5)).toHaveLength(2);
  });

  it('旧数据选着男款时，浴衣仍按女式裁，穿在全身人台上', () => {
    expect(meshOf('yukata').figure).toBe(FIGURES.full);
    expect(garmentSpec('yukata', 'regular', 'male')).toBe(robe);
  });

  /** 从正前方看，左右两片重叠的地方是左片在外 */
  function checkLeftOutside({ positions: x, mesh: { index, panel } }: ClothSimulation, sideOf: (panel: number) => number, heights: number[]): void {
    const a = new Vector3(), b = new Vector3(), c = new Vector3(), hit = new Vector3();
    const ray = new Ray(new Vector3(), new Vector3(0, 0, -1));
    let overlaps = 0;
    for (const y of heights) for (const across of [-0.03, 0, 0.03]) {
      ray.origin.set(across, y, 1);
      const depth = { 1: -Infinity, [-1]: -Infinity } as Record<number, number>;
      for (let t = 0; t < index.length; t += 3) {
        const side = sideOf(panel[t / 3]);
        if (!side) continue;
        a.fromArray(x, 3 * index[t]);
        b.fromArray(x, 3 * index[t + 1]);
        c.fromArray(x, 3 * index[t + 2]);
        if (ray.intersectTriangle(a, b, c, false, hit)) depth[side] = Math.max(depth[side], hit.z);
      }
      if (!Number.isFinite(depth[-1]) || !Number.isFinite(depth[1])) continue;
      overlaps++;
      expect(depth[1], `${across}, ${y}`).toBeGreaterThan(depth[-1]);
    }
    expect(overlaps).toBeGreaterThan(2);
  }

  /** 前臂朝前的手：袖子没被手臂带着拧过去时，两层布平着垂下，袖口的最低处就是袖口下的缝 */
  const cuffsForward: Record<string, HandSide[]> = { hold: ['left', 'right'], reach: ['left', 'right'], twist: ['right'] };
  /** 袖口边比袖口下的缝多耷拉多少（米）：平着垂下时约 3 厘米，被手臂带着拧过去时 5 厘米以上 */
  function cuffSag({ positions: x, mesh: { index, positions: rest, panel, sash } }: ClothSimulation, side: HandSide): number {
    const sign = side === 'left' ? 1 : -1;
    const rim = openings(index.subarray(0, 3 * panel.indexOf(sash!))).find((loop) => loop.every((v) => sign * rest[3 * v] > 0.5))!;
    // 打版时手臂抬平，袖口下的缝在最低处
    const seam = rim.reduce((low, v) => (rest[3 * v + 1] < rest[3 * low + 1] ? v : low));
    return x[3 * seam + 1] - Math.min(...rim.map((v) => x[3 * v + 1]));
  }

  it.each(GARMENT_POSES.yukata)('浴衣从站立换到各个姿势，停稳后不穿进人台、不穿过自己和腰带（%s）', async (id) => {
    const mesh = meshOf('yukata'), cloth = new ClothSimulation(gpu, mesh, robe.fabric);
    /** 帯和它压住的布跟着腰走，是一个硬圈，扭腰时里面看不见的几层会陷进腰里，单独检查露在外面的帯 */
    const tied = (v: number) => {
      let all = true;
      cloth.surface.influences(v, (p) => { all &&= mesh.pinned[p] === 1; });
      return all;
    };
    const obi = new Set(mesh.index.filter((_, c) => mesh.panel[Math.floor(c / 3)] === mesh.sash));
    try {
      const restart = await standUp(cloth, robe.fabric);
      const { asleepAt } = await playPreset(cloth, restart, id, 30, 300);
      expect(asleepAt).toBeGreaterThan(0);
      expect(inside(cloth, tied)).toBe(0);
      for (const v of obi) expect(cloth.body.distance(...(cloth.positions.subarray(3 * v, 3 * v + 3) as unknown as [number, number, number]), cloth.body.parts.core)).toBeGreaterThan(0);
      expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
      if (cuffsForward[id]) for (const side of cuffsForward[id]) expect(cuffSag(cloth, side), side).toBeLessThan(0.04);
      if (id === GARMENT_POSES.yukata[0]) checkLeftOutside(cloth, (p) => (p < 2 ? 1 : p > 2 && p < 5 ? -1 : 0), [0.3, 0.6, 0.9, 1.25, 1.27]);
    } finally {
      cloth.dispose();
    }
  });

  // 从站立出发的姿势查不出：袖子夹在腋下时再转身，腰带带着衣身走，会从夹住的布里穿过去
  it.each([['raise', 'twist'], ['seizaHands', 'sideSitHands']])('浴衣从一个姿势直接换到另一个，袖子和衣身不互相穿过（%s → %s）', async (from, to) => {
    const mesh = meshOf('yukata'), cloth = new ClothSimulation(gpu, mesh, robe.fabric);
    try {
      const restart = await standUp(cloth, robe.fabric);
      await playPreset(cloth, restart, from, 60, 360);
      const { asleepAt } = await simulate(cloth, torsoAnglesById(from), [[torsoAnglesById(to), 7, 400]], 60);
      expect(asleepAt).toBeGreaterThan(0);
      expect(selfCrossings(cloth.positions, mesh.index)).toHaveLength(0);
      expect(inside(cloth)).toBe(0);
    } finally {
      cloth.dispose();
    }
  });

  // 网格比布层间距容得下的还细时，同一层布的邻居会互相推，蝴蝶结原地抖个不停，衣服停不下来，每帧还要多查几次碰撞
  it('站着不动时，蝴蝶结随衣身一起静下来', async () => {
    const mesh = meshOf('yukata'), cloth = new ClothSimulation(gpu, mesh, robe.fabric);
    try {
      (await standUp(cloth, robe.fabric))();
      await simulate(cloth, mesh.stand, [[mesh.stand, 5, 60]], 60);
      const sash = new Set(mesh.index.subarray(3 * mesh.panel.indexOf(mesh.sash!)));
      let fastest = 0;
      for (let i = 0; i < 10; i++) {
        const before = cloth.positions.slice();
        await cloth.step(new Vector3(0, -9.8, 0), 1 / 60);
        for (const v of sash) fastest = Math.max(fastest, 60 * Math.hypot(...[0, 1, 2].map((k) => cloth.positions[3 * v + k] - before[3 * v + k])));
      }
      expect(fastest).toBeLessThan(0.1);
    } finally {
      cloth.dispose();
    }
  });

  // 前面叠着两层布，跪下时一起压在小腿下面：离地留的空隙只够一层对折，布就会穿过自己
  it.each([30, 60])('下裳跪坐时，压在腿下的两层前襟不穿过自己（每秒 %i 帧）', async (fps) => {
    const cloth = new ClothSimulation(gpu, meshOf('yukataSkirt'), wrap.fabric);
    try {
      const restart = await standUp(cloth, wrap.fabric);
      await playPreset(cloth, restart, 'seiza', fps);
      expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
    } finally {
      cloth.dispose();
    }
  });

  it('下裳左片在外', async () => {
    const cloth = new ClothSimulation(gpu, meshOf('yukataSkirt'), wrap.fabric);
    try {
      await standUp(cloth, wrap.fabric);
      checkLeftOutside(cloth, (p) => (p === 0 ? 0 : p < 4 ? 1 : -1), [0.3, 0.6, 0.9]);
    } finally {
      cloth.dispose();
    }
  });
});
