import { Vector2, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { lightAngles, lightDirection } from '../src/render/Lighting';
import { boxCamera, layerOf, LightBoxDrag, ROOM, wallPoint } from '../src/ui/lightBoxGeometry';

describe('光照盒子', () => {
  it('按在灯上时保持原来的光照方向，覆盖全部六个面', () => {
    const camera = boxCamera(4 / 3);
    const layers = new Set<string>();
    for (let azimuth = -180; azimuth < 180; azimuth += 15) {
      for (let elevation = -75; elevation <= 75; elevation += 15) {
        const bulb = new Vector3();
        wallPoint(lightDirection(azimuth, elevation, new Vector3()), bulb);
        const layer = layerOf(bulb, camera.position);
        const screen = bulb.clone().project(camera);
        const drag = new LightBoxDrag(camera, layer);
        const hit = drag.move(new Vector2(screen.x, screen.y), new Vector3())!;
        expect(hit.distanceTo(bulb)).toBeLessThan(1e-6);
        const angles = lightAngles(hit);
        expect(angles.azimuth).toBeCloseTo(azimuth === -180 ? 180 : azimuth);
        expect(angles.elevation).toBeCloseTo(elevation);
        layers.add(layer);
      }
    }
    expect(layers).toEqual(new Set(['near', 'far']));
  });

  it('越过六条外棱后直接沿相邻面移动，反向拖回时经过同一位置', () => {
    const camera = boxCamera(4 / 3);
    // 每条棱的中点，以及从屏幕中心往外拖时应该进入的面。
    const cases: [Vector3, number, number][] = [
      [new Vector3(-1, 0, 1), 0, -1], [new Vector3(1, 0, 1), 0, 1],
      [new Vector3(-1, 1, 0), 0, -1], [new Vector3(1, 1, 0), 0, 1],
      [new Vector3(0, -1, 1), 1, -1], [new Vector3(0, 1, -1), 2, -1],
    ];
    for (const [edge, axis, sign] of cases) {
      const screen = edge.multiply(ROOM).clone().project(camera);
      const drag = new LightBoxDrag(camera, 'near');
      const at = (t: number) => drag.move(new Vector2(screen.x, screen.y).multiplyScalar(t), new Vector3())!;
      const start = at(0.5);
      expect(at(1).distanceTo(edge)).toBeLessThan(1e-6);
      const beyond = at(1.02);
      expect(wallPoint(beyond, new Vector3())).toEqual({ axis, sign });
      expect(at(1.05).distanceTo(edge)).toBeGreaterThan(beyond.distanceTo(edge));
      expect(at(1.02).distanceTo(beyond)).toBeLessThan(1e-6);
      expect(at(0.5).distanceTo(start)).toBeLessThan(1e-6);
    }
  });

  it('斜穿顶点只跨面一次，拖回时不受指针采样频率影响', () => {
    const camera = boxCamera(4 / 3);
    for (const side of [-1, 1]) {
      for (const [y, z] of [[-1, 1], [1, 1], [1, -1]]) {
        const corner = new Vector3(side, y, z).multiply(ROOM);
        const screen = corner.clone().project(camera);
        const pointer = new Vector2(screen.x, screen.y);
        const drag = new LightBoxDrag(camera, 'near');
        const at = (t: number) => drag.move(pointer.clone().multiplyScalar(t), new Vector3())!;
        const start = at(0);
        const end = at(1.25);
        expect(layerOf(end, camera.position)).toBe('far');
        expect(at(1).distanceTo(corner)).toBeLessThan(1e-6);
        expect(at(0).distanceTo(start)).toBeLessThan(1e-6);
        at(1);
        expect(at(1.25).distanceTo(end)).toBeLessThan(1e-6);
        expect(at(0).distanceTo(start)).toBeLessThan(1e-6);
      }
    }
  });

  it('从留白进入远层后快速斜拖跨越多面，落点与分段拖动一致', () => {
    const camera = boxCamera(4 / 3);
    const origin = new Vector2(0.1, -0.2);
    const target = new Vector2(-3.5, 2.7);
    const run = (steps: number) => {
      const drag = new LightBoxDrag(camera, 'far');
      const hit = new Vector3();
      expect(drag.move(new Vector2(1, 1), hit)).toBeNull();
      drag.move(origin, hit);
      expect(layerOf(hit, camera.position)).toBe('far');
      const start = hit.clone();
      for (let i = 1; i <= steps; i++) {
        expect(drag.move(origin.clone().lerp(target, i / steps), hit)).not.toBeNull();
      }
      const end = hit.clone();
      drag.move(origin, hit);
      expect(hit.distanceTo(start)).toBeLessThan(1e-6);
      return end;
    };
    expect(run(1).distanceTo(run(120))).toBeLessThan(1e-6);
  });
});
