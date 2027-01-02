import { Box3, Vector3 } from 'three';
import { GripMotion } from '../../src/ui/ClothDrag';
import { describe, expect, it } from 'vitest';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { CALM, DEFAULT_WIND } from '../../src/garment/Wind';
import { DETAIL, remeshed } from '../../src/garment/garments';
import { buildGarment, type GarmentMesh } from '../../src/garment/pattern';
import { torsoAnglesById } from '../../src/torso/presets';
import { SIDES, TORSO_CHILD, limbName, torsoJoint } from '../../src/torso/skeleton';
import { gpu } from '../gpu';
import { selfCrossings } from '../selfIntersection';
import { framesOf, specOf, meshOf } from './fixtures';
import { openings, measureEdges, coverageAlong, piercedLegs, foldDirections, deepestSink } from './measure';
import { simulate, standUp } from './playback';

/** 从显示曲面取抓点，经过与页面一致的细分权重映射。 */
function gripAt(cloth: ClothSimulation, target: Vector3) {
  const { cut, positions } = cloth.surface;
  const index = cloth.holes?.index ?? cut.index;
  const point = (v: number) => new Vector3().fromArray(positions, 3 * cloth.source[v]);
  let nearest = Infinity, face = 0;
  for (let t = 0; t < index.length; t += 3) {
    const distance = point(index[t]).distanceToSquared(target);
    if (distance < nearest) [nearest, face] = [distance, t];
  }
  const vertices: [number, number, number] = [index[face], index[face + 1], index[face + 2]];
  const center = () => vertices.reduce((p, v) => p.add(point(v)), new Vector3()).divideScalar(3);
  return { vertices, center };
}

// 抓之前选定同一小块布，避免被拉长的边离开测量范围。只计伸长，折叠造成的压缩不能抵消拉伸。
function gripStrain(mesh: GarmentMesh, positions: Float32Array, start: Vector3) {
  const edges: [number, number, number][] = [];
  const point = new Vector3();
  measureEdges(positions, mesh, (a, b, _, rest) => {
    if (point.fromArray(positions, a).distanceTo(start) < 0.05) edges.push([a, b, rest]);
  });
  return (x: Float32Array) => {
    let sum = 0;
    for (const [a, b, rest] of edges) {
      const length = Math.hypot(x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2]);
      sum += Math.max(0, length / rest - 1) ** 2;
    }
    return Math.sqrt(sum / edges.length);
  };
}

describe('服装预设起步和布料拉扯', () => {
  it.each(['shirt', 'coat', 'down', 'yukata', 'daxiushan', 'trousers'] as const)('弯曲四肢后原地重铺，衣袖和裤管留在当前姿态并重新下落（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const angles = torsoAnglesById(kind === 'trousers' ? 'squat' : 'raise');
    const height = () => cloth.positions.reduce((sum, x, i) => i % 3 === 1 ? sum + x : sum, 0) / (cloth.positions.length / 3);
    try {
      await standUp(cloth, specOf(kind).fabric);
      const { frames } = await simulate(cloth, mesh.stand, [[angles, 5, 180]], 30);
      const before = height();
      await cloth.redrape(gravity);
      const lifted = height();
      expect(cloth.body.travelTo(frames)).toBeLessThan(mesh.cell);
      expect(lifted).toBeGreaterThan(before);
      await simulate(cloth, angles, [[angles, 5, 90]], 30);
      expect(height()).toBeLessThan(lifted);
      if (kind === 'trousers') expect(piercedLegs(cloth, mesh.index)).toBe(0);
      // 浴衣、大袖衫的袖口宽，举手时滑到肘部以上，不裹着小臂
      else if (kind === 'yukata' || kind === 'daxiushan') expect(selfCrossings(cloth.positions, mesh.index)).toHaveLength(0);
      else for (const side of SIDES) {
        // 举手时袖口会往肘部滑。沿前臂中段的横截面向四周发射射线，检查袖管仍包围手臂。
        const elbow = torsoJoint(limbName('elbow', side));
        const { p, q } = cloth.pose;
        const center = p[elbow].clone().lerp(p[TORSO_CHILD[elbow]], 0.5);
        const axis = p[elbow].clone().sub(p[TORSO_CHILD[elbow]]).normalize();
        const radial = new Vector3(0, 0, 1).applyQuaternion(q[elbow]).projectOnPlane(axis).normalize();
        for (let i = 0; i < 4; i++) {
          expect(coverageAlong(cloth.surface, radial)(center), side).toBe(true);
          radial.applyAxisAngle(axis, Math.PI / 2);
        }
      }
    } finally {
      cloth.dispose();
    }
  });

  it.each(['持续抓住', '快拖松手'])('蹲姿重铺后能沿大腿把叠在一起的百褶裙边拖向膝盖，松手后不会整片弹回（%s）', async (gesture) => {
    const spec = specOf('pleated');
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    const squat = torsoAnglesById('squat');
    const gravity = new Vector3(0, -9.8, 0);
    try {
      await cloth.prepareStanding(gravity);
      await cloth.drape(framesOf(squat, mesh.figure));
      await simulate(cloth, squat, [[squat, 5, 120]], 30);
      const hem = openings(mesh.index).find(([v]) => !mesh.pinned[v])!;
      const side = new Vector3(0.19, 0.24, 0.21);
      const at = (v: number) => new Vector3().fromArray(cloth.positions, 3 * v);
      const edge = hem.reduce((a, b) => at(a).distanceToSquared(side) < at(b).distanceToSquared(side) ? a : b);
      const neighbors = hem.filter((v) => v !== edge && at(v).distanceTo(at(edge)) < mesh.cell * 2);
      const nearbyZ = () => neighbors.reduce((sum, v) => sum + at(v).z, 0) / neighbors.length;
      const before = nearbyZ();
      const { vertices, center } = gripAt(cloth, at(edge));
      const start = center();
      // 裙边搭在大腿上，越靠近膝盖能拖的行程越短，按起点到膝盖的距离算
      const room = cloth.pose.p[torsoJoint('knee-left')].z - start.z;
      // 从斜上方侧看，向前拖 20 cm。鼠标只能沿屏幕平面移动。
      const drag = new Vector3(0, 0.025, 0.2).projectOnPlane(new Vector3(0.92, 0.5, 0.28).normalize());
      const motion = new GripMotion({ id: 1, vertices, weights: [1 / 3, 1 / 3, 1 / 3], offset: [0, 0, 0] });
      const quick = gesture === '快拖松手';
      if (quick) {
        // 整个手势发生在 Worker 正在解上一帧时。
        motion.move(drag);
        motion.finish(new Box3().setFromArray(cloth.positions).getSize(new Vector3()).length() / 2);
      }
      for (let i = 1; i <= 24; i++) {
        if (!quick) motion.move(drag.clone().multiplyScalar(Math.min(1, i / 5)));
        const grab = motion.sample(1 / 30);
        if (i === 24 && quick) expect(grab).toBeNull();
        await cloth.step(gravity, 1 / 30, CALM, grab);
        if (i === 5 || i === 10 || i === 24) {
          expect(piercedLegs(cloth, mesh.index)).toBe(0);
          expect(selfCrossings(cloth.positions, mesh.index)).toHaveLength(0);
          expect(foldDirections(cloth.positions, mesh)).not.toContain(-1);
          expect(selfCrossings(cloth.surface.positions, cloth.surface.index), `显示面第 ${i} 帧`).toHaveLength(0);
        }
      }
      if (!quick) expect(center().z - start.z).toBeGreaterThan(drag.z / 2);
      // 同一段裙边应整体移到前方，不能只把命中的一个三角形拉成尖角。
      expect(nearbyZ() - before).toBeGreaterThan(room / 5);
      await simulate(cloth, squat, [[squat, 5, 36]], 30);
      expect(center().z - start.z).toBeGreaterThan(room / 5);
      expect(selfCrossings(cloth.positions, mesh.index)).toHaveLength(0);
      expect(foldDirections(cloth.positions, mesh)).not.toContain(-1);
      expect(selfCrossings(cloth.surface.positions, cloth.surface.index), '松手后的显示面').toHaveLength(0);
      expect(piercedLegs(cloth, mesh.index)).toBe(0);
    } finally {
      cloth.dispose();
    }
  });

  it('蹲着把长裙朝膝盖外侧拽，松手后大腿不从粗网格的布面里顶出来', async () => {
    const spec = remeshed(specOf('skirt'), DETAIL.fast), mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric), squat = torsoAnglesById('squat');
    try {
      await standUp(cloth, spec.fabric);
      await simulate(cloth, mesh.stand, [[squat, 7, 180]], 60, DEFAULT_WIND);
      const { vertices } = gripAt(cloth, new Vector3(0.12, 0.45, 0.29));
      // 指针落在大腿的另一侧：直线拽过去要穿过腿
      const to = new Vector3(0, -0.12, 0.18);
      for (let i = 1; i <= 60; i++) {
        const offset = to.clone().multiplyScalar(Math.min(1, i / 36)).toArray();
        await cloth.step(new Vector3(0, -9.8, 0), 1 / 60, DEFAULT_WIND, { id: 1, vertices, weights: [1 / 3, 1 / 3, 1 / 3], offset });
      }
      await simulate(cloth, squat, [[squat, 7, 90]], 60, DEFAULT_WIND);
      expect(deepestSink(cloth, mesh.index)).toBeLessThan(0.015);
    } finally {
      cloth.dispose();
    }
  });

  // 款式、抓取高度、指针到达目标的帧数、保持抓取时的最小横向行程（米）。
  it.each([
    ['shirt', 1.05, 1, 0.05],
    ['trousers', 0.3, 1, 0.07],
    ['pleated', 0.61, 1, 0.1],
    ['coat', 1.05, 12, 0.07],
    ['down', 1.05, 12, 0.08],
    ['skirt', 0.61, 12, 0.14],
  ] as const)('抓住已静止的布，短拖立即跟手，松手后回落并再次静止（%s）', async (kind, height, dragFrames, minTravel) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const stand = mesh.stand;
    try {
      await cloth.prepareStanding(gravity);
      const { asleepAt } = await simulate(cloth, stand, [[stand, 5, 240]], 30);
      expect(asleepAt).toBeGreaterThan(0);
      const { vertices, center } = gripAt(cloth, new Vector3(0.12, height, 0.17));
      const start = center();
      const strain = gripStrain(mesh, cloth.positions, start);
      const drag = async (frame: number) => {
        const progress = Math.min(frame / dragFrames, 1);
        await cloth.step(gravity, 1 / 30, CALM, {
          id: 1, vertices, weights: [1 / 3, 1 / 3, 1 / 3], offset: [0.15 * progress, 0.085 * progress, 0],
        });
        expect(strain(cloth.positions), `抓取第 ${frame} 帧`).toBeLessThan(0.12);
      };
      // 一步拉到目标时检查起步响应，连续拖动到一半时要求跟上至少一半的横向行程。
      for (let i = 1; i <= 6; i++) await drag(i);
      const moved = center().sub(start);
      expect(moved.x).toBeGreaterThan(dragFrames === 1 ? 0.03 : 0.075 / 2);
      expect(moved.y).toBeGreaterThan(0.005);
      for (let i = 7; i <= 40; i++) await drag(i);
      // 手按住不动时布也要停稳：一秒后抓着的那一小块不再抖，随后整件停住，不再计算
      let held = center(), stopped = false;
      for (let i = 41; i <= 240 && !stopped; i++) {
        stopped = !await cloth.step(gravity, 1 / 30, CALM, { id: 1, vertices, weights: [1 / 3, 1 / 3, 1 / 3], offset: [0.15, 0.085, 0] });
        if (i > 70) expect(center().distanceTo(held), `按住第 ${i} 帧`).toBeLessThan(0.002);
        held = center();
      }
      expect(stopped).toBe(true);
      const pulled = center();
      expect(pulled.x - start.x).toBeGreaterThan(minTravel);
      if (mesh.figure.grounded) expect(piercedLegs(cloth, mesh.index)).toBe(0);
      expect(selfCrossings(cloth.positions, mesh.index)).toHaveLength(0);
      const released = await simulate(cloth, stand, [[stand, 5, 240]], 30);
      expect(released.asleepAt).toBeGreaterThan(0);
      expect(center().distanceTo(start)).toBeLessThan(pulled.distanceTo(start) / 2);
    } finally {
      cloth.dispose();
    }
  });
});
