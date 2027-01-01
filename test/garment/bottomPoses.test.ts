import { Box3, MathUtils, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { ClothSimulation } from '../../src/garment/ClothSimulation';
import { BOTTOM_KINDS, type TrousersSpec } from '../../src/garment/garments';
import { GARMENT_POSES } from '../../src/garment/poses';
import { BOARD, STOOL } from '../../src/torso/stool';
import { SIDES, limbName, torsoJoint } from '../../src/torso/skeleton';
import { gpu } from '../gpu';
import { selfCrossings } from '../selfIntersection';
import { specOf, meshOf, sewnTrousers } from './fixtures';
import { openings, piercedLegs, creaseTurn } from './measure';
import { playPreset } from './playback';

// 沿同一段裤线比较弧长与弦长，区分膝窝折回的布和被压短的平面。
// 四条边足以跨过一道褶。用前片作对照，避免把正常的屈膝弧度也计成褶子。
function checkKneeFolds({ mesh, positions }: ClothSimulation, { leg }: TrousersSpec) {
  const next = new Map(mesh.folds.map(({ a, b }) => [a, b]));
  const at = (v: number) => new Vector3().fromArray(positions, v * 3);
  for (const side of SIDES) {
    const knee = mesh.bind.p[torsoJoint(limbName('knee', side))];
    let front = 0, back = 0;
    for (const { a } of mesh.folds) {
      const rest = new Vector3().fromArray(mesh.positions, a * 3);
      if (rest.x * knee.x < 0 || Math.abs(rest.y - knee.y) > leg.knee[1]) continue;
      const start = at(a);
      let v = a, length = 0;
      for (let i = 0; i < 4; i++) {
        const b = next.get(v)!;
        length += at(v).distanceTo(at(b));
        v = b;
      }
      const extra = length - start.distanceTo(at(v));
      if (rest.z > knee.z) front = Math.max(front, extra);
      else back = Math.max(back, extra);
    }
    expect(front, side).toBeLessThan(mesh.cell);
    expect(back, side).toBeGreaterThan(mesh.cell);
  }
}

// 侧视图里沿着袋口下方的侧缝量局部弯折。用弦作基准，允许整条缝随裤管倾斜。
function checkSideSeams({ mesh, positions }: ClothSimulation, spec: TrousersSpec) {
  const { curves } = sewnTrousers(spec);
  const depth = spec.leg.thigh[1];
  const span = Math.round(depth / (2 * mesh.cell));
  for (const side of SIDES) {
    const hip = mesh.bind.p[torsoJoint(limbName('hip', side))];
    const line = curves.get(side === 'right' ? 'side-R' : 'side-L')!;
    const point = (i: number) => new Vector3().fromArray(positions, 3 * line[i]);
    const offsets: number[] = [];
    for (let i = span; i + span < line.length; i++) {
      const drop = hip.y - mesh.positions[3 * line[i] + 1];
      if (drop < 0 || drop > 2 * depth) continue;
      const a = point(i - span), b = point(i), c = point(i + span);
      const z = MathUtils.lerp(a.z, c.z, MathUtils.inverseLerp(a.y, c.y, b.y));
      offsets.push(Math.abs(b.z - z));
    }
    expect(offsets.length).toBeGreaterThan(0);
    expect(Math.max(...offsets), side).toBeLessThan(spec.fabric.thickness);
  }
}

// 站姿下，裤脚不应被脚背顶翻，裤管外沿从大腿到脚踝应平顺收窄，不能贴着膝盖凹进去。
function checkStandingTrousers(cloth: ClothSimulation) {
  const { garment: mesh, positions } = cloth;
  checkSideSeams(cloth, specOf('trousers') as TrousersSpec);
  expect(creaseTurn(cloth, 0.22, 0.72, 0.95), '裤线锯齿').toBeLessThan(MathUtils.degToRad(4));
  const hems = openings(mesh.index).filter(([v]) => !mesh.pinned[v]);
  expect(hems).toHaveLength(2);
  for (const hem of hems) {
    const heights = hem.map((v) => positions[3 * v + 1]);
    expect(Math.max(...heights) - Math.min(...heights), '裤脚高差').toBeLessThan(mesh.cell);

    const side = Math.sign(mesh.positions[3 * hem[0]]);
    const outside = (height: number) => {
      let width = 0;
      for (let o = 0; o < positions.length; o += 3) {
        if (Math.abs(positions[o + 1] - height) < mesh.cell) width = Math.max(width, side * positions[o]);
      }
      return width;
    };
    const thigh = 0.75, ankle = 0.12;
    const top = outside(thigh), bottom = outside(ankle);
    for (const t of [0.25, 0.5, 0.75]) {
      const offset = outside(MathUtils.lerp(thigh, ankle, t)) - MathUtils.lerp(top, bottom, t);
      expect(Math.abs(offset), '裤管外沿偏移').toBeLessThan(mesh.cell);
    }
  }
}

// 以大腿轴为基准，在侧视图比较髋下和大腿后侧的裤面。大腿向膝盖收细，
// 若大腿根的碰撞体留在骨盆下，裤面会在离开髋部后反而鼓出数厘米。
function checkSquatTrousers({ mesh, positions, pose }: ClothSimulation) {
  const point = new Vector3();
  for (const side of SIDES) {
    const hip = pose.p[torsoJoint(limbName('hip', side))];
    const knee = torsoJoint(limbName('knee', side));
    const axis = pose.p[knee].clone().sub(hip).setX(0);
    const length = axis.length();
    axis.normalize();
    const down = new Vector3(0, -axis.z, axis.y);
    let root = -Infinity, thigh = -Infinity;
    for (let i = 0; i < positions.length; i += 3) {
      if (mesh.positions[i + 1] <= mesh.figure.rest[knee].y || positions[i] * hip.x <= 0) continue;
      point.fromArray(positions, i).sub(hip);
      const along = point.dot(axis), depth = point.dot(down);
      if (Math.abs(along) < mesh.cell) root = Math.max(root, depth);
      if (along > mesh.cell && along < length / 2) thigh = Math.max(thigh, depth);
    }
    expect(root, side).toBeGreaterThan(0);
    expect(thigh, side).toBeGreaterThan(0);
    expect(thigh - root, side).toBeLessThan(mesh.cell);
  }
}

// 以版型的前腰到门襟下端为取样区，坐下后仍跟踪同一批布点。允许几道局部褶子，避免整片一起鼓起。
function frontFolds({ garment: mesh, positions, body }: ClothSimulation, { waist }: TrousersSpec) {
  const front = new Uint8Array(mesh.pinned.length);
  const raised = new Set<number>();
  let total = 0, halfWidth = 0;
  for (let i = 0; i < mesh.pinned.length; i++) {
    const o = i * 3;
    if (mesh.pinned[i] || mesh.positions[o + 2] < 0.07 || mesh.positions[o + 1] < waist.top - waist.width - 0.175) continue;
    front[i] = 1;
    halfWidth = Math.max(halfWidth, Math.abs(mesh.positions[o]));
    total++;
    if (body.distance(positions[o], positions[o + 1], positions[o + 2]) > 0.02) raised.add(i);
  }
  // 即使贴着大腿，前片也可能翻折成横边。从上方量朝下的三角形投影，除以前片宽度得到平均折回深度。
  let underside = 0;
  // 按布面上的边找连续隆起，避免把上下错开的局部褶误算成一条。
  const parent = Uint32Array.from(mesh.pinned, (_, i) => i);
  const root = (i: number) => {
    while (i !== parent[i]) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (let t = 0; t < mesh.index.length; t += 3) {
    const i = mesh.index[t], j = mesh.index[t + 1], k = mesh.index[t + 2];
    if (front[i] && front[j] && front[k]) {
      const a = 3 * i, b = 3 * j, c = 3 * k;
      const dx = positions[b] - positions[a], dz = positions[b + 2] - positions[a + 2];
      underside += Math.max(0, dx * (positions[c + 2] - positions[a + 2]) - dz * (positions[c] - positions[a])) / 2;
    }
    for (let edge = 0; edge < 3; edge++) {
      const a = mesh.index[t + edge], b = mesh.index[t + (edge + 1) % 3];
      if (raised.has(a) && raised.has(b)) parent[root(b)] = root(a);
    }
  }
  const spans = new Map<number, [number, number]>();
  let widest = 0;
  for (const i of raised) {
    const x = mesh.positions[3 * i], group = root(i);
    const [lo, hi] = spans.get(group) ?? [x, x];
    spans.set(group, [Math.min(x, lo), Math.max(x, hi)]);
    widest = Math.max(widest, x - lo, hi - x);
  }
  return { share: raised.size / total, widest, depth: underside / (2 * halfWidth) };
}

describe('下装的布料模拟', () => {
  it.each(BOTTOM_KINDS)('换遍各个姿势：腿不戳穿布，布不掉到地面、凳面以下，停稳后不再计算（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const restart = await cloth.prepareStanding(new Vector3(0, -9.8, 0));
    for (const id of GARMENT_POSES.pleated) {
      const { asleepAt } = await playPreset(cloth, restart, id, 30);
      expect(piercedLegs(cloth, cloth.mesh.index), id).toBe(0);
      expect(asleepAt, id).toBeGreaterThan(0);
      const { positions: x, pose: { stool, board } } = cloth;
      let sunk = 0;
      const pressed = new Box3(), point = new Vector3();
      for (let o = 0; o < x.length; o += 3) {
        const onStool = board
          ? Math.abs(x[o]) < BOARD.width / 2 - BOARD.round && Math.abs(x[o + 2] - BOARD.z) < BOARD.depth / 2 - BOARD.round
          : Math.hypot(x[o], x[o + 2] - STOOL.z) < STOOL.radius - STOOL.round;
        if (onStool && cloth.mesh.positions[o + 2] < 0 && Math.abs(x[o + 1] - stool) < 0.02) pressed.expandByPoint(point.fromArray(x, o));
        sunk = Math.max(sunk, (onStool && x[o + 1] > (board ? stool - BOARD.height : stool / 2) ? stool : 0) - x[o + 1]);
      }
      expect(sunk, id).toBeLessThan(0.002);
      if (id === 'sit' && mesh.skirt) {
        // 裙后片应横跨凳面中心，不能只有一角擦到凳沿，或整片垂到凳后。
        expect(pressed.min.x).toBeLessThan(-0.04);
        expect(pressed.max.x).toBeGreaterThan(0.04);
        expect(pressed.min.z).toBeLessThan(BOARD.z - 0.03);
        expect(pressed.max.z).toBeGreaterThan(BOARD.z + 0.03);
      }
      if (kind === 'trousers' && id === 'upright') checkStandingTrousers(cloth);
      // 膝窝夹入的布层随动作采样率变化，和下面 20 帧的切换测试分别检查。
      if (kind === 'trousers' && id === 'squat') {
        expect(selfCrossings(x, cloth.mesh.index), id).toHaveLength(0);
        // 夹紧的布面细分后也不能翻面穿过相邻的褶层。
        expect(selfCrossings(cloth.surface.positions, cloth.surface.index), '蹲姿裤面').toHaveLength(0);
        checkSquatTrousers(cloth);
      }
      if (kind === 'trousers' && (id === 'sit' || id === 'kneesTogether')) {
        const spec = specOf(kind) as TrousersSpec;
        if (id === 'sit') checkKneeFolds(cloth, spec);
        const folds = frontFolds(cloth, spec);
        expect(folds.share, id).toBeLessThan(0.2);
        expect(folds.depth, id).toBeLessThan(mesh.cell);
        // 允许一条大腿上的局部折边，不允许连成横跨两腿的隆起。
        expect(folds.widest, id).toBeLessThan(0.2);
      }
    }
  });
});
