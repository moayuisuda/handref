import { Box3, type BufferGeometry, MathUtils, PerspectiveCamera, Ray, Triangle, Vector3 } from 'three';
import { GripMotion } from '../src/ui/ClothDrag';
import { garmentPoints } from '../src/app/garmentFraming';
import { TORSO_VIEWS } from '../src/app/views';
import { scenePoint } from '../src/garment/DressedForm';
import { fitPoints } from '../src/render/CameraRig';
import { describe, expect, it } from 'vitest';
import { BICEP_AT, TORSO_AXIS_Z } from '../src/garment/charts';
import { Buttonholes } from '../src/garment/Buttonholes';
import { CollarFit } from '../src/garment/CollarFit';
import { COLLAR_AROUND, COLLAR_ROW } from '../src/garment/trims';
import { ClothSurface } from '../src/garment/ClothSurface';
import { ClothSimulation } from '../src/garment/ClothSimulation';
import { BOTTOM_KINDS, GARMENT_KINDS, DEFAULT_PLEATED_LENGTH, PLEATED_LENGTH, SHARPNESS_RANGE, SHIRT_FITS, SLEEVE_LENGTH, STIFFNESS_RANGE, TOP_KINDS, garmentSpec, resizePleats, sizedGarment, tunedFabric, type PleatedSpec, type BottomSpec, type GarmentKind, type GarmentSpec, type TopKind, type TopSpec, type TrousersSpec } from '../src/garment/garments';
import { CALM, DEFAULT_WIND, type WindState } from '../src/garment/Wind';
import { draftGarment } from '../src/garment/draft';
import { draftTrousers } from '../src/garment/draftTrousers';
import { sew, type Sewn } from '../src/garment/panelMesh';
import { PATTERN_ANGLES, buildGarment, patternFrames, type GarmentMesh } from '../src/garment/pattern';
import { BodyShape } from '../src/torso/bodyShape';
import { FABRIC_ID, poseArrays, readPose } from '../src/garment/clothProtocol';
import { bindLegs, buildDressForm, PosedLegs } from '../src/torso/dressForm';
import { FIGURES, RIB_CUT, HALVES, UPPER_FIGURES, figureFor } from '../src/torso/figures';
import { jointDofs, TORSO_DOFS, TORSO_LOWER, TORSO_UPPER, createTorsoPose, restTorsoAngles, torsoPoseFromAngles, type TorsoAngles, type TorsoDofKey } from '../src/torso/joints';
import { FIRST_PRESET, presetSeat, standingAngles, TORSO_PRESETS, torsoAnglesById, torsoAnglesFromSpec } from '../src/torso/presets';
import { dofArc, draggedPoint, handleAxes, ringThrough, slideAlong } from '../src/torso/arcs';
import { follow } from '../src/torso/orbit';
import { HANDLES, reach } from '../src/torso/reach';
import { ARM_RADIUS, approach, nearestClearance } from '../src/torso/limbRoom';
import { BOARD, FLOOR, STOOL, type Support, standInFront, visibleStoolHeight } from '../src/torso/stool';
import { PELVIS, SIDES, TORSO_CHILD, TORSO_JOINTS, TORSO_JOINT_COUNT, TORSO_PARENT, limbName, createFrames, interpolateFrames, torsoForwardKinematics, torsoJoint, type TorsoFrames } from '../src/torso/skeleton';
import { INFLUENCES } from '../src/torso/skinning';
import { COMPRESSED_GAP, PLACKET_GAP, SHANK_LENGTH, SLOT_HALF, SLOT_RADIUS, SHANK_RADIUS, type Fastener } from '../src/garment/placket';
import { loadTestLegs } from './assets';
import { gpu } from './gpu';
import { selfCrossings } from './selfIntersection';

/** 不特别说明时用的人台 */
const BODY = FIGURES.upper.female;
const forms = [...Object.values(FIGURES.upper), FIGURES.lower];
const shirts = UPPER_FIGURES.flatMap((figure) => SHIRT_FITS.map((fit) => [figure, fit] as const));
const framesOf = (angles: ArrayLike<number>, figure = BODY, seat: Support = true): TorsoFrames =>
  torsoForwardKinematics(torsoPoseFromAngles(angles, createTorsoPose()), createFrames(figure), seat);

async function legSkin() {
  const legs = await loadTestLegs();
  return { points: legs.getAttribute('position'), skin: bindLegs(legs, FIGURES.lower) };
}

/** 站姿有髋内旋。比较皮肤与碰撞体前，两者都要从绑定姿态转到站姿。 */
async function standingLegs() {
  const figure = FIGURES.lower;
  const frames = framesOf(standingAngles(figure), figure);
  const { points, skin } = await legSkin();
  skin.setPose(frames);
  const positions = points.clone();
  const out = new Float32Array(3);
  for (let i = 0; i < points.count; i++) {
    skin.apply(i, points.getX(i), points.getY(i), points.getZ(i), false, out, 0);
    positions.setXYZ(i, out[0], out[1], out[2]);
  }
  return { positions, body: new BodyShape(figure).setPose(frames) };
}

describe('衣褶自动取景', () => {
  it('手机和桌面上，上下装站姿占满可用高度的至少四分之三，所有预设的人台网格都在工具栏上方', async () => {
    const { points, skin } = await legSkin();
    const vertex = new Float32Array(3);
    for (const figure of forms) {
      const upper = figure.half === 'upper';
      const spec = garmentSpec(upper ? 'shirt' : 'pleated', 'regular', figure === FIGURES.upper.male ? 'male' : 'female');
      const parts = upper ? buildDressForm(figure) : [];
      for (const { id } of TORSO_PRESETS[figure.half]) {
        const pose = framesOf(torsoAnglesById(id), figure);
        const bounds = garmentPoints(pose, spec);
        // 用实际显示网格独立检查取景，避免只测用于估算范围的碰撞体。
        const mesh: Vector3[] = [];
        if (upper) {
          for (const { joint, geometry } of parts) {
            const positions = geometry.getAttribute('position');
            for (let i = 0; i < positions.count; i++) {
              mesh.push(new Vector3().fromBufferAttribute(positions, i).applyQuaternion(pose.q[joint]).add(pose.p[joint]));
            }
          }
        } else {
          skin.setPose(pose);
          for (let i = 0; i < points.count; i++) {
            skin.apply(i, points.getX(i), points.getY(i), points.getZ(i), false, vertex, 0);
            mesh.push(new Vector3().fromArray(vertex));
          }
        }
        for (const point of mesh) scenePoint(figure, point, point);
        for (const [width, height, toolbar] of [[375, 326, 46], [948, 664, 54], [300, 405, 54]]) {
          const camera = new PerspectiveCamera(35, width / height, 0.01, 20);
          for (const view of TORSO_VIEWS) {
            const label = [id, width, view.id].join(' ');
            const { center, distance } = fitPoints(camera, view.direction, view.up, bounds, toolbar / height);
            camera.position.copy(center).addScaledVector(view.direction, distance);
            camera.lookAt(center);
            camera.updateMatrixWorld();
            const screen = new Box3();
            const projected = new Vector3();
            for (const point of mesh) screen.expandByPoint(projected.copy(point).project(camera));
            expect(Math.max(-screen.min.x, screen.max.x, screen.max.y), label).toBeLessThan(1);
            expect(screen.min.y, label).toBeGreaterThan(-1 + 2 * toolbar / height);
            if (id === FIRST_PRESET[figure.half] && view.id === 'torso-34') {
              expect((screen.max.y - screen.min.y) / (2 * (1 - toolbar / height)), label).toBeGreaterThan(0.75);
            }
          }
        }
      }
    }
  });
});

describe('人台的关节', () => {
  it('预设姿势都在各关节的活动范围内', () => {
    for (const preset of HALVES.flatMap((half) => TORSO_PRESETS[half])) {
      torsoAnglesById(preset.id).forEach((a, i) => {
        const label = `${preset.id} ${TORSO_JOINTS[TORSO_DOFS[i].joint]} ${TORSO_DOFS[i].key}`;
        expect(a, label).toBeGreaterThanOrEqual(TORSO_LOWER[i] - 1e-9);
        expect(a, label).toBeLessThanOrEqual(TORSO_UPPER[i] + 1e-9);
      });
    }
  });

  it('姿态传给 Worker 再读回（单精度），人台算作没有动：否则布料停不下来，也走不到路线上的下一个姿态', () => {
    for (const figure of forms) {
      for (const { id } of TORSO_PRESETS[figure.half]) {
        const frames = framesOf(torsoAnglesById(id), figure);
        expect(new BodyShape(figure).setPose(frames).travelTo(readPose(poseArrays(frames), createFrames(figure))), id).toBeLessThan(5e-6);
      }
    }
  });

  it('各人台的预设姿势里手臂与身体之间、两腿之间都放得下衣服', () => {
    for (const figure of forms) {
      for (const { id } of TORSO_PRESETS[figure.half]) expect(Math.min(...nearestClearance(framesOf(torsoAnglesById(id), figure))), id).toBeGreaterThan(0);
    }
  });

  it('站立时双脚平踩地面，骨盆落在支撑范围中间', () => {
    const figure = FIGURES.lower;
    const { p, q, stool } = framesOf(torsoAnglesById('upright'), figure);
    const ankles = SIDES.map((side) => torsoJoint(limbName('ankle', side)));
    for (const ankle of ankles) {
      const up = new Vector3(0, 1, 0).applyQuaternion(q[ankle]);
      expect(up.y).toBeCloseTo(1, 5);
      expect(p[ankle].y).toBeCloseTo(figure.rest[ankle].y, 4);
    }
    expect(p[ankles[0]].x + p[ankles[1]].x).toBeCloseTo(2 * p[torsoJoint('pelvis')].x, 4);
    // 并腿时膝盖也要收拢，只把脚踝摆到一起会形成弓腿。
    const span = (joint: 'knee' | 'ankle') => 2 * Math.abs(p[torsoJoint(limbName(joint, 'right'))].x);
    expect(span('knee')).toBeLessThan(0.15);
    expect(span('ankle')).toBeLessThan(0.12);
    expect(stool).toBe(0);
  });

  it('蹲姿臀部收低，双膝靠拢高于髋部，不升起凳子', () => {
    const figure = FIGURES.lower;
    const squat = framesOf(torsoAnglesById('squat'), figure);
    const { p, stool } = squat;
    expect(stool).toBe(0);
    const standing = framesOf(standingAngles(figure), figure);
    const midway = createFrames(figure);
    for (let i = 1; i < 10; i++) expect(interpolateFrames(standing, squat, i / 10, midway).stool).toBe(0);
    for (const side of SIDES) {
      const hip = p[torsoJoint(limbName('hip', side))];
      const knee = p[torsoJoint(limbName('knee', side))];
      const ankle = p[torsoJoint(limbName('ankle', side))];
      expect(hip.y - ankle.y).toBeLessThan(0.19);
      expect(knee.y - hip.y).toBeGreaterThan(0.15);
      expect(Math.abs(knee.x)).toBeLessThan(Math.abs(hip.x));
      expect(knee.z - ankle.z).toBeGreaterThan(0.2);
    }
  });

  it('深蹲时腰头上方的躯干向膝盖前倾，前腰仍给布留出间隙', async () => {
    const figure = FIGURES.lower;
    const frames = framesOf(torsoAnglesById('squat'), figure);
    const { points, skin } = await legSkin();
    skin.setPose(frames);
    const { waist } = specOf('trousers') as TrousersSpec;
    // 跟踪同一片蒙皮的前移量，避免只转动关节而没有带动显示网格。
    const out = new Float32Array(3);
    const forward = (level: number) => {
      let sum = 0, count = 0;
      for (let v = 0; v < points.count; v++) {
        if (Math.abs(points.getY(v) - level) > 0.012) continue;
        skin.apply(v, points.getX(v), points.getY(v), points.getZ(v), false, out, 0);
        sum += out[2] - points.getZ(v);
        count++;
      }
      return sum / count;
    };
    expect(forward(RIB_CUT.point.y) - forward(waist.top)).toBeGreaterThan(0.03);
    const body = new BodyShape(figure).setPose(frames);
    const mesh = meshOf('pleated');
    const pelvis = torsoJoint('pelvis');
    let gap = Infinity;
    for (let i = 0; i < mesh.pinned.length; i++) {
      if (!mesh.pinned[i]) continue;
      const p = new Vector3().fromArray(mesh.positions, i * 3).sub(figure.rest[pelvis]).applyQuaternion(frames.q[pelvis]).add(frames.p[pelvis]);
      gap = Math.min(gap, body.distance(p.x, p.y, p.z, body.parts.limb.left | body.parts.limb.right));
    }
    expect(gap).toBeGreaterThan(0);
  });

  it('双膝跪坐时小腿贴地，正坐收脚、鸭子坐分脚，切回坐姿仍有凳面支撑', () => {
    const figure = FIGURES.lower;
    const pose = (id: string) => framesOf(torsoAnglesById(id), figure);
    for (const id of ['seiza', 'wSit']) {
      const { p, stool } = pose(id);
      expect(stool, id).toBe(0);
      for (const side of SIDES) {
        const hip = p[torsoJoint(limbName('hip', side))];
        const knee = p[torsoJoint(limbName('knee', side))];
        const ankle = p[torsoJoint(limbName('ankle', side))];
        const toe = p[torsoJoint(limbName('toe', side))];
        expect(Math.max(knee.y, ankle.y), id).toBeLessThan(0.09);
        expect(Math.abs(knee.y - ankle.y), id).toBeLessThan(0.03);
        expect(knee.z - ankle.z, id).toBeGreaterThan(0.35);
        expect(toe.z, id).toBeLessThan(ankle.z);
        // 脚跟收到臀下或分到臀外，不能只靠转动脚尖区分两个姿势。
        if (id === 'seiza') expect(Math.abs(ankle.x)).toBeLessThan(Math.abs(hip.x));
        else expect(Math.abs(ankle.x)).toBeGreaterThan(Math.abs(hip.x) + 0.09);
      }
    }
    for (const id of ['sit', 'kneesTogether']) expect(pose(id).stool, id).toBeGreaterThan(0.3);
  });

  it.each(['sit', 'kneesTogether'])('坐下时凳子只出现一次，直接显示最终高度（%s）', (id) => {
    const figure = FIGURES.lower;
    const start = framesOf(standingAngles(figure), figure);
    const target = framesOf(torsoAnglesById(id), figure, id === 'sit' ? 'board' : true);
    if (target.board) standInFront(start, target);
    const shown = createFrames(figure);
    const heights: number[] = [];
    for (let i = 0; i <= 50; i++) {
      interpolateFrames(start, target, i / 50, shown);
      expect(shown.board).toBe(id === 'sit');
      const height = visibleStoolHeight(shown, target.stool);
      if (height !== heights.at(-1)) heights.push(height);
    }
    expect(heights).toEqual(id === 'sit' ? [target.stool] : [0, target.stool]);
  });

  it.each(['sit', 'kneesTogether'])('微调小腿后收时坐板、骨盆和布料碰撞面保持原高（%s）', (id) => {
    const figure = FIGURES.lower, seat = presetSeat(id)!;
    const initial = torsoAnglesById(id);
    const start = framesOf(initial, figure, seat.board ? 'board' : true);
    const angles = [...initial];
    const bend = jointDofs(torsoJoint('knee-left'))[0].index;
    angles[bend] = MathUtils.degToRad(128);
    const target = framesOf(angles, figure, seat);
    const received = readPose(poseArrays(target), createFrames(figure));
    const ankle = torsoJoint('ankle-left');
    expect(received.p[ankle].z).toBeLessThan(start.p[ankle].z - 0.15);
    const shown = createFrames(figure);
    for (let i = 1; i <= 20; i++) {
      interpolateFrames(start, received, i / 20, shown);
      expect(shown.p[PELVIS].y).toBeCloseTo(start.p[PELVIS].y, 6);
      expect(shown.stool).toBeCloseTo(start.stool, 6);
      expect(visibleStoolHeight(shown, start.stool)).toBe(start.stool);
    }
  });

  it('各姿势的腿脚和凳底落在地台平面内，双膝跪时两膝和两脚同时着地', async () => {
    const figure = FIGURES.lower;
    const { points, skin } = await legSkin();
    const out = new Float32Array(3);
    const kneeY = figure.rest[torsoJoint('knee-right')].y;
    const ankleZ = figure.rest[torsoJoint('ankle-right')].z;
    for (const { id } of TORSO_PRESETS.lower) {
      const frames = framesOf(torsoAnglesById(id), figure);
      skin.setPose(frames);
      let radius = frames.stool > STOOL.round ? Math.abs(STOOL.z - FLOOR.z) + STOOL.radius : 0;
      // 按站立时的位置分区，弯腿后仍跟踪同一组顶点。只量关节中心会漏掉皮肤悬空。
      const feet = [Infinity, Infinity], knees = [Infinity, Infinity];
      const heels = [Infinity, Infinity], forefeet = [Infinity, Infinity], inner = [Infinity, Infinity];
      for (let v = 0; v < points.count; v++) {
        const x = points.getX(v), y = points.getY(v);
        const region = y < 0.18 ? feet : Math.abs(y - kneeY) < 0.13 ? knees : null;
        if (!region) continue;
        skin.apply(v, x, y, points.getZ(v), false, out, 0);
        if (out[1] < FLOOR.height) radius = Math.max(radius, Math.hypot(out[0], out[2] - FLOOR.z));
        const side = x < 0 ? 0 : 1;
        region[side] = Math.min(region[side], out[1]);
        if (id === 'squat' && region === feet) {
          // 单看最低点无法区分双脚平踩和踮脚，分别量踝后与前掌。
          const z = points.getZ(v) - ankleZ;
          if (z < 0) heels[side] = Math.min(heels[side], out[1]);
          if (z > 0.08) {
            forefeet[side] = Math.min(forefeet[side], out[1]);
            inner[side] = Math.min(inner[side], Math.sign(x) * out[0]);
          }
        }
      }
      if (id === 'squat') {
        feet.push(...heels, ...forefeet);
        expect(inner[0] + inner[1]).toBeGreaterThan(0.003);
        expect(inner[0] + inner[1]).toBeLessThan(0.02);
      }
      if (id === 'wSit' || id === 'seiza') feet.push(...knees);
      expect(radius, id).toBeLessThan(FLOOR.radius - FLOOR.round);
      for (const height of feet) expect(Math.abs(height), id).toBeLessThan(0.002);
    }
  });

  it('站姿下大腿前侧和小腿后侧的碰撞体贴合腿面，不在两段交接处顶出裤管', async () => {
    const { positions: points, body } = await standingLegs();
    const [hip, knee, ankle] = (['hip', 'knee', 'ankle'] as const).map((name) => body.pose.p[torsoJoint(limbName(name, 'right'))]);
    for (const [upper, lower, direction] of [[hip, knee, 1], [knee, ankle, -1]] as const) {
      // 只取腿段中部朝向裤线的皮肤。膝窝、脚踝的间隙另由弯腿动作决定。
      const gaps: number[] = [];
      for (let i = 0; i < points.count; i++) {
        const x = points.getX(i), y = points.getY(i), z = points.getZ(i);
        const t = (upper.y - y) / (upper.y - lower.y);
        if (t < 0.35 || t > 0.65 || Math.abs(x - MathUtils.lerp(upper.x, lower.x, t)) > 0.02) continue;
        if (direction * (z - MathUtils.lerp(upper.z, lower.z, t)) > 0) gaps.push(-body.distance(x, y, z));
      }
      expect(gaps.length).toBeGreaterThan(0);
      expect(Math.max(...gaps)).toBeLessThan(0.008);
    }
  });

  it('站姿前掌靠拢且双脚落地，迎风贴身时前腰到裆底的网格也不会顶出西裤', async () => {
    const { positions, body } = await standingLegs();
    const { waist, fabric } = specOf('trousers') as BottomSpec;
    const hip = body.pose.p[torsoJoint(limbName('hip', 'left'))];
    const soles = [Infinity, Infinity], inner = [Infinity, Infinity];
    let outside = -Infinity;
    for (let v = 0; v < positions.count; v++) {
      const p = new Vector3().fromBufferAttribute(positions, v);
      const foot = p.x < 0 ? 0 : 1;
      if (p.y < 0.08 && p.z > 0.1) inner[foot] = Math.min(inner[foot], Math.abs(p.x));
      soles[foot] = Math.min(soles[foot], p.y);
      if (Math.abs(p.x) < hip.x && p.z > 0 && p.y > hip.y - hip.x && p.y < waist.top) {
        outside = Math.max(outside, body.distance(p.x, p.y, p.z));
      }
    }
    expect(inner[0] + inner[1]).toBeGreaterThan(0.003);
    expect(inner[0] + inner[1]).toBeLessThan(0.02);
    for (const y of soles) expect(y).toBeCloseTo(0, 3);
    expect(outside).toBeLessThan(fabric.thickness);
  });

  it('两个姿势之间的过渡姿态里骨头不变长短，手臂不会脱节', () => {
    const from = framesOf(torsoAnglesById('akimbo')), to = framesOf(torsoAnglesById('raise'));
    const bones = ({ p }: TorsoFrames) => TORSO_PARENT.flatMap((parent, j) => (parent < 0 ? [] : [p[j].distanceTo(p[parent])]));
    const between = bones(interpolateFrames(from, to, 0.5, createFrames(BODY)));
    bones(from).forEach((length, i) => expect(between[i]).toBeCloseTo(length, 6));
  });

  it('同一组角度在左右两臂是镜像对称的动作，正方向与解剖含义一致', () => {
    const angles = restTorsoAngles();
    TORSO_DOFS.forEach((d, i) => {
      if (TORSO_JOINTS[d.joint].includes('-')) angles[i] = 0.3 * TORSO_UPPER[i] + 0.2 * TORSO_LOWER[i];
    });
    const { p } = framesOf(angles);
    for (const joint of ['elbow', 'wrist'] as const) {
      const right = p[torsoJoint(limbName(joint, 'right'))];
      const left = p[torsoJoint(limbName(joint, 'left'))];
      expect(left.distanceTo(new Vector3(-right.x, right.y, right.z)), joint).toBeLessThan(1e-9);
    }
    // 前抬：肘朝前（+Z）；侧抬：肘朝外（人的右侧为 −X）；肘弯曲：腕朝前
    const moved = (joint: string, key: string, child: string) => {
      const bent = restTorsoAngles();
      bent[TORSO_DOFS.find((d) => d.joint === torsoJoint(joint) && d.key === key)!.index] = 0.5;
      return framesOf(bent).p[torsoJoint(child)].clone().sub(framesOf(restTorsoAngles()).p[torsoJoint(child)]);
    };
    expect(moved('shoulder-right', 'forward', 'elbow-right').z).toBeGreaterThan(0.05);
    expect(moved('shoulder-right', 'sideways', 'elbow-right').x).toBeLessThan(-0.05);
    expect(moved('elbow-right', 'flexion', 'wrist-right').z).toBeGreaterThan(0.05);
  });
});

/** 网格的开口：只属于一个三角形的边连成的环，每个环给出顶点 */
function openings(index: Uint32Array): number[][] {
  const count = new Map<string, number>();
  for (let t = 0; t < index.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = index[t + k], b = index[t + ((k + 1) % 3)];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      count.set(key, (count.get(key) ?? 0) + 1);
    }
  }
  const next = new Map<number, number[]>();
  for (const [key, n] of count) {
    if (n !== 1) continue;
    const [a, b] = key.split(',').map(Number);
    next.set(a, [...(next.get(a) ?? []), b]);
    next.set(b, [...(next.get(b) ?? []), a]);
  }
  const seen = new Set<number>();
  const loops: number[][] = [];
  for (const start of next.keys()) {
    if (seen.has(start)) continue;
    const loop: number[] = [];
    const stack = [start];
    while (stack.length) {
      const v = stack.pop()!;
      if (seen.has(v)) continue;
      seen.add(v);
      loop.push(v);
      stack.push(...next.get(v)!);
    }
    loops.push(loop);
  }
  return loops;
}

/** 各件衣服（衬衫为标准版型） */
const specOf = (kind: GarmentKind) => garmentSpec(kind, 'regular', 'female');
const topSpec = (kind: TopKind) => specOf(kind) as TopSpec;
const meshes = new Map<GarmentSpec, GarmentMesh>();
const meshOf = (kind: GarmentKind): GarmentMesh => {
  const spec = specOf(kind);
  if (!meshes.has(spec)) meshes.set(spec, buildGarment(spec));
  return meshes.get(spec)!;
};

// 把渲染网格按缝线合回布面顶点，保留开孔时新增的孔沿顶点。
function perforatedIndex(surface: ClothSurface, holes: Buttonholes): Uint32Array {
  const { vertex } = surface.cut;
  const base = surface.positions.length / 3;
  return holes.index.map((v) => v < vertex.length ? vertex[v] : base + v - vertex.length);
}

// 缝合后两片已共用顶点，要在各自的平面裁片上量缝边。
function seamSegments({ curves, panels }: Sewn, name: string): number[][] {
  const line = curves.get(name);
  if (!line) return [];
  const lengths: number[][] = [];
  for (const { vertices, outline: { runs, points } } of panels) {
    const size = points.length / 2;
    for (const { start, segments } of runs) {
      if (segments !== line.length - 1) continue;
      const reverse: boolean = vertices[start] !== line[0];
      const at = (i: number): number => (start + (reverse ? segments - i : i)) % size;
      if (!line.every((v, i) => vertices[at(i)] === v)) continue;
      lengths.push(line.slice(1).map((_, i) => {
        const a = 2 * at(i), b = 2 * at(i + 1);
        return Math.hypot(points[a] - points[b], points[a + 1] - points[b + 1]);
      }));
    }
  }
  return lengths;
}

describe('衣服版型', () => {
  it.each(TOP_KINDS)('衬衫从下摆开襟到领口，其他款式闭合，两袖口独立，领座固定在人台上（%s）', (kind) => {
    const { positions, index, pinned, panel } = meshOf(kind);
    const { hem: hemHeight, collar: collarSpec, cell } = topSpec(kind);
    const loops = openings(index);
    const open = kind === 'shirt';
    expect(loops).toHaveLength(open ? 3 : 4);
    const height = (loop: number[]) => loop.reduce((sum, v) => sum + positions[v * 3 + 1], 0) / loop.length;
    const side = (loop: number[]) => loop.reduce((sum, v) => sum + positions[v * 3], 0) / loop.length;
    const cuffs = loops.filter((loop) => Math.abs(side(loop)) > 0.05);
    expect(cuffs).toHaveLength(2);
    const [hem, neck] = loops.filter((loop) => !cuffs.includes(loop)).sort((a, b) => height(a) - height(b));
    // 下摆和领口通过止口相连。取领座（打版的最后一片）和这条边界的交集。
    const stand = new Set(index.subarray(3 * panel.indexOf(panel[panel.length - 1])));
    const collar = open ? hem.filter((v) => stand.has(v)) : neck;
    expect(collar.length).toBeGreaterThan(10);
    // 下摆的最低点（前后中线；衬衫两侧弧形上提）
    expect(Math.min(...hem.map((v) => positions[v * 3 + 1]))).toBeCloseTo(hemHeight, 2);
    expect(height(collar)).toBeGreaterThan(1.45);
    // 两个袖口在两侧、高度相同（版型姿态左右对称）
    expect(side(cuffs[0]) * side(cuffs[1])).toBeLessThan(0);
    expect(Math.abs(height(cuffs[0]) - height(cuffs[1]))).toBeLessThan(0.01);
    // 领口一圈全部固定，其余固定点只在领座的宽度以内：袖口、下摆都是松的
    for (const v of collar) expect(pinned[v]).toBe(1);
    const band = collarSpec.stand + 2 * cell;
    const distance = (a: number, b: number) =>
      Math.hypot(positions[a * 3] - positions[b * 3], positions[a * 3 + 1] - positions[b * 3 + 1], positions[a * 3 + 2] - positions[b * 3 + 2]);
    for (let v = 0; v < pinned.length; v++) if (pinned[v]) expect(Math.min(...collar.map((e) => distance(v, e)))).toBeLessThan(band);
  });


  it.each(shirts)('翻领两端缝到纸样开口，领座不穿过领片（%s %s）', (figure, fit) => {
    const mesh = buildGarment(garmentSpec('shirt', fit, figure));
    const { collar, standTop, positions, cell } = mesh;
    const leaf = new CollarFit(collar!, standTop, positions, cell);
    const sewn = leaf.sew(mesh, new BodyShape(mesh.figure).setPose(framesOf(PATTERN_ANGLES, mesh.figure)));
    expect(selfCrossings(sewn.positions, sewn.index)).toHaveLength(0);
    // 以领面原始内外层的中点为基准，避免因网格取整把缝线向两侧缩短一格。
    const count = (COLLAR_AROUND + 1) * COLLAR_ROW;
    const root = (v: number) => (collar!.positions[3 * v] + collar!.positions[3 * (v + count)]) / 2;
    const { grid, rows } = leaf;
    const left = positions[3 * grid[0]], right = positions[3 * grid[grid.length - rows]];
    expect(Math.abs(left - root(0))).toBeLessThan(0.001);
    expect(Math.abs(right - root(COLLAR_AROUND * COLLAR_ROW))).toBeLessThan(0.001);
  });

  it.each(shirts)('每颗衬衫纽扣只穿过外襟的一个独立开口，里襟保持完整（%s %s）', (figure, fit) => {
    const spec = garmentSpec('shirt', fit, figure);
    const mesh = buildGarment(spec);
    const surface = new ClothSurface(mesh, spec.fabric.thickness);
    const holes = new Buttonholes(mesh, surface, new Set());
    const base = surface.positions.length / 3;
    const index = perforatedIndex(surface, holes);
    const loops = openings(index);
    const slots = loops.filter((loop) => loop.every((v) => v >= base));
    expect(loops).toHaveLength(3 + mesh.fasteners.length);
    expect(slots).toHaveLength(mesh.fasteners.length);
    const used = new Set(index);
    for (const { center, button } of mesh.fasteners) {
      expect(used.has(button)).toBe(true);
      expect(used.has(center)).toBe(false);
      expect(slots.filter((loop) => loop.every((v) => holes.source[v - base] === center))).toHaveLength(1);
    }
  });

  it.each(shirts)('衬衫的袖山与袖窿配长，胸省的两条纸样边等长且缝成同一条线（%s %s）', (figure, fit) => {
    const spec = garmentSpec('shirt', fit, figure);
    const frames = patternFrames(FIGURES.upper[figure]);
    const draft = draftGarment(spec, new BodyShape(frames.figure).setPose(frames), frames);
    const sewn = sew(draft, spec.cell);
    for (const side of ['L', 'R']) {
      for (const part of ['front', 'back']) {
        const lengths = seamSegments(sewn, `armhole-${part}-${side}`).map((edge) => edge.reduce((a, b) => a + b, 0));
        expect(lengths).toHaveLength(2);
        expect(Math.abs(lengths[0] - lengths[1])).toBeLessThan(0.001);
      }
      const dart = seamSegments(sewn, `dart-${side}`);
      expect(dart).toHaveLength(figure === 'female' ? 2 : 0);
      if (dart.length) dart[0].forEach((length, i) => expect(length).toBeCloseTo(dart[1][i], 6));
    }
  });

  it.each(shirts)('衬衫前片与门襟逐段等长，胸前不预收褶（%s %s）', (figure, fit) => {
    const spec = garmentSpec('shirt', fit, figure);
    const frames = patternFrames(FIGURES.upper[figure]);
    const sewn = sew(draftGarment(spec, new BodyShape(frames.figure).setPose(frames), frames), spec.cell);
    for (const side of ['L', 'R']) {
      const name = `front-edge-${side}`;
      const line = sewn.curves.get(name)!;
      const pieces = seamSegments(sewn, name);
      expect(pieces).toHaveLength(2);
      // 只核对总长会漏掉胸前缩短、腰间补长的情况。
      for (const lengths of pieces) lengths.forEach((length, i) => {
        expect(length).toBeCloseTo(sewn.points[line[i]].distanceTo(sewn.points[line[i + 1]]), 6);
      });
    }
  });

  it('西裤展平后后裆长于前裆，后片宽于前片，前后片内外缝能对齐', () => {
    const spec = specOf('trousers') as TrousersSpec;
    const frames = patternFrames(FIGURES.lower);
    const sewn = sew(draftTrousers(spec, new BodyShape(frames.figure).setPose(frames), frames), spec.cell);
    const measure = (name: string) => seamSegments(sewn, name).map((lengths) => lengths.reduce((a, b) => a + b, 0));
    expect(Math.min(...measure('rise-back'))).toBeGreaterThan(Math.max(...measure('rise-front')));
    for (const side of ['R', 'L']) {
      for (const seam of ['side', 'inseam']) {
        const [a, b] = measure(`${seam}-${side}`);
        expect(Math.abs(a - b)).toBeLessThan(spec.cell);
      }
      const hem = (panel: string) => measure(`hem-${panel}-in-${side}`)[0] + measure(`hem-${panel}-out-${side}`)[0];
      expect(hem('front')).toBeLessThan(hem('back'));
    }
  });

  it('调节百褶裙长度时保留布幅、腰头和每道折痕，最长裙摆仍有褶底', () => {
    const base = specOf('pleated') as PleatedSpec;
    const original = meshOf('pleated');
    for (const cm of [PLEATED_LENGTH.min, PLEATED_LENGTH.max]) {
      const mesh = buildGarment(resizePleats(base, cm));
      const [waist, skirt] = mesh.sheet.outlines;
      const span = (points: Float32Array, axis: number) => {
        const values = points.filter((_, i) => i % 2 === axis);
        return Math.max(...values) - Math.min(...values);
      };
      expect(span(waist.points, 0)).toBeCloseTo(span(original.sheet.outlines[0].points, 0), 5);
      expect(span(skirt.points, 1)).toBeCloseTo(cm / 100, 5);
      expect(span(skirt.points, 0)).toBeCloseTo(base.pleats * base.pitch, 5);
      // 网格疏密切换时，内外折痕都应从腰头连到裙摆，不能在过渡行断开或合并。
      const next = new Map(mesh.folds.map((fold) => [fold.a, fold]));
      const starts = mesh.folds.filter(({ a }) => mesh.pinned[a]);
      expect(starts).toHaveLength(2 * base.pleats);
      for (const { a, angle } of starts) {
        let v = a;
        for (let row = 0; row < skirt.runs[0].segments; row++) {
          const fold = next.get(v)!;
          expect(fold.angle).toBe(angle);
          next.delete(v);
          v = fold.b;
        }
      }
      expect(next.size).toBe(0);
      expect(selfCrossings(mesh.positions, mesh.index)).toHaveLength(0);
    }
  });

  it.each(['pleated', 'trousers'] as const)('线稿在每段熨线两侧区分折面，普通裁片接缝和未熨的部分没有跳变（%s）', (kind) => {
    const mesh = meshOf(kind);
    const surface = new ClothSurface(mesh, specOf(kind).fabric.thickness);
    const ids = surface.foldIds(FABRIC_ID + 1);
    const { index, vertex } = surface.cut;
    // 同一布料顶点的所有裁片副本，包含折痕两侧和 UV 接缝两侧。
    const labels = new Map<number, Set<number>>();
    vertex.forEach((v, i) => {
      if (!labels.has(v)) labels.set(v, new Set());
      labels.get(v)!.add(ids[i]);
    });
    // 每条原始网格边都有一个细分中点。只有真正熨出的边才允许这个点在两侧编号不同。
    const edge = (a: number, b: number) => Math.min(a, b) * mesh.positions.length + Math.max(a, b);
    const pressed = new Set(mesh.folds.filter((f) => f.angle !== 0).map(({ a, b }) => edge(a, b)));
    const marked = new Set<number>();
    for (let t = 0; t < mesh.index.length; t += 3) {
      for (let k = 0; k < 3; k++) {
        const midpoint = vertex[index[4 * t + 3 * k + 1]];
        if (labels.get(midpoint)!.size > 1) marked.add(edge(mesh.index[t + k], mesh.index[t + (k + 1) % 3]));
      }
    }
    expect(marked).toEqual(pressed);
    if (kind === 'pleated') {
      // 相邻外褶之间的褶底会被遮住，露出的两个面也必须有独立编号。
      expect(new Set(ids).size).toBe(2 * (specOf(kind) as PleatedSpec).pleats + 1);
    }
  });

  it.each(BOTTOM_KINDS)('腰头开口从上沿到下沿，展开时不会斜穿后中缝（%s）', (kind) => {
    const { sheet } = meshOf(kind);
    const { waist } = garmentSpec(kind, 'regular', 'female') as BottomSpec;
    const [u, v, endU, endV] = sheet.outlines[0].marks[0].points;
    expect(Math.abs(endU - u)).toBeLessThan(waist.width / 2);
    expect(Math.abs(endV - v)).toBeCloseTo(waist.width, 2);
  });

  it.each(GARMENT_KINDS)('网格的边长均匀，布料模拟各处软硬一致（%s）', (kind) => {
    const { positions, index } = meshOf(kind);
    const { cell } = specOf(kind);
    for (let t = 0; t < index.length; t += 3) {
      for (let k = 0; k < 3; k++) {
        const a = index[t + k] * 3, b = index[t + ((k + 1) % 3)] * 3;
        const length = Math.hypot(positions[a] - positions[b], positions[a + 1] - positions[b + 1], positions[a + 2] - positions[b + 2]);
        expect(length).toBeLessThan(3 * cell);
      }
    }
  });
});

/**
 * 人台从 from 向各段目标姿势平滑过渡（每段：目标、速率 1/秒、帧数），每帧推进一次模拟（帧率 fps），
 * 返回最后一段中模拟停止时的帧号
 */
async function simulate(
  cloth: ClothSimulation,
  from: TorsoAngles,
  segments: [TorsoAngles, number, number][],
  fps = 60,
  wind: WindState = CALM,
): Promise<{ frames: TorsoFrames; asleepAt: number }> {
  const current = torsoPoseFromAngles(from, createTorsoPose());
  const frames = createFrames(cloth.pose.figure);
  const gravity = new Vector3(0, -9.8, 0);
  let asleepAt = -1;
  for (const [index, [angles, rate, count]] of segments.entries()) {
    const target = torsoPoseFromAngles(angles, createTorsoPose());
    const seated = cloth.pose.board ? 'board' : torsoForwardKinematics(target, frames).stool > 0;
    for (let f = 1; f <= count; f++) {
      for (let j = 0; j < TORSO_JOINT_COUNT; j++) current[j].slerp(target[j], 1 - Math.exp(-rate / fps));
      torsoForwardKinematics(current, frames, seated);
      cloth.head(frames);
      const simulated = await cloth.step(gravity, 1 / fps, wind);
      if (index === segments.length - 1 && !simulated && asleepAt < 0) asleepAt = f;
    }
  }
  return { frames, asleepAt };
}

/**
 * 显示的网格上进入人台的顶点数。人台取布料碰撞用的形体：
 * 肘窝里、手臂贴着躯干的地方让出了一条缝给夹在中间的布，布在缝里不算穿进去
 */
function inside({ body, surface: { positions: x } }: ClothSimulation): number {
  let n = 0;
  for (let i = 0; i < x.length; i += 3) if (body.distance(x[i], x[i + 1], x[i + 2]) < 0) n++;
  return n;
}

/** 逐边比较穿着与裁片长度。a、b 是位置数组中的偏移量。 */
function measureEdges(x: Float32Array, { index, cut }: GarmentMesh, visit: (a: number, b: number, length: number, rest: number) => void) {
  for (let t = 0; t < index.length; t++) {
    const u = t % 3 === 2 ? t - 2 : t + 1;
    const a = index[t] * 3, b = index[u] * 3, p = cut.index[t] * 2, q = cut.index[u] * 2;
    const rest = Math.hypot(cut.uv[p] - cut.uv[q], cut.uv[p + 1] - cut.uv[q + 1]);
    visit(a, b, Math.hypot(x[a] - x[b], x[a + 1] - x[b + 1], x[a + 2] - x[b + 2]), rest);
  }
}

/** 拉得最长的一条边是裁片上的几倍 */
function longestStretch(x: Float32Array, mesh: GarmentMesh): number {
  let max = 0;
  measureEdges(x, mesh, (_, __, length, rest) => { max = Math.max(max, length / rest); });
  return max;
}

/** 从人台表面沿观察方向向外发射射线，检查显示用的细分布面能否遮住该点。 */
function coverageAlong({ positions, index }: ClothSurface, direction: Vector3) {
  const a = new Vector3(), b = new Vector3(), c = new Vector3(), hit = new Vector3();
  const ray = new Ray(new Vector3(), direction);
  return (p: Vector3) => {
    ray.origin.copy(p);
    for (let t = 0; t < index.length; t += 3) {
      a.fromArray(positions, 3 * index[t]);
      b.fromArray(positions, 3 * index[t + 1]);
      c.fromArray(positions, 3 * index[t + 2]);
      if (ray.intersectTriangle(a, b, c, false, hit)) return true;
    }
    return false;
  };
}

/** 前臂朝前的表面上，向正前方看不到衣服挡着的点数（袖口以外的手不算） */
function uncoveredForearm(cloth: ClothSimulation, frames: TorsoFrames): number {
  const covered = coverageAlong(cloth.surface, new Vector3(0, 0, 1));
  const point = new Vector3(), normal = new Vector3();
  let open = 0;
  for (const { joint, geometry } of buildDressForm(frames.figure)) {
    if (!TORSO_JOINTS[joint].startsWith('elbow')) continue;
    const p = geometry.getAttribute('position'), n = geometry.getAttribute('normal');
    for (let i = 0; i < p.count; i++) {
      point.fromBufferAttribute(p, i);
      // 前臂：离肘不到 20cm（再往外是手）
      if (point.length() > 0.2) continue;
      if (normal.fromBufferAttribute(n, i).applyQuaternion(frames.q[joint]).z < 0.3) continue;
      if (!covered(point.applyQuaternion(frames.q[joint]).add(frames.p[joint]))) open++;
    }
  }
  return open;
}

// 从正面取横截面的第一层交点，避免把被遮住的里襟与层间厚度计入胸前凹深。
function frontDepth({ positions, index }: ClothSurface) {
  const a = new Vector3(), b = new Vector3(), c = new Vector3(), hit = new Vector3();
  const ray = new Ray(new Vector3(), new Vector3(0, 0, -1));
  return (x: number, y: number) => {
    ray.origin.set(x, y, 1);
    let z = -Infinity;
    for (let k = 0; k < index.length; k += 3) {
      a.fromArray(positions, index[k] * 3);
      b.fromArray(positions, index[k + 1] * 3);
      c.fromArray(positions, index[k + 2] * 3);
      if (ray.intersectTriangle(a, b, c, false, hit)) z = Math.max(z, hit.z);
    }
    expect(z).toBeGreaterThan(0);
    return z;
  };
}

function visibleFold({ surface }: ClothSimulation, y: number): number {
  const depth = frontDepth(surface);
  const section = new Float32Array(39 * 3);
  for (let i = 0; i < 39; i++) {
    const x = (i - 19) * 0.004;
    section.set([x, y, depth(x, y)], 3 * i);
  }
  return frontFold(section, y);
}

/** 站立时衣身正面在高度 y 处的褶子多深（米）：从上方看，布比绷在它外面的一根线最多凹进去多少；光滑的圆筒为 0 */
function frontFold(x: Float32Array, y: number): number {
  const front: [number, number][] = [];
  for (let o = 0; o < x.length; o += 3) if (Math.abs(x[o + 1] - y) < 0.012 && Math.abs(x[o]) < 0.08 && x[o + 2] > 0) front.push([x[o], x[o + 2]]);
  front.sort((a, b) => a[0] - b[0]);
  const line: [number, number][] = [];
  for (const p of front) {
    const bulges = ([a, b]: [number, number][]) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0;
    while (line.length > 1 && !bulges([line[line.length - 2], line[line.length - 1]])) line.pop();
    line.push(p);
  }
  const over = (at: number) => {
    const k = Math.max(line.findIndex(([u]) => u >= at), 1);
    const [a, b] = [line[k - 1], line[k]];
    return a[1] + ((b[1] - a[1]) * (at - a[0])) / (b[0] - a[0]);
  };
  return Math.max(...front.map(([u, z]) => over(u) - z));
}

/** 相同纸样上量前片折弯量。用相邻面法线的差，排除门襟本身、贴边和缝合处。 */
function chestBending({ mesh, positions }: ClothSimulation): number {
  const { cut, index } = mesh;
  const adjacent = new Map<number, Vector3>();
  const point = (i: number) => new Vector3().fromArray(positions, index[i] * 3);
  let sum = 0;
  for (let t = 0; t < index.length; t += 3) {
    const rest = new Vector3().fromArray(mesh.positions, index[t] * 3);
    if (rest.y < 1.15 || rest.y > 1.36 || rest.z < 0.05 || Math.abs(rest.x) < 0.035 || Math.abs(rest.x) > 0.17) continue;
    const normal = Triangle.getNormal(point(t), point(t + 1), point(t + 2), new Vector3());
    for (let i = 0; i < 3; i++) {
      const a = cut.index[t + i], b = cut.index[t + (i + 1) % 3];
      const key = Math.min(a, b) * cut.vertex.length + Math.max(a, b);
      const other = adjacent.get(key);
      if (other) sum += normal.distanceToSquared(other);
      else adjacent.set(key, normal);
    }
  }
  return sum;
}

// 门襟随身体弯曲，在扣眼局部坐标中检查扣脚是否仍在槽内，并量出纵向滑移。
function buttonTravel(point: (v: number) => Vector3, { center, button, minus, plus, below, above }: Fastener): number {
  const along = point(above).sub(point(below)).normalize();
  const normal = point(plus).sub(point(minus)).cross(along).normalize();
  const offset = point(center).sub(point(button));
  const gap = offset.dot(normal);
  expect(gap).toBeGreaterThan(COMPRESSED_GAP);
  expect(gap).toBeLessThan(PLACKET_GAP);
  const slide = offset.dot(along);
  offset.addScaledVector(normal, -gap).addScaledVector(along, -MathUtils.clamp(slide, -SLOT_HALF, SLOT_HALF));
  expect(offset.length() + SHANK_RADIUS).toBeLessThan(SLOT_RADIUS + 0.0005);
  return Math.abs(slide);
}

describe('上衣的布料模拟', () => {
  it.each(shirts)('袖子短到小臂中段以上去掉袖头，最短时没有袖片（%s %s）', (figure, fit) => {
    const spec = garmentSpec('shirt', fit, figure);
    const cut = (sleeve: number) => buildGarment(sizedGarment(spec, null, sleeve));
    const full = cut(SLEEVE_LENGTH.max);
    const pieces = (mesh: GarmentMesh) => new Set(mesh.panel).size;
    expect(cut(1.5).cuff.some(Boolean)).toBe(true);
    const cropped = cut(1.45);
    expect(cropped.cuff.some(Boolean)).toBe(false);
    expect(pieces(cropped)).toBe(pieces(full) - 2);
    expect(pieces(cut(SLEEVE_LENGTH.min + SLEEVE_LENGTH.step))).toBe(pieces(full) - 2);
    expect(pieces(cut(SLEEVE_LENGTH.min))).toBe(pieces(full) - 4);
  }, 30000);

  it.each(shirts)('无袖的袖窿是两个自由开口，垂臂和举手时不穿进人台（%s %s）', async (figure, fit) => {
    const spec = sizedGarment(garmentSpec('shirt', fit, figure), null, SLEEVE_LENGTH.min);
    const mesh = buildGarment(spec);
    expect(openings(mesh.index).filter((loop) => loop.every((v) => !mesh.pinned[v]))).toHaveLength(2);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    try {
      const restart = await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      for (const id of ['stand', 'raise']) {
        restart();
        await simulate(cloth, standingAngles(mesh.figure), [[torsoAnglesById(id), 7, 150]], 30);
        expect(inside(cloth), id).toBe(0);
        expect(selfCrossings(cloth.positions, cloth.mesh.index), id).toEqual([]);
      }
    } finally {
      cloth.dispose();
    }
  }, 120000);

  it('女款标准无袖衬衫调挺后举手，侧缝仍垂在身侧，不被抬起的手臂顶开', async () => {
    const spec = sizedGarment(garmentSpec('shirt', 'regular', 'female'), null, SLEEVE_LENGTH.min) as TopSpec;
    const mesh = buildGarment(spec);
    const fabric = tunedFabric(spec, { stiffness: STIFFNESS_RANGE.max, sharpness: spec.fabric.sharpness });
    const cloth = new ClothSimulation(gpu, mesh, fabric, 1);
    try {
      await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      await simulate(cloth, standingAngles(mesh.figure), [[torsoAnglesById('raise'), 7, 300]]);
      // 抬起的右臂一侧，从腰到袖窿底的侧缝。
      const waist = mesh.figure.rest[torsoJoint('chest')].y;
      const seam = [...mesh.pinned.keys()].filter((v) => {
        const [x, y, z] = mesh.positions.subarray(v * 3);
        return x < 0 && Math.abs(z - TORSO_AXIS_Z) < 1e-6 && y >= waist && y <= spec.armhole.depth;
      });
      expect(seam.length).toBeGreaterThan(1);
      const gaps = seam.map((v) => cloth.body.distance(...(cloth.positions.subarray(3 * v, 3 * v + 3) as unknown as [number, number, number])));
      expect(Math.max(...gaps)).toBeLessThan(0.05);
      expect(inside(cloth)).toBe(0);
    } finally {
      cloth.dispose();
    }
  }, 60000);

  it.each(shirts)('短袖有两个自由开口，垂臂和举手时都留在上臂且不穿进人台（%s %s）', async (figure, fit) => {
    const spec = sizedGarment(garmentSpec('shirt', fit, figure), null, 0.75);
    const mesh = buildGarment(spec);
    const rims = openings(mesh.index).filter((loop) => loop.every((v) => !mesh.pinned[v]));
    expect(rims).toHaveLength(2);
    expect(mesh.cuff.some(Boolean)).toBe(false);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    try {
      const restart = await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      for (const id of ['stand', 'raise']) {
        restart();
        await simulate(cloth, standingAngles(mesh.figure), [[torsoAnglesById(id), 7, 150]], 30);
        expect(inside(cloth), id).toBe(0);
        const { p } = cloth.pose;
        for (const side of SIDES) {
          const shoulder = p[torsoJoint(limbName('shoulder', side))];
          const elbow = p[torsoJoint(limbName('elbow', side))];
          const axis = elbow.clone().sub(shoulder);
          // 用版型时的左右位置识别袖口，动作中手臂可能跨过中线。
          const loop = rims.find(([v]) => mesh.positions[3 * v] * mesh.figure.rest[torsoJoint(limbName('shoulder', side))].x > 0)!;
          const center = loop.reduce((c, v) => c.add(new Vector3().fromArray(cloth.positions, 3 * v)), new Vector3()).divideScalar(loop.length);
          const reach = center.sub(shoulder).dot(axis) / axis.lengthSq();
          expect(reach, id).toBeGreaterThan(0);
          expect(reach, id).toBeLessThan(1);
        }
      }
    } finally {
      cloth.dispose();
    }
  }, 120000);

  it('男款及肘袖举手后，外侧袖布向下垂出原袖围，袖管仍包住上臂', async () => {
    const spec = garmentSpec('shirt', 'regular', 'male');
    const mesh = buildGarment(sizedGarment(spec, null, 1.05));
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    const gravity = new Vector3(0, -9.8, 0);
    try {
      await cloth.prepareStanding(gravity);
      await simulate(cloth, standingAngles(mesh.figure), [[torsoAnglesById('raise'), 7, 270]]);
      // 在量袖肥的横截面上，布应落向重力投影一侧，而非缩回手臂或从另一边滑脱。
      const { p } = cloth.pose;
      const shoulder = p[torsoJoint('shoulder-right')];
      const axis = p[torsoJoint('elbow-right')].clone().sub(shoulder).normalize();
      const center = shoulder.clone().addScaledVector(axis, BICEP_AT);
      const down = gravity.clone().projectOnPlane(axis).normalize();
      const outside = center.clone().addScaledVector(down, spec.sleeve!.bicep);
      expect(coverageAlong(cloth.surface, down)(outside)).toBe(true);
      expect(coverageAlong(cloth.surface, down.clone().negate())(center)).toBe(true);
      expect(inside(cloth)).toBe(0);
      expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
    } finally {
      cloth.dispose();
    }
  }, 60000);

  const tops = UPPER_FIGURES.flatMap((figure) => TOP_KINDS.map((kind) => [figure, kind] as const));
  it.each(tops)('穿上后随人台放下手臂落到身上，不穿进人台，几秒内静止下来不再计算（%s %s）', async (figure, kind) => {
    const spec = garmentSpec(kind, 'regular', figure);
    const mesh = buildGarment(spec);
    expect(mesh.figure).toBe(FIGURES.upper[figure]);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    try {
      const { asleepAt } = await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 360]]);
      expect(inside(cloth)).toBe(0);
      expect(asleepAt).toBeGreaterThan(0);
    } finally {
      cloth.dispose();
    }
  }, 60000);

  it.each(TOP_KINDS.filter((kind) => kind !== 'coat'))('快速动作（叉腰，衣服夹在手与腰之间）也不穿进人台，姿势不变后停止计算（%s）', async (kind) => {
    const cloth = new ClothSimulation(gpu, meshOf(kind), specOf(kind).fabric);
    const { asleepAt } = await simulate(cloth, PATTERN_ANGLES, [
      [torsoAnglesById('stand'), 5, 240],
      [torsoAnglesById('akimbo'), 18, 420],
    ]);
    expect(inside(cloth)).toBe(0);
    expect(asleepAt).toBeGreaterThan(0);
  }, 60000);

  it.each([...TOP_KINDS.map((kind) => [kind, 'regular'] as const), ['shirt', 'loose'] as const])('连续切换姿势，停稳后布面都不穿过自己（%s %s）', async (kind, fit) => {
    const spec = garmentSpec(kind, fit, 'female');
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    let from = PATTERN_ANGLES;
    // 包括肘弯得最深的叉腰、布叠得最多的举手，以及从一个姿势直接到另一个（衣服不先理顺）：端物到叉腰时袖头扫过腰侧，衣身夹在中间
    for (const id of ['stand', 'akimbo', 'hold', 'reach', 'raise', 'twist', 'hold', 'akimbo', 'raise', 'stand']) {
      const to = torsoAnglesById(id);
      // 20 帧：模拟跟不上画面时的情形，人台每步要走的路更长
      await simulate(cloth, from, [[to, 5, 60]], 20);
      expect(selfCrossings(cloth.positions, cloth.mesh.index).length, id).toBe(0);
      from = to;
    }
  }, 120000);

  it('大衣站立时皮带上下都有褶，面料越软褶越深', async () => {
    const heights = [1.15, 0.9];
    const spec = specOf('coat');
    const folds = async (stiffness: number) => {
      const cloth = new ClothSimulation(gpu, meshOf('coat'), tunedFabric(spec, { stiffness, sharpness: spec.fabric.sharpness }));
      await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 240]]);
      return heights.map((y) => frontFold(cloth.positions, y));
    };
    const usual = await folds(1), stiffest = await folds(STIFFNESS_RANGE.max);
    heights.forEach((y, i) => {
      expect(usual[i], `高 ${y}`).toBeGreaterThan(0.01);
      expect(stiffest[i], `高 ${y}`).toBeLessThan(usual[i]);
    });
  }, 60000);

  it('皮带勒住衣身，换了姿势也不松开、不陷进布里', async () => {
    const mesh = meshOf('coat');
    const cloth = new ClothSimulation(gpu, mesh, specOf('coat').fabric);
    const { mesh: { spec, place }, positions: belt } = cloth.belt!;
    // 带身绕腰一圈（不含带尾）外面的一层，上沿与下沿各一排点，一一对应
    const edge = (side: number) => {
      const row = new Map<number, number>();
      for (let v = 0; v < place.length / 4; v++) {
        const [at, along, across, up] = place.subarray(v * 4);
        if (at < 1 && along === 0 && up > 0.003 && side * across > 0.4 * spec.width && side * across < 0.5 * spec.width) row.set(at, v);
      }
      return [...row.values()].sort((a, b) => place[a * 4] - place[b * 4]);
    };
    const top = edge(1), bottom = edge(-1);
    const a = new Vector3(), b = new Vector3(), up = new Vector3(), along = new Vector3(), out = new Vector3(), from = new Vector3();
    let pose = PATTERN_ANGLES;
    for (const id of ['stand', 'raise', 'twist', 'stand']) {
      await simulate(cloth, pose, [[torsoAnglesById(id), 5, 120]], 30);
      pose = torsoAnglesById(id);
      const line = top.map((v, k) => new Vector3().fromArray(belt, v * 3).add(b.fromArray(belt, bottom[k] * 3)).divideScalar(2));
      const girth = line.reduce((sum, p, k) => sum + p.distanceTo(line[(k + 1) % line.length]), 0);
      expect(girth / spec.girth, id).toBeGreaterThan(1);
      expect(girth / spec.girth, id).toBeLessThan(1.3);
      // 带身宽度以内的布都在它里面
      const { positions: x } = cloth.surface;
      let covered = 0;
      top.forEach((v, k) => {
        up.subVectors(a.fromArray(belt, v * 3), b.fromArray(belt, bottom[k] * 3)).normalize();
        along.subVectors(line[(k + 1) % line.length], line[k]).normalize();
        out.crossVectors(along, up).normalize();
        for (let o = 0; o < x.length; o += 3) {
          from.fromArray(x, o).sub(line[k]);
          const outside = from.dot(out);
          if (Math.abs(from.dot(along)) < 0.004 && Math.abs(from.dot(up)) < 0.35 * spec.width && outside > 0.001 && outside < 0.01) covered++;
        }
      });
      expect(covered, id).toBe(0);
    }
  }, 60000);

  it('大衣的前片交叠：右压左，上层的边从领口到下摆是连着的一条，皮带压着的地方是平的', () => {
    const spec = topSpec('coat');
    const cloth = new ClothSimulation(gpu, buildGarment(spec), spec.fabric);
    const { positions, raised } = cloth.lap!;
    const rim = raised.subarray(cloth.surface.cut.vertex.length);
    const heights: number[] = [];
    for (let v = 0; v < rim.length; v++) {
      const [x, y] = positions.subarray(v * 3);
      heights.push(y);
      expect(Math.sign(x)).toBe(1);
      if (Math.abs(y - spec.belt!.height) < spec.belt!.width / 2) expect(rim[v]).toBe(0);
    }
    expect(Math.max(...rim)).toBe(1);
    heights.sort((a, b) => a - b);
    expect(heights[0]).toBeCloseTo(spec.hem, 2);
    expect(Math.max(...heights.map((y, k) => y - (heights[k - 1] ?? y)))).toBeLessThan(spec.cell);
    cloth.dispose();
  });

  it('羽绒服鼓起来之后，布面也不穿过自己', async () => {
    for (const { id } of TORSO_PRESETS.upper) {
      const cloth = new ClothSimulation(gpu, meshOf('down'), specOf('down').fabric);
      await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById(id), 5, 180]]);
      expect(selfCrossings(cloth.surface.positions, cloth.surface.index).length, id).toBe(0);
    }
  }, 120000);

  it('女款宽松衬衫扣上领扣后，两侧领尖都能自然落下', async () => {
    const spec = garmentSpec('shirt', 'loose', 'female');
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, tunedFabric(spec, { stiffness: 2 ** -0.8, sharpness: 0.8 }));
    try {
      const { grid, rows } = cloth.collar!;
      const drop = (i: number) => cloth.positions[3 * grid[i] + 1] - cloth.positions[3 * grid[i + rows - 1] + 1];
      const initial = drop(0);
      await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 210]], 30);
      const left = drop(0), right = drop(grid.length - rows);
      expect(Math.min(left, right)).toBeGreaterThan(initial / 2);
      expect(Math.abs(left - right)).toBeLessThan(mesh.cell / 2);
      expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
    } finally {
      cloth.dispose();
    }
  }, 60000);

  it('解开领扣并单侧抬臂，领尖相对缝线独立转动，领面不穿进人台或衣身', async () => {
    const spec = garmentSpec('shirt', 'loose', 'female');
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, tunedFabric(spec, { stiffness: STIFFNESS_RANGE.min, sharpness: 0.8 }), 1);
    try {
      const { grid, rows, positions } = cloth.collar!;
      const point = (v: number) => new Vector3().fromArray(cloth.positions, 3 * v);
      const tips = () => [0, grid.length - rows].map((i) => point(grid[i + rows - 1]).sub(point(grid[i])));
      const rest = tips();
      expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
      await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('raise'), 5, 210]], 30);
      expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
      const [left, right] = tips();
      // 比较领尖到各自缝合点的向量，排除整个领座平移；两边相对竖直方向的偏转应有差别。
      expect(left.angleTo(rest[0])).toBeGreaterThan(0.1);
      expect(right.angleTo(rest[1])).toBeGreaterThan(0.1);
      expect(Math.abs(left.y - right.y)).toBeGreaterThan(0.001);
      let clearance = Infinity;
      for (let i = 0; i < positions.length; i += 3) {
        clearance = Math.min(clearance, cloth.body.distance(positions[i], positions[i + 1], positions[i + 2]));
      }
      expect(clearance).toBeGreaterThan(0);
    } finally {
      cloth.dispose();
    }
  }, 60000);

  it.each(UPPER_FIGURES)('宽松衬衫解开前四颗，静止后领口和胸前两道布边分开，余下的扣子仍扣住（%s）', async (figure) => {
    const spec = garmentSpec('shirt', 'loose', figure);
    const mesh = buildGarment(spec);
    const fabric = tunedFabric(spec, { stiffness: 2 ** -0.8, sharpness: 0.8 });
    const cloth = new ClothSimulation(gpu, mesh, fabric, 0b0001111);
    try {
      const { asleepAt } = await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 230]], 30);
      expect(asleepAt).toBeGreaterThan(0);
      expect(inside(cloth)).toBe(0);
      expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
      // 直接量两侧自由边，扣眼和扣子错开时，两层布仍有可能交叠。
      const x = (v: number) => cloth.surface.positions[3 * v];
      const sign = figure === 'male' ? -1 : 1;
      const gaps = mesh.fasteners.map(({ eyeEdge, buttonEdge }) => sign * (x(buttonEdge) - x(eyeEdge)));
      // 领口和胸口都应当打开，开口宽度取决于领座和胸部撑起的布形。
      expect(Math.min(gaps[0], gaps[1])).toBeGreaterThan(SLOT_RADIUS);
      const point = (v: number) => new Vector3().fromArray(cloth.positions, v * 3);
      for (const fastener of mesh.fasteners.slice(4)) buttonTravel(point, fastener);
    } finally {
      cloth.dispose();
    }
  }, 30000);

  it('逐颗解扣时只释放选中的扣点，扣面留在里襟，同一纸样重新扣合后恢复连接', async () => {
    const spec = garmentSpec('shirt', 'regular', 'female');
    const mesh = meshOf('shirt');
    for (const unbuttoned of [0b0000100, 0b0010101, (1 << spec.buttons) - 1, 0]) {
      const cloth = new ClothSimulation(gpu, mesh, spec.fabric, unbuttoned);
      try {
        await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 210]], 30);
        expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
        const { surface, holes } = cloth;
        if (unbuttoned === (1 << spec.buttons) - 1) {
          // 全部解开时从领口到下摆都应分离。
          for (const { eyeEdge, buttonEdge } of mesh.fasteners) {
            expect(surface.positions[3 * buttonEdge]).toBeGreaterThan(surface.positions[3 * eyeEdge]);
          }
        }
        const exits = new Float32Array(surface.cut.vertex.length * 3);
        holes!.placeButtons(exits, new Float32Array(exits.length));
        const point = (v: number) => new Vector3().fromArray(surface.positions, 3 * v);
        mesh.fasteners.forEach(({ button, center }, i) => {
          const exit = new Vector3().fromArray(exits, 3 * mesh.buttons[i]);
          if (unbuttoned & (1 << i)) {
            const normal = new Vector3().fromArray(surface.normals, 3 * button);
            expect(exit.distanceTo(point(button).addScaledVector(normal, SHANK_LENGTH))).toBeLessThan(1e-6);
            expect(point(button).distanceTo(point(center))).toBeGreaterThan(PLACKET_GAP);
          } else {
            const normal = new Vector3().fromArray(surface.normals, 3 * center);
            expect(Math.abs(exit.sub(point(center)).dot(normal))).toBeLessThan(1e-6);
            expect(point(center).sub(point(button)).dot(normal)).toBeLessThan(PLACKET_GAP);
          }
        });
      } finally {
        cloth.dispose();
      }
    }
  }, 90000);

  it('软料衬衫在扣点局部收紧，扣眼和门襟不相穿', async () => {
    const spec = garmentSpec('shirt', 'loose', 'female');
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, tunedFabric(spec, { stiffness: STIFFNESS_RANGE.min, sharpness: spec.fabric.sharpness }));
    try {
      await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 230]], 30);
      expect(inside(cloth)).toBe(0);
      const { surface } = cloth, holes = cloth.holes!;
      const positions = new Float32Array(surface.positions.length + holes.positions.length);
      positions.set(surface.positions);
      positions.set(holes.positions, surface.positions.length);
      expect(selfCrossings(positions, perforatedIndex(surface, holes))).toHaveLength(0);
      const point = (v: number) => new Vector3().fromArray(positions, v * 3);
      // 对照扣眼上下两排布料。沿局部法线量扣下的收紧量，排除整片衣身的倾斜。
      const indents = mesh.fasteners.map(({ center, button, minus, plus, below, above }) => {
        const normal = point(plus).sub(point(minus)).cross(point(above).sub(point(below))).normalize();
        const gap = point(center).sub(point(button)).dot(normal);
        expect(gap).toBeGreaterThan(COMPRESSED_GAP);
        expect(gap).toBeLessThan(PLACKET_GAP);
        return point(above).lerp(point(below), 0.5).sub(point(center)).dot(normal);
      });
      expect(indents.filter((depth) => depth > 0.0005).length).toBeGreaterThan(mesh.fasteners.length / 2);
    } finally {
      cloth.dispose();
    }
  }, 60000);

  it('女款标准衬衫站立时腰侧顺直，胸前扣位两侧横向受拉且有浅褶', async () => {
    const spec = garmentSpec('shirt', 'regular', 'female');
    const mesh = meshOf('shirt');
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    try {
      await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 230]], 30);
      // 只量衣身的正投影，去掉垂在腰两侧的袖子。
      const chest = torsoJoint('chest'), pelvis = torsoJoint('pelvis');
      const width = (y: number) => {
        const xs: number[] = [];
        for (let v = 0; v < mesh.pinned.length; v++) {
          const joint = mesh.joints[INFLUENCES * v];
          if (joint !== chest && joint !== pelvis) continue;
          if (Math.abs(cloth.positions[3 * v + 1] - y) < spec.cell) xs.push(cloth.positions[3 * v]);
        }
        expect(xs.length).toBeGreaterThan(1);
        return Math.max(...xs) - Math.min(...xs);
      };
      const waist = mesh.figure.rest[chest].y;
      const waistWidth = width(waist);
      expect(waistWidth).toBeGreaterThan(0.8 * width(0.93));
      // 与腰线上下各 7 cm 的连线相比，左右两侧合计不能向外鼓出 1 cm。
      expect(waistWidth - (width(waist + 0.07) + width(waist - 0.07)) / 2).toBeLessThan(0.01);
      const bust = cloth.positions[3 * mesh.fasteners[2].center + 1];
      // 单看胸前凹深无法区分拉伸和堆布。量第三颗扣两侧前片横向边的净伸长，排除门襟本身。
      const x = cloth.positions;
      const extension = [0, 0];
      measureEdges(x, mesh, (a, b, length, rest) => {
        const mid = (x[a] + x[b]) / 2;
        if (Math.abs(mid) <= spec.closing.width / 2 || Math.abs(mid) > 0.09 || x[a + 2] <= 0 || x[b + 2] <= 0) return;
        if (Math.abs((x[a + 1] + x[b + 1]) / 2 - bust) > 0.035 || Math.abs(x[a] - x[b]) < 0.9 * length) return;
        extension[mid < 0 ? 0 : 1] += length - rest;
      });
      expect(Math.min(...extension)).toBeGreaterThan(0);
      const fold = visibleFold(cloth, bust);
      expect(fold).toBeGreaterThan(0.004);
      expect(fold).toBeLessThan(0.018);
    } finally {
      cloth.dispose();
    }
  }, 60000);

  it('女款标准衬衫双臂微张时，胸侧两边都能看到短褶，不靠门襟凹陷充数', async () => {
    const cloth = new ClothSimulation(gpu, meshOf('shirt'), specOf('shirt').fabric);
    try {
      await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      const pose = torsoAnglesFromSpec({ both: { shoulder: { sideways: 26 }, elbow: { flexion: 6 } } });
      await simulate(cloth, torsoAnglesById('stand'), [[pose, 5, 230]], 30);
      const depth = frontDepth(cloth.surface);
      // 在两侧胸点与袖窿之间取垂直截线。看 4 cm 弦上的局部凹深，排除胸廓的大弧度。
      for (const x of [-0.117, 0.117]) {
        const z = Array.from({ length: 25 }, (_, i) => depth(x, 1.23 + 0.005 * i));
        const fold = Math.max(...z.slice(4, -4).map((v, i) => (z[i] + z[i + 8]) / 2 - v));
        expect(fold).toBeGreaterThan(0.004);
        expect(fold).toBeLessThan(0.018);
      }
      expect(inside(cloth)).toBe(0);
      expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
    } finally {
      cloth.dispose();
    }
  }, 60000);

  it('同一件女款宽松衬衫越挺前片折弯越少，扣点约束和门襟凹深保持合理', async () => {
    const spec = garmentSpec('shirt', 'loose', 'female');
    const mesh = buildGarment(spec);
    const sewn = new Set(mesh.fasteners.map(({ button }) => button));
    expect(sewn.size).toBe(spec.buttons);
    const eyes = [...mesh.buttons].map((c) => mesh.cut.vertex[c]);
    expect(eyes).toEqual(mesh.fasteners.map((f) => f.center));
    expect(new Set([...sewn, ...eyes]).size).toBe(2 * spec.buttons);
    const measure = async (stiffness: number) => {
      const cloth = new ClothSimulation(gpu, mesh, tunedFabric(spec, { stiffness, sharpness: spec.fabric.sharpness }));
      try {
        await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 230]], 30);
        expect(inside(cloth)).toBe(0);
        const point = (v: number) => new Vector3().fromArray(cloth.positions, v * 3);
        expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
        const travel = mesh.fasteners.map((fastener) => buttonTravel(point, fastener));
        expect(Math.max(...travel)).toBeGreaterThan(0.001);
        // 门襟凹深也包含两侧胸点之间的间隙。单独限制这段凹深，用前片内部的折弯量比较软硬。
        for (const y of [1.16, 1.2, 1.23, 1.27, 1.31]) expect(visibleFold(cloth, y)).toBeLessThan(0.018);
        return chestBending(cloth);
      } finally {
        cloth.dispose();
      }
    };
    const soft = await measure(STIFFNESS_RANGE.min);
    const normal = await measure(1);
    const crisp = await measure(STIFFNESS_RANGE.max);
    expect(normal).toBeLessThan(soft);
    expect(crisp).toBeLessThan(normal);
  }, 60000);

  it('女款宽松衬衫举手时，腰到袖窿之间的侧缝不会被手臂牵出尖角', async () => {
    const spec = garmentSpec('shirt', 'loose', 'female');
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('raise'), 5, 300]], 30);

    // 打版时右侧缝在躯干坐标图的正侧面。按原高度排序，在抬臂后的三维布面上量相邻两段的转角。
    const waist = mesh.figure.rest[torsoJoint('chest')].y;
    const seam = [...mesh.pinned.keys()]
      .filter((v) => {
        const [x, y, z] = mesh.positions.subarray(v * 3);
        return x < 0 && Math.abs(z - TORSO_AXIS_Z) < 1e-6 && y >= waist && y <= spec.armhole.depth;
      })
      .sort((a, b) => mesh.positions[a * 3 + 1] - mesh.positions[b * 3 + 1])
      .map((v) => new Vector3().fromArray(cloth.positions, v * 3));
    const segments = seam.slice(1).map((p, i) => p.clone().sub(seam[i]));
    expect(segments.length).toBeGreaterThan(1);
    for (let i = 1; i < segments.length; i++) expect(segments[i].angleTo(segments[i - 1])).toBeLessThan(MathUtils.degToRad(25));
    expect(inside(cloth)).toBe(0);
    expect(selfCrossings(cloth.positions, cloth.mesh.index)).toHaveLength(0);
    cloth.dispose();
  }, 60000);

  async function sleeveFolds(spec: TopSpec, gravity: Vector3, fabric = spec.fabric, unbuttoned = 0) {
    const mesh = buildGarment(spec);
    const { cut, index, panel, cuff, joints } = mesh;
    const cloth = new ClothSimulation(gpu, mesh, fabric, unbuttoned);
    try {
      await cloth.prepareStanding(gravity);
      cloth.head(framesOf(standingAngles(mesh.figure), mesh.figure));
      let steps = 0;
      while (steps < 300 && await cloth.step(gravity, 1 / 60)) steps++;
      expect(steps).toBeLessThan(300);
      const { p } = cloth.pose;
      return SIDES.map((side) => {
        const elbow = torsoJoint(limbName('elbow', side));
        const axis = p[elbow].clone().sub(p[TORSO_CHILD[elbow]]).normalize();
        // 用从袖头上沿指向袖片内部的边定位袖片，按纸样的直纹距离取样。
        const i = index.findIndex((v, k) => {
          const next = index[k % 3 === 2 ? k - 2 : k + 1];
          return cuff[v] === 1 && !cuff[next] && joints[INFLUENCES * v] === elbow;
        });
        expect(i).toBeGreaterThanOrEqual(0);
        const sleeve = panel[Math.floor(i / 3)];
        const vertices = [...new Set(cut.index.filter((_, k) => panel[Math.floor(k / 3)] === sleeve))];
        const seam = cut.uv[2 * cut.index[i] + 1];
        const height = (v: number) => new Vector3().fromArray(cloth.positions, cut.vertex[v] * 3).dot(axis);
        const shortening = (distance: number) => {
          const samples = vertices.filter((v) => Math.abs(seam - cut.uv[2 * v + 1] - distance) < spec.cell / 2);
          return samples.reduce((sum, v) => sum + (seam - cut.uv[2 * v + 1] - height(v)), 0) / samples.length;
        };
        // 平裁长度减去沿臂投影，量出每段布有多少长度消耗在弯曲上，消除袖头整体滑动的影响。
        const edge = shortening(0), middle = shortening(0.08);
        // 袖头可能倾斜，袖片越过整圈缝线的最低点才算搭下来。
        const rim = vertices.filter((v) => cuff[cut.vertex[v]]);
        const overhang = Math.min(...rim.map(height)) - Math.min(...vertices.map(height));
        return { lower: middle - edge, upper: shortening(0.16) - middle, toElbow: shortening(0.24) - middle, overhang };
      });
    } finally {
      cloth.dispose();
    }
  }

  it.each(UPPER_FIGURES)('标准衬衫垂臂时，重力让多余的袖长集中在袖头上方（%s）', async (figure) => {
    const spec = garmentSpec('shirt', 'regular', figure);
    const free = await sleeveFolds(spec, new Vector3());
    const hanging = await sleeveFolds(spec, new Vector3(0, -9.8, 0));
    hanging.forEach(({ lower, upper }, i) => {
      expect(lower, SIDES[i]).toBeGreaterThan(upper);
      expect(lower - free[i].lower, SIDES[i]).toBeGreaterThan(spec.cell / 2);
    });
  }, 60000);

  it.each(UPPER_FIGURES)('软料标准衬衫的袖子调短后，袖头上方堆的布比长袖少（%s）', async (figure) => {
    const spec = garmentSpec('shirt', 'regular', figure);
    const fabric = tunedFabric(spec, { stiffness: STIFFNESS_RANGE.min, sharpness: spec.fabric.sharpness });
    const gravity = new Vector3(0, -9.8, 0);
    const long = await sleeveFolds(spec, gravity, fabric);
    const shorter = await sleeveFolds(sizedGarment(spec, null, 1.85) as TopSpec, gravity, fabric);
    shorter.forEach(({ lower }, i) => expect(lower, SIDES[i]).toBeLessThan(long[i].lower));
  }, 60000);

  it('女款标准衬衫解开领扣、调软后，前臂的堆褶仍集中在靠袖头的三分之一', async () => {
    const spec = garmentSpec('shirt', 'regular', 'female');
    const fabric = tunedFabric(spec, { stiffness: 2 ** -1.1, sharpness: 0.8 });
    const hanging = await sleeveFolds(spec, new Vector3(0, -9.8, 0), fabric, 1);
    // 取袖片下端 24 cm，比较靠袖头的 8 cm 和往上 16 cm，避免整条袖子都堆出密集横褶。
    hanging.forEach(({ lower, toElbow, overhang }, i) => {
      expect(lower, SIDES[i]).toBeGreaterThan(toElbow);
      expect(overhang, SIDES[i]).toBeGreaterThan(fabric.thickness);
    });
  }, 60000);

  it('女款标准衬衫解开领扣、刚度两倍时，袖布在前臂分段堆叠，没有全翻到袖头上', async () => {
    const spec = garmentSpec('shirt', 'regular', 'female');
    const fabric = tunedFabric(spec, { stiffness: 2, sharpness: 0.8 });
    const hanging = await sleeveFolds(spec, new Vector3(0, -9.8, 0), fabric, 1);
    // 只量袖头附近的缩短会把整圈布翻折当成正常堆褶。往肘部再取一段，检查该段也有起伏。
    hanging.forEach(({ lower, upper, overhang }, i) => {
      expect(lower, SIDES[i]).toBeGreaterThan(upper);
      expect(upper, SIDES[i]).toBeGreaterThan(spec.cell / 2);
      expect(overhang, SIDES[i]).toBeLessThan(spec.cell);
    });
  }, 60000);

  it('举起手时袖头顺着小臂滑下来，放下后回到手腕，换姿势时始终套在小臂上', async () => {
    // 修身款的袖头最贴手腕，最容易歪
    const spec = garmentSpec('shirt', 'slim', 'female');
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    const elbow = torsoJoint('elbow-right'), wrist = TORSO_CHILD[elbow];
    const cuff = [...mesh.cuff.keys()].filter((v) => mesh.cuff[v] && mesh.joints[v * INFLUENCES] === elbow);
    let from = PATTERN_ANGLES;
    /** 换到一个姿势，停稳后袖头中心沿小臂离手腕多远（米，向肘为正） */
    const settle = async (id: string) => {
      const { p } = (await simulate(cloth, from, [[torsoAnglesById(id), 5, 80]], 30)).frames;
      from = torsoAnglesById(id);
      const axis = p[elbow].clone().sub(p[wrist]).normalize();
      const center = cuff.reduce((sum, v) => sum.add(new Vector3().fromArray(cloth.positions, v * 3)), new Vector3()).divideScalar(cuff.length).sub(p[wrist]);
      const along = center.dot(axis);
      // 小臂在圈里时，圈的中心离小臂的轴线不超过圈与手腕的半径之差；脱出来后圈挂在手臂旁边
      expect(center.addScaledVector(axis, -along).length(), id).toBeLessThan(0.02);
      return along;
    };
    const down = await settle('stand');
    expect(await settle('raise')).toBeGreaterThan(down + 0.05);
    for (const id of ['reach', 'raise', 'akimbo', 'raise', 'twist', 'reach']) await settle(id);
    expect(Math.abs((await settle('stand')) - down)).toBeLessThan(0.01);
  }, 60000);

  it('低帧率下人台一帧跳好几厘米，袖子也不会滑到手臂后面（连续碰撞）', async () => {
    const mesh = meshOf('shirt');
    const cloth = new ClothSimulation(gpu, mesh, specOf('shirt').fabric);
    const { frames } = await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 60]], 15);
    expect(uncoveredForearm(cloth, frames)).toBe(0);
    expect(inside(cloth)).toBe(0);
  }, 60000);

  it.each([
    ['最软最圆润', STIFFNESS_RANGE.min, SHARPNESS_RANGE.min],
    ['最挺最锐利', STIFFNESS_RANGE.max, SHARPNESS_RANGE.max],
  ] as const)('面板上的软硬、折痕锐度调到两端也稳定：叉腰时不穿进人台、能静止下来（衬衫%s）', async (_, stiffness, sharpness) => {
    const cloth = new ClothSimulation(gpu, meshOf('shirt'), tunedFabric(specOf('shirt'), { stiffness, sharpness }));
    const { asleepAt } = await simulate(cloth, PATTERN_ANGLES, [
      [torsoAnglesById('stand'), 5, 240],
      [torsoAnglesById('akimbo'), 18, 420],
    ]);
    expect(inside(cloth)).toBe(0);
    expect(asleepAt).toBeGreaterThan(0);
  }, 60000);

  it.each(SHIRT_FITS.filter((fit) => fit !== 'regular'))('衬衫换了版型，快速叉腰同样不穿进人台（%s）', async (fit) => {
    const spec = garmentSpec('shirt', fit, 'female');
    const cloth = new ClothSimulation(gpu, buildGarment(spec), spec.fabric);
    await simulate(cloth, PATTERN_ANGLES, [
      [torsoAnglesById('stand'), 5, 240],
      [torsoAnglesById('akimbo'), 18, 420],
    ]);
    expect(inside(cloth)).toBe(0);
  }, 60000);
});

/** 与控制器一致，侧坐把落座目标一次交给求解器，其他预设从站姿逐帧跟进。 */
function playBottom(cloth: ClothSimulation, restart: (seat?: TorsoFrames) => void, id: string, fps: number) {
  const target = torsoAnglesById(id), { figure } = cloth.mesh;
  const seat = id === 'sit' ? framesOf(target, figure, 'board') : undefined;
  restart(seat);
  return simulate(cloth, seat ? target : standingAngles(figure), [[target, 5, 240]], fps);
}

/** 腿骨（髋到膝、膝到踝）穿过布的处数：腿从裤腿、裙子里戳出来了 */
function piercedLegs({ pose: { p }, positions: x }: ClothSimulation, index: Uint32Array): number {
  const corners = [new Vector3(), new Vector3(), new Vector3()];
  const ray = new Ray(), hit = new Vector3();
  let n = 0;
  for (const side of SIDES) {
    for (const [from, to] of [['hip', 'knee'], ['knee', 'ankle']] as const) {
      const a = p[torsoJoint(limbName(from, side))], b = p[torsoJoint(limbName(to, side))];
      ray.origin.copy(a);
      ray.direction.subVectors(b, a).normalize();
      for (let t = 0; t < index.length; t += 3) {
        corners.forEach((c, k) => c.fromArray(x, index[t + k] * 3));
        if (ray.intersectTriangle(corners[0], corners[1], corners[2], false, hit) && hit.distanceTo(a) < a.distanceTo(b)) n++;
      }
    }
  }
  return n;
}

/** 熨出的折痕里，两侧仍折过 90° 以上、折向也对的记为 1，反向对折记为 -1，其余为 0。 */
function foldDirections(x: Float32Array, { index, folds }: GarmentMesh) {
  const key = (a: number, b: number) => `${a}-${b}`;
  const third = new Map<string, number>();
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) third.set(key(index[t + k], index[t + ((k + 1) % 3)]), index[t + ((k + 2) % 3)]);
  const at = (v: number) => new Vector3().fromArray(x, v * 3);
  return folds.map(({ a, b, angle }) => {
    const p = at(a), q = at(b), c = at(third.get(key(a, b))!), d = at(third.get(key(b, a))!);
    const n = new Triangle(p, q, c).getNormal(new Vector3()), m = new Triangle(q, p, d).getNormal(new Vector3());
    // 另一侧在这一侧的背面：向外凸
    const convex = n.dot(d.sub(p)) < 0;
    if (n.dot(m) >= 0) return 0;
    return convex === (angle > 0) ? 1 : -1;
  });
}

function foldedShare(x: Float32Array, mesh: GarmentMesh): number {
  return foldDirections(x, mesh).filter((d) => d === 1).length / mesh.folds.length;
}

// 在版型的指定高度区间量相邻两段折痕的转角。取分位数，允许局部自然弯折，拦住逐格反复拐弯的锯齿。
function creaseTurn({ mesh, positions }: ClothSimulation, bottom: number, top: number, quantile: number): number {
  const next = new Map(mesh.folds.map(({ a, b }) => [a, b]));
  const point = (v: number) => new Vector3().fromArray(positions, 3 * v);
  const turns: number[] = [];
  for (const { a, b } of mesh.folds) {
    const c = next.get(b);
    const y = mesh.positions[3 * a + 1];
    if (c === undefined || y > top || y < bottom) continue;
    turns.push(point(b).sub(point(a)).angleTo(point(c).sub(point(b))));
  }
  turns.sort((a, b) => a - b);
  return turns[Math.min(turns.length - 1, Math.floor(turns.length * quantile))];
}

// 站姿下，裤脚不应被脚背顶翻，裤管外沿从大腿到脚踝应平顺收窄，不能贴着膝盖凹进去。
function checkStandingTrousers(cloth: ClothSimulation) {
  const { mesh, positions } = cloth;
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
function frontFolds({ mesh, positions, body }: ClothSimulation, { waist }: TrousersSpec) {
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
  it.each(GARMENT_KINDS)('布形存档在新建的模拟中保持原样，受力后可继续解算（%s）', async (kind) => {
    const spec = specOf(kind);
    const gravity = new Vector3(0, -9.8, 0);
    const mesh = meshOf(kind);
    const standing = framesOf(standingAngles(mesh.figure), mesh.figure);
    const original = new ClothSimulation(gpu, mesh, spec.fabric);
    let saved;
    try {
      await original.prepareStanding(gravity);
      original.head(standing);
      for (let i = 0; i < 10; i++) await original.step(gravity, 1 / 30, { speed: 5, azimuth: 90 });
      saved = structuredClone(original.snapshot());
    } finally {
      original.dispose();
    }
    const cloth = new ClothSimulation(gpu, buildGarment(spec), spec.fabric);
    try {
      const restart = await cloth.prepareStanding(gravity);
      const start = cloth.positions.slice();
      const matches = (a: Float32Array) => cloth.positions.every((v, i) => v === a[i]);
      expect(matches(saved.particles)).toBe(false);
      expect(cloth.restore({ ...saved, pattern: saved.pattern + 1 })).toBe(false);
      expect(matches(start)).toBe(true);
      expect(cloth.restore(saved)).toBe(true);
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

  it.each(['shirt', 'pleated', 'trousers'] as const)('打断上一动作和拉扯，再次起步时姿势、布形和速度一致（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const at = (id: string) => framesOf(torsoAnglesById(id), mesh.figure);
    try {
      const restart = await cloth.prepareStanding(gravity);
      const standing = framesOf(standingAngles(mesh.figure), mesh.figure);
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

  it.each(['shirt', 'coat', 'down', 'trousers'] as const)('弯曲四肢后原地重铺，衣袖和裤管留在当前姿态并重新下落（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const angles = torsoAnglesById(kind === 'trousers' ? 'squat' : 'raise');
    const height = () => cloth.positions.reduce((sum, x, i) => i % 3 === 1 ? sum + x : sum, 0) / mesh.pinned.length;
    try {
      await cloth.prepareStanding(gravity);
      const { frames } = await simulate(cloth, standingAngles(mesh.figure), [[angles, 5, 180]], 30);
      const before = height();
      await cloth.redrape(gravity);
      const lifted = height();
      expect(cloth.body.travelTo(frames)).toBeLessThan(mesh.cell);
      expect(lifted).toBeGreaterThan(before);
      await simulate(cloth, angles, [[angles, 5, 90]], 30);
      expect(height()).toBeLessThan(lifted);
      if (kind === 'trousers') expect(piercedLegs(cloth, mesh.index)).toBe(0);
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
  }, 120000);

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
      expect(nearbyZ() - before).toBeGreaterThan(mesh.cell * 2);
      await simulate(cloth, squat, [[squat, 5, 36]], 30);
      expect(center().z - start.z).toBeGreaterThan(mesh.cell * 2);
      expect(selfCrossings(cloth.positions, mesh.index)).toHaveLength(0);
      expect(foldDirections(cloth.positions, mesh)).not.toContain(-1);
      expect(selfCrossings(cloth.surface.positions, cloth.surface.index), '松手后的显示面').toHaveLength(0);
      expect(piercedLegs(cloth, mesh.index)).toBe(0);
    } finally {
      cloth.dispose();
    }
  }, 120000);

  // 款式、抓取高度、指针到达目标的帧数、保持抓取时的最小横向行程（米）。
  it.each([
    ['shirt', 1.05, 1, 0.05],
    ['trousers', 0.3, 1, 0.07],
    ['pleated', 0.61, 1, 0.1],
    ['coat', 1.05, 12, 0.09],
    ['down', 1.05, 12, 0.08],
    ['skirt', 0.61, 12, 0.14],
  ] as const)('抓住已静止的布，短拖立即跟手，松手后回落并再次静止（%s）', async (kind, height, dragFrames, minTravel) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const stand = standingAngles(mesh.figure);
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
        expect(strain(cloth.positions), `抓取第 ${frame} 帧`).toBeLessThan(0.1);
      };
      // 一步拉到目标时检查起步响应，连续拖动到一半时要求跟上至少一半的横向行程。
      for (let i = 1; i <= 6; i++) await drag(i);
      const moved = center().sub(start);
      expect(moved.x).toBeGreaterThan(dragFrames === 1 ? 0.03 : 0.075 / 2);
      expect(moved.y).toBeGreaterThan(0.005);
      for (let i = 7; i <= 40; i++) await drag(i);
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
  }, 60000);
});

/** 圆角坐板是长方体内核向外扩一个圆角半径。检查面内和边上，不能只测解算顶点。 */
function boardGap(x: Float32Array, index: Uint32Array, top: number) {
  const { width, height, depth, round, z } = BOARD;
  const core = new Box3().setFromCenterAndSize(new Vector3(0, top - height / 2, z),
    new Vector3(width, height, depth).addScalar(-2 * round));
  const a = new Vector3(), b = new Vector3(), c = new Vector3(), p = new Vector3();
  let minimum = Infinity;
  const sample = (v: Vector3) => { minimum = Math.min(minimum, core.distanceToPoint(v) - round); };
  for (let i = 0; i < index.length; i += 3) {
    a.fromArray(x, index[i] * 3);
    b.fromArray(x, index[i + 1] * 3);
    c.fromArray(x, index[i + 2] * 3);
    sample(a); sample(b); sample(c);
    sample(p.lerpVectors(a, b, 0.5));
    sample(p.lerpVectors(b, c, 0.5));
    sample(p.lerpVectors(c, a, 0.5));
    sample(p.copy(a).add(b).add(c).multiplyScalar(1 / 3));
  }
  return minimum;
}

describe('下装的布料模拟', () => {
  it.each([
    ['upright', PLEATED_LENGTH.min], ['upright', DEFAULT_PLEATED_LENGTH], ['upright', PLEATED_LENGTH.max],
    ['squat', DEFAULT_PLEATED_LENGTH], ['seiza', DEFAULT_PLEATED_LENGTH], ['wSit', DEFAULT_PLEATED_LENGTH],
  ] as const)('百褶裙重铺不预拉裙摆，无风无重力时不向内弹（%s %i cm）', async (pose, cm) => {
    const spec = resizePleats(specOf('pleated') as PleatedSpec, cm);
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    const target = framesOf(torsoAnglesById(pose), mesh.figure);
    const hem = openings(mesh.index).find(([v]) => !mesh.pinned[v])!;
    const x = cloth.positions;
    const radius = () => hem.reduce((sum, v) => sum + Math.hypot(x[3 * v], x[3 * v + 2]), 0) / hem.length;
    try {
      await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      await cloth.drape(target);
      // 顺着每道折回去的褶底量一圈，和裁片布幅比较。只量投影宽度会把展开的褶误认为布被拉长。
      const a = new Vector3(), b = new Vector3();
      const length = hem.reduce((sum, v, i) => {
        const next = hem[(i + 1) % hem.length];
        return sum + a.fromArray(x, 3 * v).distanceTo(b.fromArray(x, 3 * next));
      }, 0);
      expect(Math.abs(length - spec.pleats * spec.pitch)).toBeLessThan(spec.pitch);
      const start = radius();
      cloth.head(target);
      const unloaded = new Vector3();
      for (let i = 0; i < 30; i++) {
        await cloth.step(unloaded, 1 / 60);
        expect(start - radius(), `第 ${i + 1} 帧`).toBeLessThan(mesh.cell);
      }
    } finally {
      cloth.dispose();
    }
  });

  it.each(['pleated', 'skirt'] as const)('蹲下后原地重铺，掀起再落下仍保留膝前布量（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const squat = torsoAnglesById('squat');
    const hem = openings(mesh.index).find(([v]) => !mesh.pinned[v])!;
    // 在纸样上选前中区域，跟踪同一组顶点，不按重铺后的远近重新选点。
    const front = hem.filter((v) => mesh.positions[3 * v + 2] > Math.abs(mesh.positions[3 * v]));
    const mean = (vertices: number[], axis: number) =>
      vertices.reduce((sum, v) => sum + cloth.positions[3 * v + axis], 0) / vertices.length;
    try {
      const restart = await cloth.prepareStanding(gravity);
      await playBottom(cloth, restart, 'squat', 30);
      const reach = mean(front, 2);
      const height = mean(hem, 1);
      await cloth.redrape(gravity);
      expect(mean(hem, 1) - height).toBeGreaterThan(mesh.cell);
      expect(mean(front, 2)).toBeGreaterThan(reach - mesh.cell);
      expect(piercedLegs(cloth, mesh.index)).toBe(0);
      await simulate(cloth, squat, [[squat, 5, 120]], 30);
      expect(mean(hem, 1)).toBeLessThan(height + mesh.cell);
      expect(mean(front, 2)).toBeGreaterThan(reach - mesh.cell);
      expect(piercedLegs(cloth, mesh.index)).toBe(0);
    } finally {
      cloth.dispose();
    }
  }, 120000);

  it('最长百褶裙能从坐板外侧垂下，不堆在腰头或穿过膝盖', async () => {
    const spec = resizePleats(specOf('pleated') as PleatedSpec, PLEATED_LENGTH.max);
    const mesh = buildGarment(spec);
    const angles = torsoAnglesById('sit');
    const target = framesOf(angles, mesh.figure, 'board');
    // 裙摆比坐板高差长得多，允许在板外垂下，但展开时不能穿过坐板。
    const x = mesh.positions.slice();
    mesh.skirt!.place(patternFrames(mesh.figure), new BodyShape(mesh.figure).setPose(target), x, mesh.pinned, mesh.cell);
    for (let o = 0; o < x.length; o += 3) {
      if (Math.abs(x[o]) <= BOARD.width / 2 && Math.abs(x[o + 2] - BOARD.z) <= BOARD.depth / 2)
        expect(x[o + 1]).toBeGreaterThanOrEqual(target.stool);
    }
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    try {
      await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      await cloth.drape(target);
      await simulate(cloth, angles, [[angles, 7, 90]], 30);
      const hem = openings(mesh.index).find(([v]) => !mesh.pinned[v])!;
      const height = hem.reduce((sum, v) => sum + cloth.positions[3 * v + 1], 0) / hem.length;
      expect(height).toBeLessThan(target.stool);
      expect(boardGap(cloth.surface.positions, cloth.surface.index, target.stool)).toBeGreaterThan(0);
      expect(piercedLegs(cloth, mesh.index)).toBe(0);
      expect(selfCrossings(cloth.positions, mesh.index)).toHaveLength(0);
    } finally {
      cloth.dispose();
    }
  }, 120000);

  it.each(['pleated', 'skirt'] as const)('侧坐原地重铺，掀起自由裙摆并保留臀下受压的布（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const angles = torsoAnglesById('sit');
    const target = framesOf(angles, mesh.figure, 'board');
    const hem = openings(mesh.index).find(([v]) => !mesh.pinned[v])!;
    const x = cloth.positions;
    const height = () => hem.reduce((sum, v) => sum + x[3 * v + 1], 0) / hem.length;
    try {
      const restart = await cloth.prepareStanding(gravity);
      await playBottom(cloth, restart, 'sit', 30);
      // 跟踪同一批布点，允许局部滑动，不能把压在身下的整片布换到坐板外。
      const pressed = (o: number) => Math.abs(x[o]) < STOOL.radius &&
        Math.abs(x[o + 2] - BOARD.z) < BOARD.depth / 2 - BOARD.round &&
        Math.abs(x[o + 1] - target.stool) < STOOL.round;
      const rear: number[] = [];
      for (let o = 0; o < x.length; o += 3) if (pressed(o)) rear.push(o);
      expect(rear.length).toBeGreaterThan(0);

      for (let attempt = 0; attempt < 2; attempt++) {
        const before = height();
        await cloth.redrape(gravity);
        cloth.head(target);
        await cloth.step(gravity, 1 / 30);
        expect(cloth.pose.board).toBe(true);
        expect(cloth.body.travelTo(target)).toBeLessThan(1e-6);
        const lifted = height();
        expect(lifted - before).toBeGreaterThan(mesh.cell);
        expect(rear.some(pressed)).toBe(true);
        expect(boardGap(cloth.surface.positions, cloth.surface.index, target.stool)).toBeGreaterThan(0);
        // 默认百褶裙不及地，后摆不能在提起时绕进板底。及地长裙可在凳下地面滑动。
        if (kind === 'pleated') {
          let lowest = Infinity;
          for (let o = 0; o < x.length; o += 3) {
            if (Math.abs(x[o]) < BOARD.width / 2 - BOARD.round && Math.abs(x[o + 2] - BOARD.z) < BOARD.depth / 2 - BOARD.round)
              lowest = Math.min(lowest, x[o + 1]);
          }
          expect(lowest).toBeGreaterThanOrEqual(target.stool);
        }
        await simulate(cloth, angles, [[angles, 7, 90]], 30);
        expect(lifted - height()).toBeGreaterThan(mesh.cell);
        expect(rear.some(pressed)).toBe(true);
        expect(boardGap(cloth.surface.positions, cloth.surface.index, target.stool)).toBeGreaterThan(0);
        expect(piercedLegs(cloth, mesh.index)).toBe(0);
        expect(selfCrossings(x, mesh.index)).toHaveLength(0);
      }
    } finally {
      cloth.dispose();
    }
  }, 120000);

  it.each(['pleated', 'skirt'] as const)('重铺在当前姿势张开裙身，不带入旧动作和风的速度（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const gravity = new Vector3(0, -9.8, 0);
    const at = (id: string) => framesOf(torsoAnglesById(id), mesh.figure);
    try {
      const stand = await cloth.prepareStanding(gravity);
      const first = async () => {
        const target = at('squat');
        await cloth.drape(target);
        cloth.head(target);
        await cloth.step(gravity, 1 / 30);
        return cloth.positions.slice();
      };
      const initial = await first();
      for (const { id } of TORSO_PRESETS.lower) {
        const target = at(id);
        await cloth.drape(target);
        expect(cloth.body.travelTo(target), id).toBeLessThan(1e-6);
        expect(cloth.pose.stool, id).toBe(target.stool);
        expect(piercedLegs(cloth, mesh.index), id).toBe(0);
        expect(selfCrossings(cloth.positions, mesh.index).length, id).toBe(0);
        cloth.head(target);
        await cloth.step(gravity, 1 / 30, { speed: 4, azimuth: 90 });
      }
      cloth.head(at('sit'));
      const again = await first();
      expect(again.reduce((d, x, i) => Math.max(d, Math.abs(x - initial[i])), 0)).toBeLessThan(1e-4);
      // 裙摆张开后受重力落下，不能停在起始的锥面上。
      const squat = torsoAnglesById('squat');
      await simulate(cloth, squat, [[squat, 5, 60]], 30);
      const drop = again.reduce((sum, x, i) => i % 3 === 1 ? sum + x - cloth.positions[i] : sum, 0);
      expect(drop / mesh.pinned.length).toBeGreaterThan(mesh.cell);
      expect(piercedLegs(cloth, mesh.index)).toBe(0);
      expect(selfCrossings(cloth.positions, mesh.index)).toHaveLength(0);
      stand();
      expect(cloth.body.travelTo(at('upright'))).toBeLessThan(1e-6);
    } finally {
      cloth.dispose();
    }
  });

  it.each(['wSit', 'seiza'])('西裤深屈膝时，臀部皮肤被后片覆盖，细分不在臀下推出凹凸（%s）', async (id) => {
    const mesh = meshOf('trousers'), { figure } = mesh;
    const cloth = new ClothSimulation(gpu, mesh, specOf('trousers').fabric);
    try {
      await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      await simulate(cloth, standingAngles(figure), [[torsoAnglesById(id), 5, 135]], 30, DEFAULT_WIND);
      // 臀下的裤线被夹进脚跟与膝窝之间的岔口时，模拟网格本身就会逐格折返。
      const hip = figure.rest[torsoJoint('hip-right')];
      expect(creaseTurn(cloth, hip.y - 0.18, hip.y - 0.08, 1), '臀下裤线突折').toBeLessThan(Math.PI / 4);
      const source = await loadTestLegs();
      const legs = new PosedLegs(source, figure);
      legs.update(new BodyShape(figure, cloth.body.crevice), cloth.pose);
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
  }, 120000);

  it.each(BOTTOM_KINDS)('换遍各个姿势：腿不戳穿布，布不掉到地面、凳面以下，停稳后不再计算（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const restart = await cloth.prepareStanding(new Vector3(0, -9.8, 0));
    for (const { id } of TORSO_PRESETS.lower) {
      const { asleepAt } = await playBottom(cloth, restart, id, 30);
      expect(piercedLegs(cloth, mesh.index), id).toBe(0);
      expect(asleepAt, id).toBeGreaterThan(0);
      const { positions: x, pose: { stool, board } } = cloth;
      let sunk = 0;
      const pressed = new Box3(), point = new Vector3();
      for (let o = 0; o < x.length; o += 3) {
        const onStool = board
          ? Math.abs(x[o]) < BOARD.width / 2 - BOARD.round && Math.abs(x[o + 2] - BOARD.z) < BOARD.depth / 2 - BOARD.round
          : Math.hypot(x[o], x[o + 2] - STOOL.z) < STOOL.radius - STOOL.round;
        if (onStool && mesh.positions[o + 2] < 0 && Math.abs(x[o + 1] - stool) < 0.02) pressed.expandByPoint(point.fromArray(x, o));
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
        expect(selfCrossings(x, mesh.index), id).toHaveLength(0);
        expect(selfCrossings(cloth.surface.positions, cloth.surface.index), '蹲姿裤面').toHaveLength(0);
        checkSquatTrousers(cloth);
      }
      if (kind === 'trousers' && (id === 'sit' || id === 'kneesTogether')) {
        const folds = frontFolds(cloth, specOf(kind) as TrousersSpec);
        expect(folds.share, id).toBeLessThan(0.2);
        expect(folds.depth, id).toBeLessThan(mesh.cell);
        // 允许一条大腿上的局部折边，不允许连成横跨两腿的隆起。
        expect(folds.widest, id).toBeLessThan(0.2);
      }
    }
  }, 120000);

  it.each(BOTTOM_KINDS.filter((kind) => kind !== 'pleated'))('切换预设时从站立出发，停稳后布面都不穿过自己（%s）', async (kind) => {
    const mesh = meshOf(kind);
    const cloth = new ClothSimulation(gpu, mesh, specOf(kind).fabric);
    const restart = await cloth.prepareStanding(new Vector3(0, -9.8, 0));
    for (const id of ['upright', 'sit', 'kneesTogether', 'squat']) {
      await playBottom(cloth, restart, id, 20);
      expect(selfCrossings(cloth.positions, mesh.index).length, id).toBe(0);
    }
  }, 120000);

  it('长百褶裙垂落后，竖褶沿线没有逐格起伏的锯齿', async () => {
    const spec = resizePleats(specOf('pleated') as PleatedSpec, 78);
    const mesh = buildGarment(spec);
    const cloth = new ClothSimulation(gpu, mesh, spec.fabric);
    const stand = standingAngles(mesh.figure);
    try {
      await cloth.prepareStanding(new Vector3(0, -9.8, 0));
      await simulate(cloth, stand, [[stand, 5, 180]], 30);
      expect(creaseTurn(cloth, 0.34, 0.84, 0.8)).toBeLessThan(MathUtils.degToRad(3));
    } finally {
      cloth.dispose();
    }
  }, 60000);

  it('站立吹风时，未升起的坐板不改变百褶裙各层的运动', async () => {
    const mesh = meshOf('pleated');
    const gravity = new Vector3(0, -9.8, 0);
    const dress = () => new ClothSimulation(gpu, mesh, specOf('pleated').fabric);
    const free = dress(), seated = dress();
    try {
      // 同一站姿，两种支撑设置。带坐板时仍逐轮计算布层共同位移，作为省略零位移迭代的对照。
      const angles = standingAngles(mesh.figure);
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
  }, 60000);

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
      cloth.head(framesOf(standingAngles(mesh.figure), mesh.figure));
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
  }, 60000);

  it('百褶裙的褶熨得住：站着、坐下再站起来，折痕大多仍然对折着', async () => {
    const mesh = meshOf('pleated');
    const cloth = new ClothSimulation(gpu, mesh, specOf('pleated').fabric);
    const [upright, sit] = ['upright', 'sit'].map((id) => torsoAnglesById(id));
    await simulate(cloth, PATTERN_ANGLES, [[upright, 5, 240]]);
    expect(foldedShare(cloth.positions, mesh)).toBeGreaterThan(0.9);
    await simulate(cloth, upright, [[sit, 5, 120], [upright, 5, 240]]);
    expect(foldedShare(cloth.positions, mesh)).toBeGreaterThan(0.9);
  }, 120000);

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
  }, 60000);
});

describe('拖动关节点摆姿势', () => {
  const handleAt = (joint: 'shoulder' | 'elbow') => HANDLES.upper.find((h) => h.joint === torsoJoint(limbName(joint, 'right')))!;
  const place = (angles: TorsoAngles, joint: number) => framesOf(angles).p[joint].clone();

  /** 右臂的一个自由度改成 degrees 度 */
  const turned = (angles: TorsoAngles, key: TorsoDofKey, degrees: number) => {
    const { index } = TORSO_DOFS.find((d) => d.key === key && handleAt('elbow').dofs.includes(d.index))!;
    return angles.map((a, i) => (i === index ? MathUtils.degToRad(degrees) : a));
  };

  it('手腕跟着指针走：够得着的地方误差在毫米以内，拖回原处回到原来的姿势，上臂只沿长轴转动', () => {
    const wrist = handleAt('elbow');
    const start = torsoAnglesById('stand');
    let angles = start;
    // 前臂弯起来、往外转，再原路回来
    for (let i = 0; i <= 20; i++) {
      const t = 1 - Math.abs(i - 10) / 10;
      const expected = turned(turned(start, 'flexion', 12 + 80 * t), 'rotation', -40 * t);
      const target = place(expected, wrist.end);
      angles = reach(BODY, wrist, start, angles, target);
      expect(place(angles, wrist.end).distanceTo(target), `第 ${i} 步`).toBeLessThan(0.002);
      // 肘关节偏离上臂长轴，旋转时会画弧。用同一人台正向运动学得到的肘位置作对照。
      const elbow = TORSO_PARENT[wrist.end];
      expect(place(angles, elbow).distanceTo(place(expected, elbow))).toBeLessThan(0.002);
    }
  });

  it.each([-40, 0, 40])('直接把垂着的手肘、手腕往上拖：从身前抬起来，一步步连续，不会翻到身后（镜头在 %s° 处）', (azimuth) => {
    const start = torsoAnglesById('stand');
    const a = MathUtils.degToRad(azimuth);
    const eye = new Vector3(Math.sin(a), 0.4, Math.cos(a)).multiplyScalar(3);
    for (const handle of [handleAt('shoulder'), handleAt('elbow')]) {
      const at = place(start, handle.end), pivot = place(start, TORSO_PARENT[handle.end]);
      let angles = start, last = at;
      for (let i = 1; i <= 40; i++) {
        angles = reach(BODY, handle, start, angles, follow(at, pivot, eye, at.clone().add(new Vector3(0, 0.01 * i, 0)), true));
        const now = place(angles, handle.end);
        expect(now.distanceTo(last), `第 ${i} 步`).toBeLessThan(0.09);
        last = now;
      }
      expect(last.y).toBeGreaterThan(at.y + 0.3);
      expect(last.z).toBeGreaterThan(pivot.z);
    }
  });

  const EYE = new Vector3(0, 1.3, 3);

  async function legSurfaceCheck() {
    const legs = await loadTestLegs(), posed = new PosedLegs(legs, FIGURES.lower);
    const body = new BodyShape(FIGURES.lower);
    const { position } = legs.attributes, index = legs.index!.array;
    return (frames: TorsoFrames) => {
      posed.update(body, frames);
      const xyz = posed.geometry.attributes.position.array;
      const crossings = selfCrossings(xyz, index);
      // 按绑定网格分左右腿，排除臀部和同一条腿自身屈曲的接触。
      expect(crossings.filter(({ edge: [i], triangle }) =>
        position.getY(i) < 0.75 && position.getX(i) * position.getX(index[3 * triangle]) < 0)).toHaveLength(0);
      return { position, index, xyz };
    };
  }

  function footGap({ position, index, xyz }: {
    position: BufferGeometry['attributes']['position'];
    index: ArrayLike<number>;
    xyz: ArrayLike<number>;
  }) {
    // 直接量显示网格上的脚面距离，不能用碰撞检测自身的估算值验收。
    const feet = [[], []] as Vector3[][];
    for (let i = 0; i < position.count; i++) {
      if (position.getY(i) < 0.12) feet[Number(position.getX(i) > 0)].push(new Vector3().fromArray(xyz, 3 * i));
    }
    const tri = new Triangle(), closest = new Vector3();
    let gap = Infinity;
    for (let i = 0; i < index.length; i += 3) {
      const a = index[i];
      if (position.getY(a) >= 0.12) continue;
      tri.a.fromArray(xyz, 3 * a);
      tri.b.fromArray(xyz, 3 * index[i + 1]);
      tri.c.fromArray(xyz, 3 * index[i + 2]);
      for (const point of feet[Number(position.getX(a) < 0)]) {
        gap = Math.min(gap, tri.closestPointToPoint(point, closest).distanceTo(point));
      }
    }
    return gap;
  }

  it('侧坐时双膝和双脚偏向相反两侧，两脚并齐着地且不互穿', async () => {
    const frames = framesOf(torsoAnglesById('sit'), FIGURES.lower, presetSeat('sit')!);
    const pair = (joint: 'knee' | 'ankle' | 'toe') => SIDES.map(side => frames.p[torsoJoint(limbName(joint, side))]);
    const centerX = (joint: 'knee' | 'ankle') => pair(joint).reduce((sum, p) => sum + p.x, 0) / 2;
    const [right, left] = pair('toe');
    expect(centerX('ankle') * centerX('knee')).toBeLessThan(0);
    expect(Math.abs(left.z - right.z)).toBeLessThan(0.005);
    const checkLegs = await legSurfaceCheck();
    const mesh = checkLegs(frames);
    expect(footGap(mesh)).toBeLessThan(0.005);
    const bottom = [Infinity, Infinity];
    for (let i = 0; i < mesh.position.count; i++) {
      const side = Number(mesh.position.getX(i) > 0);
      bottom[side] = Math.min(bottom[side], mesh.xyz[3 * i + 1]);
    }
    for (const y of bottom) expect(Math.abs(y)).toBeLessThan(0.001);
  });

  // 拖动回归从原先的分脚姿势开始。并脚预设没有内收行程，单独向前伸左脚也会先碰右脚。
  const feetApart = () => torsoAnglesFromSpec({
    central: { pelvis: { flexion: -10 }, chest: { flexion: 10 } },
    right: { hip: { forward: 74, sideways: 6, rotation: -13 }, knee: { flexion: 98 }, ankle: { dorsiflexion: 12 } },
    left: { hip: { forward: 76, sideways: -6, rotation: 16 }, knee: { flexion: 97 }, ankle: { dorsiflexion: 10 } },
  });

  it.each(SIDES)('侧坐直接拖脚踝或拖侧摆弧，双脚能贴近且不互穿（%s）', async (side) => {
    const figure = FIGURES.lower, seat = presetSeat('sit')!, start = feetApart();
    const ankle = HANDLES.lower.find((h) => h.end === torsoJoint(limbName('ankle', side)))!;
    const swing = handleAxes(ankle).find((d) => d.key === 'rotation')!.index;
    const initial = framesOf(start, figure, seat), at = initial.p[ankle.end];
    const pointer = at.clone();
    pointer.x += side === 'left' ? -0.1 : 0.1;
    const drag = reach(figure, ankle, start, start, follow(at, initial.p[ankle.joint], EYE, pointer), seat);
    const arc = [...start];
    arc[swing] -= MathUtils.degToRad(25);
    const checkLegs = await legSurfaceCheck();
    for (const target of [drag, arc]) {
      const result = approach(figure, start, target);
      // 横拖时不应从视线背面翻到前面，意外踢起小腿。
      const bend = handleAxes(ankle).find((d) => d.key === 'flexion')!.index;
      expect(Math.abs(result[bend] - start[bend])).toBeLessThan(MathUtils.degToRad(8));
      expect(footGap(checkLegs(framesOf(result, figure, seat)))).toBeLessThan(0.005);
    }
  });

  it.each(SIDES)('侧坐两踝先靠近时，拖膝盖或侧抬弧都能继续并腿，双腿不穿插（%s）', async (side) => {
    const figure = FIGURES.lower, seat = presetSeat('sit')!;
    const hip = torsoJoint(limbName('hip', side));
    const handle = HANDLES.lower.find((h) => h.joint === hip)!;
    const lateral = jointDofs(hip).find((d) => d.key === 'sideways')!.index;
    const twist = jointDofs(hip).find((d) => d.key === 'rotation')!.index;
    const other = torsoJoint(limbName('knee', side === 'left' ? 'right' : 'left'));
    // 两膝分开，脚踝已靠近。侧坐本身不对称，两侧的起始角不同。
    const start = feetApart();
    start[lateral] = MathUtils.degToRad(side === 'left' ? 0 : 12);
    start[twist] = MathUtils.degToRad(side === 'left' ? 5 : -23);
    const initial = framesOf(start, figure, seat);
    const at = initial.p[handle.end];
    expect(at.distanceTo(initial.p[other])).toBeGreaterThan(0.16);
    const target = at.clone().lerp(initial.p[other], 0.45);
    const drag = reach(figure, handle, start, start, follow(at, initial.p[hip], EYE, target), seat);
    let arc = start;
    for (let step = 1; step <= 12; step++) {
      const angles = [...arc];
      angles[lateral] = start[lateral] - MathUtils.degToRad(step);
      arc = approach(figure, arc, angles);
    }
    const checkLegs = await legSurfaceCheck();
    for (const result of [approach(figure, start, drag), arc]) {
      const frames = framesOf(result, figure, seat);
      expect(frames.p[handle.end].distanceTo(frames.p[other])).toBeLessThan(0.125);
      expect(frames.p[other]).toEqual(initial.p[other]);
      expect(Math.min(...nearestClearance(frames))).toBeGreaterThan(-1e-4);
      checkLegs(frames);
    }
  });

  it('侧坐脚踝能沿屈膝弧伸过 92°，也能单独向外侧摆', () => {
    const figure = FIGURES.lower, start = feetApart();
    const ankle = HANDLES.lower.find((h) => h.end === torsoJoint('ankle-left'))!;
    const axes = handleAxes(ankle);
    const flex = axes.find((d) => d.key === 'flexion')!.index;
    const swing = axes.find((d) => d.key === 'rotation')!.index;
    const target = [...start];
    target[flex] = MathUtils.degToRad(67);
    expect(approach(figure, start, target)).toEqual(target);
    expect(approach(figure, target, start)).toEqual(start);

    const point = draggedPoint(figure, ankle, start, swing, EYE);
    const arc = dofArc(figure, point, start, swing);
    const at = framesOf(start, figure).p[ankle.end];
    expect(Math.min(...arc.map((p) => p.distanceTo(at)))).toBeLessThan(0.015);
    const outward = [...start];
    outward[swing] += MathUtils.degToRad(15);
    const reached = approach(figure, start, outward);
    expect(reached).toEqual(outward);
    expect(framesOf(reached, figure).p[ankle.end].x - at.x).toBeGreaterThan(0.08);
  });

  it('站立时向下拖脚尖，脚底贴地不能抵消踝关节的转动', () => {
    const figure = FIGURES.lower, start = torsoAnglesById('upright');
    const toe = HANDLES.lower.find((h) => h.end === torsoJoint('toe-left'))!;
    const [dof] = toe.dofs;
    const expected = [...start];
    expected[dof] = MathUtils.degToRad(-30);
    const initial = framesOf(start, figure), turned = framesOf(expected, figure);
    const target = turned.p[toe.end].clone().sub(turned.p[toe.joint]).add(initial.p[toe.joint]);
    expect(target.y).toBeLessThan(0);
    const result = reach(figure, toe, start, start, target);
    expect(Math.abs(result[dof] - expected[dof])).toBeLessThan(MathUtils.degToRad(1));
    expect(result.filter((_, i) => i !== dof)).toEqual(start.filter((_, i) => i !== dof));
  });

  it.each(HALVES.flatMap((half) => TORSO_PRESETS[half].map(({ id }) => [id, half] as const)))('画面上各控制点的拖动弧线符合关节活动范围，摆动的从圆点经过、彼此走向不同，扭转的是正对镜头的圆环（%s）', (id, half) => {
    const start = torsoAnglesById(id), figure = figureFor(half, 'female');
    for (const handle of HANDLES[half]) {
      const at = framesOf(start, figure).p[handle.end].clone();
      const swings: Vector3[] = [];
      for (const { index, twist } of jointDofs(handle.joint)) {
        const point = draggedPoint(figure, handle, start, index, EYE);
        const arc = dofArc(figure, point, start, index);
        const length = arc.reduce((sum, p, k) => sum + (k ? p.distanceTo(arc[k - 1]) : 0), 0);
        const value = MathUtils.inverseLerp(TORSO_LOWER[index], TORSO_UPPER[index], start[index]) * (arc.length - 1);
        const now = arc[Math.round(value)];
        if (twist) {
          const { center, line } = ringThrough(figure, point, start);
          // 扭转轨迹由等角度的弦组成，脚踝等小角度关节也应完整覆盖滑杆范围。
          const radius = Math.hypot(point.offset.x, point.offset.z);
          const segments = arc.length - 1;
          const step = (TORSO_UPPER[index] - TORSO_LOWER[index]) / segments;
          expect(radius).toBeGreaterThan(0);
          expect(length).toBeCloseTo(segments * 2 * radius * Math.sin(step / 2), 6);
          const far = (p: Vector3) => p.distanceTo(EYE);
          expect(far(now)).toBeLessThan(Math.min(...line.map(far)) + 0.01);
          for (const p of arc) expect(p.distanceTo(center)).toBeCloseTo(now.distanceTo(center), 6);
        } else {
          expect(length).toBeGreaterThan(0.2);
          expect(now.distanceTo(at)).toBeLessThan(0.03);
          if (figure.grounded) {
            const pivot = framesOf(start, figure).p[handle.joint];
            for (const p of arc) expect(p.distanceTo(pivot)).toBeCloseTo(at.distanceTo(pivot), 6);
          }
          const k = MathUtils.clamp(Math.round(value), 1, arc.length - 2);
          swings.push(arc[k + 1].clone().sub(arc[k - 1]));
        }
      }
      if (swings.length < 2) continue;
      const angle = MathUtils.radToDeg(swings[0].angleTo(swings[1]));
      expect(Math.min(angle, 180 - angle), TORSO_JOINTS[handle.end]).toBeGreaterThan(40);
    }
  });

  it.each([0, 6, 20])('横着拖圆环：一路扭过去，指针上下飘也不会跳到骨头背面（俯视 %s°）', (tilt) => {
    const a = MathUtils.degToRad(tilt);
    // 前臂旋前的圆环，半径 60 像素，从 −80° 到 90°；现在在 0°，正对镜头
    const line = Array.from({ length: 171 }, (_, k) => MathUtils.degToRad(k - 80)).map((r) => ({ x: 60 * Math.sin(r), y: 60 * Math.cos(r) * Math.sin(a) }));
    let t = 80;
    for (let x = 0; x <= 56; x += 2) {
      t = slideAlong(line, t, { x, y: line[80].y + (x % 4 ? 8 : -8) }, 2);
      expect(Math.abs(t - 80 - MathUtils.radToDeg(Math.asin(x / 60))), `${x} 像素`).toBeLessThan(20);
    }
    for (let x = 56; x >= 0; x -= 2) t = slideAlong(line, t, { x, y: line[80].y }, 2);
    expect(t).toBeCloseTo(80, 0);
  });

  /** 站立时右肘「前抬」的弧在画面上的样子（平行投影，往右、往下为正），与手肘在其中的位置 */
  const raiseOnScreen = (azimuth: number) => {
    const elbow = handleAt('shoulder');
    const a = MathUtils.degToRad(azimuth);
    const { index } = TORSO_DOFS.find((d) => d.key === 'forward' && elbow.dofs.includes(d.index))!;
    const line = dofArc(BODY, { joint: elbow.end, offset: new Vector3() }, torsoAnglesById('stand'), index).map((p) => ({ x: (p.x * Math.cos(a) - p.z * Math.sin(a)) * 600, y: -p.y * 600 }));
    return { line, from: MathUtils.inverseLerp(TORSO_LOWER[index], TORSO_UPPER[index], 0) * (line.length - 1) };
  };

  it.each([0, 40, 90, 140])('指针顺着弧走，手肘一步不差地跟着，从垂着到举过头顶（镜头在 %s° 处）', (azimuth) => {
    const { line, from } = raiseOnScreen(azimuth);
    let t = from;
    for (let k = Math.ceil(from); k < line.length; k++) {
      t = slideAlong(line, t, line[k], 12);
      expect(t).toBeCloseTo(k, 3);
    }
  });

  it('弧侧对着镜头、前后两半重叠时，往上拖走的是向前的一边', () => {
    const { line, from } = raiseOnScreen(0);
    const start = line[Math.round(from)];
    let t = from;
    for (let y = 0; y <= 360; y += 6) {
      const next = slideAlong(line, t, { x: start.x, y: start.y - y }, 12);
      expect(next, `${y} 像素`).toBeGreaterThanOrEqual(t - 0.5);
      t = next;
    }
    expect(t).toBeGreaterThan(line.length * 0.9);
  });

  it('够不着时前臂指向指针，各关节不超出活动范围，没拖到的部位不动', () => {
    const wrist = handleAt('elbow');
    const start = torsoAnglesById('hold');
    const elbow = place(start, TORSO_PARENT[wrist.end]);
    const target = elbow.clone().add(new Vector3(-0.2, 0.3, 2));
    const angles = reach(BODY, wrist, start, start, target);
    expect(place(angles, wrist.end).sub(elbow).angleTo(target.clone().sub(elbow))).toBeLessThan(0.05);
    angles.forEach((a, i) => {
      expect(a).toBeGreaterThanOrEqual(TORSO_LOWER[i] - 1e-9);
      expect(a).toBeLessThanOrEqual(TORSO_UPPER[i] + 1e-9);
      if (!wrist.dofs.includes(i)) expect(a).toBe(start[i]);
    });
  });

  it('手臂碰到身体就停在外面，不会穿进躯干、另一条手臂；陷在里面的拿得出来', () => {
    const wrist = handleAt('elbow');
    const nearest = (angles: TorsoAngles) => Math.min(...nearestClearance(framesOf(angles)));
    // 从前面往背后、从身侧往另一侧直着拖过去，分步与一下子跳到都一样
    for (const steps of [1, 25]) {
      for (const [id, by] of [['hold', new Vector3(0.1, 0, -0.8)], ['stand', new Vector3(0.6, 0.1, 0)]] as const) {
        const start = torsoAnglesById(id);
        const home = place(start, wrist.end);
        let angles = start;
        for (let i = 1; i <= steps; i++) angles = reach(BODY, wrist, start, angles, home.clone().addScaledVector(by, i / steps));
        expect(nearest(angles), id).toBeGreaterThan(-1e-4);
      }
    }
    // 上臂内旋到底、肘弯着：前臂穿在肚子里
    const sunk = turned(turned(torsoAnglesById('stand'), 'rotation', 80), 'flexion', 60);
    expect(nearest(sunk)).toBeLessThan(-ARM_RADIUS);
    const target = place(turned(sunk, 'rotation', -10), wrist.end);
    expect(place(reach(BODY, wrist, sunk, sunk, target), wrist.end).distanceTo(target)).toBeLessThan(0.005);
  });

  it('手从身侧一下子拖到身体另一侧、再绕到背后，布料不炸开', async () => {
    const wrist = handleAt('elbow');
    const mesh = meshOf('shirt');
    const cloth = new ClothSimulation(gpu, mesh, specOf('shirt').fabric);
    await simulate(cloth, PATTERN_ANGLES, [[torsoAnglesById('stand'), 5, 60]], 20);
    let angles = torsoAnglesById('stand');
    for (const target of [new Vector3(0.15, 1.05, 0), new Vector3(0.1, 1.3, 0.3), new Vector3(-0.1, 1.05, -0.4), new Vector3(0.2, 1.1, 0.1)]) {
      const from = angles;
      angles = reach(BODY, wrist, from, from, target);
      await simulate(cloth, from, [[angles, 30, 60]], 20);
      expect(longestStretch(cloth.positions, mesh), target.toArray().join()).toBeLessThan(2.5);
      expect(inside(cloth)).toBe(0);
    }
  }, 60000);

  it('手臂完全伸直时也能拖弯', () => {
    const wrist = handleAt('elbow');
    const start = restTorsoAngles();
    const target = place(turned(start, 'flexion', 70), wrist.end);
    expect(place(reach(BODY, wrist, start, start, target), wrist.end).distanceTo(target)).toBeLessThan(0.005);
  });
});
