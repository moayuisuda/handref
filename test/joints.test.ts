import { Quaternion, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { measureGirth } from '../src/hand/girth';
import { ANGLE_LOWER, ANGLE_UPPER, poseFromAngles } from '../src/hand/joints';
import { forwardKinematics } from '../src/hand/kinematics';
import { POSE_PRESETS } from '../src/hand/presets';
import { anglesFromParams, createPose } from '../src/hand/pose';
import { CHILD, FINGER_CHAINS, JOINT_COUNT, jointIndex } from '../src/hand/skeleton';
import { segmentDistance } from '../src/math/segments';
import { CapsuleAxes, ThumbCollision, handCapsules, surfaceDistance } from '../src/tracking/collision';
import { loadTestAsset } from './assets';

/** 所有预设手型 */
const POSES = POSE_PRESETS.map((p) => [p.id, p.params] as const);

describe('关节角度', () => {
  it('所有预设手型都落在统一的关节活动范围内（与手动微调、摄像头拟合同一约束）', () => {
    const violations = POSES.flatMap(([id, params]) =>
      anglesFromParams(params)
        .map((a, i) => ({ id, i, a }))
        .filter(({ a, i }) => a < ANGLE_LOWER[i] - 1e-9 || a > ANGLE_UPPER[i] + 1e-9),
    );
    expect(violations).toEqual([]);
  });

  it('所有预设手型都满足拟合用的拇指不穿插约束（约束不会把与预设一样的真实手型拉偏）', async () => {
    const asset = await loadTestAsset();
    const collision = new ThumbCollision(measureGirth(asset));
    const q = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    const p = Array.from({ length: JOINT_COUNT }, () => new Vector3());
    const out = new Float64Array(collision.count);
    const violations = POSES.filter(([, params]) => {
      forwardKinematics(asset.rig, poseFromAngles(asset.rig, anglesFromParams(params), createPose(asset.rig)), q, p);
      collision.write(p, out, 0);
      return out.some((r) => r > 0);
    }).map(([id]) => id);
    expect(violations).toEqual([]);
  });

  it('收拢的拇指贴在弯曲的手指上：指尖压住指定手指的中节，拇指两节都贴着手指，且不穿入', async () => {
    const asset = await loadTestAsset();
    const capsules = handCapsules(measureGirth(asset));
    const axes = new CapsuleAxes(capsules);
    const capsule = (joint: number) => capsules.findIndex((c) => c.joint === joint);
    const thumbJoints = FINGER_CHAINS.thumb.map(jointIndex);
    const [, thumbProximal, thumbDistal] = thumbJoints;
    const thumb = [capsule(thumbProximal), capsule(thumbDistal)];
    // 其余手指与手掌（拇指各节彼此相连，不比较）
    const others = capsules.map((_, k) => k).filter((k) => !thumbJoints.includes(capsules[k].joint));
    const q = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    const p = Array.from({ length: JOINT_COUNT }, () => new Vector3());

    const results = POSE_PRESETS.filter((preset) => preset.thumbRest).map(({ id, params, thumbRest }) => {
      forwardKinematics(asset.rig, poseFromAngles(asset.rig, anglesFromParams(params), createPose(asset.rig)), q, p);
      axes.update(p);
      const pads = thumbRest!.map((f) => capsule(jointIndex(FINGER_CHAINS[f][2])));
      const gap = (i: number, js: number[]) => Math.min(...js.map((j) => surfaceDistance(axes, i, axes, j)));
      // 指尖（末节终点）到被压手指中节表面的距离，减去拇指末节半径：指尖本身落在手指上，而不只是末节根部擦到
      const tip = Math.min(...pads.map((j) => segmentDistance(p[CHILD[thumbDistal]], p[CHILD[thumbDistal]], axes.from[j], axes.to[j]) - capsules[j].radius)) - capsules[thumb[1]].radius;
      return {
        id,
        tip: tip < 0.002,
        distal: gap(thumb[1], pads) < 0.001,
        proximal: gap(thumb[0], others) < 0.002,
        // 软组织相压不超过 1.5mm
        apart: thumb.every((i) => gap(i, others) > -0.0015),
      };
    });
    expect(results.length).toBeGreaterThan(0);
    expect(results).toEqual(results.map(({ id }) => ({ id, tip: true, distal: true, proximal: true, apart: true })));
  });

  it('握笔时三指末节围拢在一支笔周围，握杯时拇指隔着杯子与食指、中指相对', async () => {
    const asset = await loadTestAsset();
    const capsules = handCapsules(measureGirth(asset));
    const axes = new CapsuleAxes(capsules);
    const tip = (finger: 'thumb' | 'index' | 'middle') => capsules.findIndex((c) => c.joint === jointIndex(FINGER_CHAINS[finger].at(-2)!));
    const q = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    const p = Array.from({ length: JOINT_COUNT }, () => new Vector3());
    /** 拇指末节到食指、中指末节的表面距离，毫米 */
    const gaps = (id: string) => {
      forwardKinematics(asset.rig, poseFromAngles(asset.rig, anglesFromParams(POSE_PRESETS.find((preset) => preset.id === id)!.params), createPose(asset.rig)), q, p);
      axes.update(p);
      return (['index', 'middle'] as const).map((finger) => surfaceDistance(axes, tip('thumb'), axes, tip(finger)) * 1000);
    };
    // 三指围着笔杆，拇指和食指的指尖在笔的同一侧挨着
    for (const gap of gaps('pen')) {
      expect(gap).toBeGreaterThan(-1.5);
      expect(gap).toBeLessThan(12);
    }
    for (const gap of gaps('grip')) {
      expect(gap).toBeGreaterThan(45);
      expect(gap).toBeLessThan(72);
    }
  });
});
