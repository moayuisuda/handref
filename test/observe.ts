import { Quaternion, Vector3 } from 'three';
import type { RestRig } from '../src/hand/HandAsset';
import { forwardKinematics } from '../src/hand/kinematics';
import type { HandPose } from '../src/hand/pose';
import { JOINT_COUNT, LANDMARK_COUNT } from '../src/hand/skeleton';
import type { HandObservation } from '../src/tracking/geometry';
import { landmarkPositions } from '../src/tracking/landmarks';
import type { LandmarkNoise } from './noise';

/** 按骨架 rig 摆出姿势，返回 21 个关键点位置（与 MediaPipe 同一定义，见 landmarks.ts） */
export function posedLandmarks(rig: RestRig, pose: HandPose): Vector3[] {
  const q = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
  const p = Array.from({ length: JOINT_COUNT }, () => new Vector3());
  forwardKinematics(rig, pose, q, p);
  return landmarkPositions(q, p, Array.from({ length: LANDMARK_COUNT }, () => new Vector3()));
}

/**
 * 把关键点放到镜头前 distance 米处，按针孔相机生成观测（与 geometry.ts 的 observeHand 输出同一约定）。
 * noise 为可选的噪声生成器：每次生成一帧各关键点在画面平面、深度方向上的误差（米）。
 */
export function observe(points: Vector3[], distance = 0.35, noise?: LandmarkNoise): HandObservation {
  const camera = points.map((p) => p.clone().add(new Vector3(0, 0, -distance)));
  const wristZ = camera[0].z;
  const errors = noise?.();
  return {
    points: camera.map((p, i) => {
      const d = -p.z;
      const e = errors?.[i] ?? new Vector3();
      return new Vector3((p.x + e.x) / d, (p.y + e.y) / d, p.z - wristZ + e.z);
    }),
    depth: -wristZ,
  };
}
