import { MathUtils } from 'three';
import { expect, it } from 'vitest';
import { LANDMARK_JOINTS, LANDMARK_PARENT } from '../src/hand/skeleton';
import { restLandmarks } from '../src/tracking/landmarks';
import { loadTestAsset } from './assets';

/**
 * 模型手指伸直（静止姿态）时，关键点在远端指间关节处的折角与真实伸直手指上 MediaPipe 给出的一致（反折约 7°，见 landmarks.ts）。
 * 否则真实伸直的手指拟合出来远端指间关节是弯的。
 */
it('模型手指伸直时，远端指间关节处的关键点折角与真实伸直的手指一致', async () => {
  const { rig } = await loadTestAsset();
  const points = restLandmarks(rig);
  for (const dip of [7, 11, 15, 19]) {
    // 在远端指间关节的坐标系中量屈伸方向的折角：−Z 沿骨骼、+Y 手背，屈曲为正
    const inverse = rig.quaternions[LANDMARK_JOINTS[dip]].clone().invert();
    const before = points[dip].clone().sub(points[LANDMARK_PARENT[dip]]).applyQuaternion(inverse);
    const after = points[dip + 1].clone().sub(points[dip]).applyQuaternion(inverse);
    const bend = MathUtils.radToDeg(Math.atan2(before.y, -before.z) - Math.atan2(after.y, -after.z));
    expect(bend).toBeCloseTo(-7, 0);
  }
});
