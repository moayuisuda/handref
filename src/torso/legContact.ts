import { Vector3 } from 'three';
import { convexGap } from '../math/convexGap';
import { contours } from './legs.json';
import type { TorsoFrames } from './skeleton';
import { skinPoint } from './skinning';

/** 表面之间预留的间隙（米）。腿间给两层裤片留空间，露出的脚只留网格精度余量。 */
const CLOTH_GAP = 0.003;
const FOOT_GAP = 0.001;

const PARTS = ['thigh', 'shin', 'heel', 'forefoot'] as const;
const isFoot = (part: typeof PARTS[number]) => part === 'heel' || part === 'forefoot';
export const LEG_SAMPLES = PARTS.length;

/** 与显示用网格相同的顶点及蒙皮权重，只保留各段凸包的顶点。 */
const clouds = contours.map((leg) => PARTS.map((part) => leg[part].map(() => new Vector3())));

/** 分段处理屈膝和勾脚，避免把膝窝、脚背上方的空位也填进凸包。 */
function poseLegs(frames: TorsoFrames): void {
  for (const [side, cloud] of clouds.entries()) {
    for (let part = 0; part < LEG_SAMPLES; part++) {
      const points = contours[side][PARTS[part]];
      for (let i = 0; i < points.length; i++) skinPoint(frames, points[i], cloud[part][i]);
    }
  }
}

/** 依次写入每侧大腿、小腿、脚跟、前脚掌与对侧腿的净间距。 */
export function legClearance(frames: TorsoFrames, out: Float64Array): Float64Array {
  poseLegs(frames);
  const [right, left] = clouds;
  out.fill(Infinity);
  for (let i = 0; i < LEG_SAMPLES; i++) {
    for (let j = 0; j < LEG_SAMPLES; j++) {
      const margin = isFoot(PARTS[i]) && isFoot(PARTS[j]) ? FOOT_GAP : CLOTH_GAP;
      const gap = convexGap(right[i], left[j]) - margin;
      out[i] = Math.min(out[i], gap);
      out[j + LEG_SAMPLES] = Math.min(out[j + LEG_SAMPLES], gap);
    }
  }
  return out;
}
