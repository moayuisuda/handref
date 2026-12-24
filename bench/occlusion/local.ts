import { measureGirth } from '../../src/hand/girth';
import type { HandAsset } from '../../src/hand/HandAsset';
import type { HandObservation } from '../../src/tracking/geometry';
import type { HandFitter } from '../../src/tracking/HandFitter';
import { webcamFocal } from '../../src/tracking/geometry';
import type { TrackedHand } from '../../src/tracking/HandTracker';
import { junctionVote } from './junction';
import { orderConstraints } from './orderFit';
import { decide } from '../../src/tracking/occlusion/tracker';

// 仅在有弱证据时同步读取检测所在视频帧的局部像素。视频与关键点都未镜像。
function frameReader(video: HTMLVideoElement) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  return (x: number, y: number, size: number) => {
    if (size > canvas.width || size > canvas.height) canvas.width = canvas.height = size;
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(video, x, y, size, size, 0, 0, size, size);
    return ctx.getImageData(0, 0, size, size).data;
  };
}

export function localOrder(asset: HandAsset, video: HTMLVideoElement) {
  const widths = measureGirth(asset);
  const read = frameReader(video);
  const tracks = new WeakMap<HandFitter, ReturnType<typeof orderConstraints>>();
  return (fit: HandFitter, obs: HandObservation, fresh: boolean, hand: TrackedHand) => {
    let constrain = tracks.get(fit);
    if (fresh || !constrain) {
      constrain = orderConstraints(widths, { decide, evidence: 'supported' });
      tracks.set(fit, constrain);
    }
    return constrain(fit, obs, undefined, pair => junctionVote(
      read, hand.image, pair, widths, webcamFocal(video.videoWidth, video.videoHeight) / obs.depth,
    ))?.applyConstraint;
  };
}
