import { Vector3 } from 'three';
import type { HandSide } from '../hand/skeleton';
import type { TrackingFrame } from './HandTracker';

/** 录下的一帧：时刻（毫秒）与 MediaPipe 的原始识别结果 */
export interface RecordedFrame {
  time: number;
  frame: TrackingFrame;
}

/**
 * 导出文件的格式（JSON）：只有关键点坐标，不含摄像头画面。时刻相对第一帧；关键点为 [x, y, z]（像素，同 TrackedHand.image）。
 * bench/replay.ts 读回后按原时序重放，复现真实摄像头下的追踪问题。
 */
export interface TrackingRecording {
  frames: {
    time: number;
    width: number;
    height: number;
    hands: { side: HandSide; score: number; image: [number, number, number][] }[];
  }[];
}

/** 开发用：保留最近 RECORD_WINDOW 毫秒的识别结果，随时导出 */
export class TrackingRecorder {
  private readonly frames: RecordedFrame[] = [];

  push(frame: TrackingFrame, time: number): void {
    this.frames.push({ time, frame });
    while (this.frames[0].time < time - RECORD_WINDOW) this.frames.shift();
  }

  clear(): void {
    this.frames.length = 0;
  }

  get empty(): boolean {
    return this.frames.length === 0;
  }

  export(): TrackingRecording {
    const start = this.frames[0]?.time ?? 0;
    return {
      frames: this.frames.map(({ time, frame }) => serializeFrame(time - start, frame)),
    };
  }
}

/** 一帧识别结果按导出格式存储 */
export function serializeFrame(time: number, frame: TrackingFrame): TrackingRecording['frames'][number] {
  return {
    time,
    width: frame.width,
    height: frame.height,
    hands: frame.hands.map(({ side, score, image }) => ({ side, score, image: image.map((p) => [p.x, p.y, p.z]) })),
  };
}

/** 读回导出的文件 */
export function parseRecording(recording: TrackingRecording): RecordedFrame[] {
  return recording.frames.map(({ time, width, height, hands }) => ({
    time,
    frame: {
      width,
      height,
      hands: hands.map(({ side, score, image }) => ({ side, score, image: image.map(([x, y, z]) => new Vector3(x, y, z)) })),
    },
  }));
}

/** 保留的时长（毫秒）：足够包含「摆好手势 → 看到问题 → 点导出」 */
const RECORD_WINDOW = 5000;
