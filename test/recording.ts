import { existsSync, readFileSync } from 'node:fs';
import { it } from 'vitest';
import { parseRecording, type RecordedFrame } from '../src/tracking/TrackingRecorder';

// 录制仅保存在本机。只跳过没有对应文件的用例，损坏的录制仍会报错。
export function recordingTest(file: string, title: string, run: (frames: RecordedFrame[]) => void) {
  const url = new URL(`./data/${file}`, import.meta.url);
  it.skipIf(!existsSync(url))(title, () => run(parseRecording(JSON.parse(readFileSync(url, 'utf8')))));
}
