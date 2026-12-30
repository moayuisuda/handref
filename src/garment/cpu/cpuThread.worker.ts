/// <reference lib="webworker" />
import { imports, work, type Job, type Program } from './jobs';

/** cpuDevice.ts 的帮手线程：先收到各着色器，之后每次提交收到一份工作清单，与求解线程一起做完 */

export type ThreadMessage =
  | { type: 'module'; id: number; module: WebAssembly.Module; memory: WebAssembly.Memory; scratch: number }
  | { type: 'work'; jobs: Job[]; counters: Int32Array<SharedArrayBuffer> };

const modules = new Map<number, WebAssembly.Exports>();

self.onmessage = ({ data }: MessageEvent<ThreadMessage>) => {
  if (data.type === 'module') {
    modules.set(data.id, new WebAssembly.Instance(data.module, imports(data.memory, data.scratch)).exports);
    return;
  }
  work(data.jobs, data.counters, ({ program, groups, args }, _, first, last) => {
    (modules.get(program!.module)![program!.entry] as Program)(first, last, groups, ...args);
  }, true);
};
