import { mathImports } from './wasmModule';

/**
 * 多个线程一起做一次提交里的各项工作。每个线程都从头到尾走一遍清单：能领到段就算，领完了等别人把这一项算完，再看下一项。
 * 线程晚到、没启动都不影响结果，只是少一个帮手。
 */

/** 一次派发，或一次只能由求解线程做的复制（没有 program） */
export interface Job {
  program?: { module: number; entry: string };
  /** 工作组个数，分成 chunks 段。只有一段的不值得叫醒别的线程，由求解线程自己做 */
  groups: number;
  chunks: number;
  /** 各绑定的地址与字节数 */
  args: number[];
}

export type Program = (first: number, last: number, groups: number, ...args: number[]) => void;

/** 每项工作两个计数：已领走的段、已算完的段 */
export const COUNTERS = 2;

/** 等待时先空转这么多次再睡：多数工作只差几微秒，睡下再叫醒要几十微秒 */
const SPINS = 4000;

/** 求解线程给 run 直接执行复制；帮手线程不会领到只有一段的工作 */
export function work(jobs: Job[], counters: Int32Array<SharedArrayBuffer>, run: (job: Job, index: number, first: number, last: number) => void, helper: boolean): void {
  jobs.forEach((job, index) => {
    const { groups, chunks } = job;
    const taken = COUNTERS * index, done = taken + 1;
    if (chunks > 1 || !helper) {
      for (let chunk = Atomics.add(counters, taken, 1); chunk < chunks; chunk = Atomics.add(counters, taken, 1)) {
        run(job, index, Math.floor((groups * chunk) / chunks), Math.floor((groups * (chunk + 1)) / chunks));
        if (Atomics.add(counters, done, 1) === chunks - 1) Atomics.notify(counters, done);
      }
    }
    let finished = Atomics.load(counters, done);
    for (let spins = 0; finished < chunks; finished = Atomics.load(counters, done)) {
      if (++spins > SPINS) Atomics.wait(counters, done, finished);
    }
  });
}

/** 每个线程各有一份实例：scratch 是它自己的 var<private>，其余内存共用 */
export const imports = (memory: WebAssembly.Memory, scratch: number) => ({ env: { memory, scratch }, math: mathImports });
