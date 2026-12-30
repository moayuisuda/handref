import { COUNTERS, imports, work, type Job, type Program } from './jobs';
import type { ThreadMessage } from './cpuThread.worker';
import { compileWgsl } from './wgslCompiler';

/**
 * 由 CPU 实现的 GPUDevice，用在没有 WebGPU 的设备上：着色器编译成 WebAssembly（wgslCompiler.ts），缓冲放在同一块 WebAssembly 内存里。
 * 只实现布料求解（clothGpu.ts、ClothSolver.ts）用到的那部分接口，求解器不必知道自己在哪里运行。
 * 命令在提交时立即依次执行完，所以回读不用等，也不会丢失设备。
 * 页面处于跨源隔离时（线程才能共用内存）另开几个线程一起算，否则只用求解器所在的线程。
 */

const USAGE = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
const MAP_MODE = { READ: 1, WRITE: 2 };

const PAGE = 65536;
/** 缓冲的起点对齐到 vec4 */
const ALIGNMENT = 16;

/** 多个线程共用的内存要事先定下上限（页）。最重的衣服在精细档用几十 MB */
const SHARED_PAGES = 4096;
/** 连求解线程在内最多用几个线程，再多时等待抵消了收益 */
const MAX_THREADS = 4;
/** 一段至少这么多工作组，否则分派比计算还慢 */
const CHUNK_GROUPS = 4;
/** 各处的计算量不均匀，分得比线程多几倍，先算完的多领几段 */
const CHUNKS_PER_THREAD = 4;

/** WebAssembly 内存里的分配：空闲的区间按地址排列，取第一个放得下的 */
class Heap {
  readonly memory: WebAssembly.Memory;
  private free = [{ start: ALIGNMENT, size: PAGE - ALIGNMENT }];

  constructor(shared: boolean) {
    this.memory = new WebAssembly.Memory(shared ? { initial: 1, maximum: SHARED_PAGES, shared } : { initial: 1 });
  }

  /** 分配并清零 */
  allocate(bytes: number): number {
    const size = Math.ceil(bytes / ALIGNMENT) * ALIGNMENT;
    let slot = this.free.find((range) => range.size >= size);
    if (!slot) {
      const pages = Math.ceil(size / PAGE);
      this.release(this.memory.grow(pages) * PAGE, pages * PAGE);
      slot = this.free.at(-1)!;
    }
    const { start } = slot;
    slot.start += size;
    slot.size -= size;
    if (!slot.size) this.free.splice(this.free.indexOf(slot), 1);
    this.bytes(start, size).fill(0);
    return start;
  }

  /** 归还一段，与前后相邻的空闲区间合并 */
  release(start: number, bytes: number): void {
    const size = Math.ceil(bytes / ALIGNMENT) * ALIGNMENT;
    const next = this.free.findIndex((range) => range.start > start);
    const at = next < 0 ? this.free.length : next;
    this.free.splice(at, 0, { start, size });
    for (const i of [at, at - 1]) {
      const low = this.free[i], high = this.free[i + 1];
      if (!low || !high || low.start + low.size !== high.start) continue;
      low.size += high.size;
      this.free.splice(i + 1, 1);
    }
  }

  /** 内存增长后旧的视图失效，每次现取 */
  bytes(start: number, size: number): Uint8Array {
    return new Uint8Array(this.memory.buffer, start, size);
  }
}

/** 回读用的缓冲只由 JS 读，放在 WebAssembly 内存之外：getMappedRange 要给出独立的 ArrayBuffer */
class CpuBuffer {
  readonly start: number = 0;
  private readonly host: ArrayBuffer | null = null;

  constructor(private readonly heap: Heap, readonly size: number, usage: number) {
    if (usage & USAGE.MAP_READ) this.host = new ArrayBuffer(size);
    else this.start = heap.allocate(size);
  }

  bytes(offset: number, size: number): Uint8Array {
    return this.host ? new Uint8Array(this.host, offset, size) : this.heap.bytes(this.start + offset, size);
  }

  async mapAsync(): Promise<void> {}
  getMappedRange(): ArrayBuffer { return this.host!; }
  unmap(): void {}
  destroy(): void { if (!this.host) this.heap.release(this.start, this.size); }
}

interface CpuModule { id: number; exports: Promise<WebAssembly.Exports>; entries: Map<string, number[]> }
interface CpuPipeline {
  module: number;
  entry: string;
  run: Program;
  getBindGroupLayout(): number[];
}
interface CpuBinding { buffer: CpuBuffer; offset?: number; size?: number }

/** 一条命令：给各线程的清单，与求解线程执行它的方法 */
interface Command { job: Job; run: (first: number, last: number) => void }

class CpuEncoder {
  private readonly commands: Command[] = [];

  constructor(private readonly threads: number) {}

  beginComputePass() {
    const { commands, threads } = this;
    let pipeline: CpuPipeline, args: number[];
    return {
      setPipeline: (next: CpuPipeline) => { pipeline = next; },
      setBindGroup: (_index: number, bound: number[]) => { args = bound; },
      dispatchWorkgroups: (groups: number) => {
        if (!groups) return;
        const { run, module, entry } = pipeline;
        const bound = args;
        const chunks = threads === 1 ? 1 : Math.max(1, Math.min(Math.floor(groups / CHUNK_GROUPS), threads * CHUNKS_PER_THREAD));
        commands.push({
          job: { program: { module, entry }, groups, chunks, args: bound },
          run: (first, last) => run(first, last, groups, ...bound),
        });
      },
      end: () => {},
    };
  }

  copyBufferToBuffer(from: CpuBuffer, fromOffset: number, to: CpuBuffer, toOffset: number, size: number): void {
    this.commands.push({ job: { groups: 1, chunks: 1, args: [] }, run: () => to.bytes(toOffset, size).set(from.bytes(fromOffset, size)) });
  }

  finish() { return this.commands; }
}

class CpuDevice {
  private readonly heap: Heap;
  private readonly helpers: Worker[];
  private modules = 0;
  readonly lost = new Promise<never>(() => {});

  constructor(threads: number) {
    this.heap = new Heap(threads > 1);
    this.helpers = Array.from({ length: threads - 1 }, () => new Worker(new URL('./cpuThread.worker.ts', import.meta.url), { type: 'module' }));
  }

  readonly queue = {
    submit: (buffers: Command[][]) => {
      const commands = buffers.flat();
      if (!this.helpers.length) {
        for (const { job, run } of commands) run(0, job.groups);
        return;
      }
      const jobs = commands.map(({ job }) => job);
      // 每次提交用新的计数，上次来迟的线程看到的仍是全部领完的旧清单
      const counters = new Int32Array(new SharedArrayBuffer(4 * COUNTERS * jobs.length));
      this.tell(() => ({ type: 'work', jobs, counters }));
      work(jobs, counters, (_, index, first, last) => commands[index].run(first, last), false);
    },
    writeBuffer: (buffer: CpuBuffer, offset: number, data: ArrayBuffer | ArrayBufferView<ArrayBuffer>) => {
      const from = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
      buffer.bytes(offset, from.length).set(from);
    },
  };

  private tell(message: () => ThreadMessage): void {
    for (const helper of this.helpers) helper.postMessage(message());
  }

  createBuffer({ size, usage }: { size: number; usage: number }): CpuBuffer {
    return new CpuBuffer(this.heap, size, usage);
  }

  createShaderModule({ code }: { code: string }): CpuModule {
    const { heap: { memory } } = this;
    const id = this.modules++;
    const { bytes, entries, scratch } = compileWgsl(code, this.helpers.length ? SHARED_PAGES : undefined);
    const exports = WebAssembly.compile(bytes).then((module) => {
      this.tell(() => ({ type: 'module', id, module, memory, scratch: this.heap.allocate(scratch) }));
      return WebAssembly.instantiate(module, imports(memory, this.heap.allocate(scratch)));
    }).then((instance) => instance.exports);
    return { id, exports, entries };
  }

  async createComputePipelineAsync({ compute: { module, entryPoint } }: { compute: { module: CpuModule; entryPoint: string } }): Promise<CpuPipeline> {
    const bindings = module.entries.get(entryPoint)!;
    const exports = await module.exports;
    return { module: module.id, entry: entryPoint, run: exports[entryPoint] as Program, getBindGroupLayout: () => bindings };
  }

  /** 绑定直接换成程序的参数 */
  createBindGroup({ layout, entries }: { layout: number[]; entries: { binding: number; resource: CpuBinding }[] }): number[] {
    return layout.flatMap((binding) => {
      const { buffer, offset = 0, size = buffer.size - offset } = entries.find((entry) => entry.binding === binding)!.resource;
      return [buffer.start + offset, size];
    });
  }

  createCommandEncoder(): CpuEncoder { return new CpuEncoder(this.helpers.length + 1); }
  destroy(): void { for (const helper of this.helpers) helper.terminate(); }
}

export function openCpuDevice(): GPUDevice {
  // 没有 WebGPU 的浏览器也没有这两组常量，求解器建缓冲时要用
  const scope = globalThis as { GPUBufferUsage?: unknown; GPUMapMode?: unknown };
  scope.GPUBufferUsage ??= USAGE;
  scope.GPUMapMode ??= MAP_MODE;
  // 只实现了用到的接口，类型上与完整的 GPUDevice 不相容
  const threads = globalThis.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency, MAX_THREADS) : 1;
  return new CpuDevice(threads) as unknown as GPUDevice;
}
