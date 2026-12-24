const percentile = (samples: number[], q: number) =>
  [...samples].sort((a, b) => a - b)[Math.ceil(samples.length * q) - 1];
export const stats = (samples: number[]) => [0.5, 0.95].map(q => +percentile(samples, q).toFixed(3));

// 与 ClothSolver.encode 的下装帧顺序一致。首子步从锚点开始，要传递更多层。
export const pushes = 8;
export const followPasses = (s: number) => s === 0 ? 16 : 4;

export interface Snapshot {
  frame: number;
  ne: number;
  nh: number;
  data: Record<string, ArrayBuffer>;
  expected: ArrayBuffer;
}

export function cpu(module: WebAssembly.Module, { data, ne, nh }: Snapshot) {
  const vertices = data.previous.byteLength / 16, count = data.contacts.byteLength / 16;
  const wasm = new WebAssembly.Instance(module).exports as WebAssembly.Exports & {
    memory: WebAssembly.Memory;
    stretch: (...args: number[]) => void;
    bend: (...args: number[]) => void;
    measure: (...args: number[]) => void;
    solveContacts: (...args: number[]) => void;
    follow: (...args: number[]) => void;
  };
  // 第一页留给模块常量。所有按点和按接触的数组一次分配，回放时不跨边界传数组。
  const page = 65536;
  let cursor = wasm.memory.buffer.byteLength;
  const allocate = (bytes: number) => {
    const start = cursor;
    cursor += Math.ceil(bytes / 16) * 16;
    return start;
  };
  const ptr = Object.fromEntries(Object.entries(data).map(([key, bytes]) => [key, allocate(bytes.byteLength)]));
  const x = allocate(vertices * 16), led = allocate(vertices * 16), sum = allocate(vertices * 16);
  const separation = allocate(count * 4), gaps = allocate(count * 16);
  const bound = allocate(vertices * 4), touched = allocate(count), scratch = allocate(32);
  wasm.memory.grow(Math.ceil((cursor - wasm.memory.buffer.byteLength) / page));
  const memory = new Uint8Array(wasm.memory.buffer);
  for (const [name, bytes] of Object.entries(data)) memory.set(new Uint8Array(bytes), ptr[name]);
  // common.wgsl 的 Params，使用本次求解实际上传的面料参数。
  const { 5: tension, 6: compression, 7: bendScale, 8: crease } = new Float32Array(data.params);
  const steps = new Float32Array(data.params)[27];
  return {
    steps, count,
    x: new Float32Array(memory.buffer, x, vertices * 4),
    led: new Float32Array(memory.buffer, led, vertices * 4),
    distance: new Float32Array(memory.buffer, separation, count),
    gaps: new Float32Array(memory.buffer, gaps, count * 4),
    touched: new Uint8Array(memory.buffer, touched, count),
    push() {
      wasm.solveContacts(x, ptr.previous, ptr.restPosition, ptr.contacts, count, separation, gaps, led, sum,
        bound, touched, scratch, ptr.moves, ptr.searched, vertices, ptr.params, pushes);
    },
    fabric() {
      memory.copyWithin(x, ptr.previous, ptr.previous + vertices * 16);
      wasm.stretch(x, ptr.edges, ptr.edgeRest, ne, tension, compression, 0);
      wasm.bend(x, ptr.hinges, ptr.hingeWeight, nh, bendScale, crease);
      wasm.stretch(x, ptr.edges, ptr.edgeRest, ne, tension, compression, 1);
    },
    measure() { wasm.measure(ptr.previous, ptr.contacts, count, separation, gaps); },
    follow(s: number) {
      memory.copyWithin(led, ptr.carried, ptr.carried + vertices * 16);
      wasm.follow(ptr.previous, ptr.contacts, count, separation, led, sum, vertices, ptr.params, followPasses(s));
    },
  };
}

export function error(actual: Float32Array, reference: ArrayBuffer, stride = 1, component = 0) {
  const expected = new Float32Array(reference);
  if (actual.length !== expected.length) throw new Error('Mismatched snapshot lengths');
  let max = 0;
  for (let i = component; i < actual.length; i += stride) max = Math.max(max, Math.abs(actual[i] - expected[i]));
  return max;
}


export function timeFrame(run: ReturnType<typeof cpu>) {
  const begin = performance.now();
  let pushing = 0;
  for (let s = 0; s < run.steps; s++) {
    run.fabric();
    run.measure();
    run.follow(s);
    const t = performance.now();
    run.push();
    pushing += performance.now() - t;
  }
  return { elapsed: performance.now() - begin, pushing };
}

export const warmup = 4, samples = 15;

// 在没有 GPU 的设备上复用同一组核函数，并用采样时的 WebGPU 输出验证结果。
export async function offline(payload: string, report: (result: object) => void) {
  const decode = (text: string) => Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer;
  const stream = new Blob([decode(payload)]).stream().pipeThrough(new DecompressionStream('gzip'));
  const { wasm, snapshots } = JSON.parse(await new Response(stream).text(),
    (_, value) => typeof value === 'string' ? decode(value) : value) as { wasm: ArrayBuffer; snapshots: Snapshot[] };
  const module = await WebAssembly.compile(wasm);
  for (const snapshot of snapshots) {
    const run = cpu(module, snapshot);
    run.fabric();
    run.measure();
    run.follow(0);
    run.push();
    const delta = error(run.x, snapshot.expected);
    if (!(delta < 1e-5)) throw new Error('CPU and WebGPU positions differ by more than the allowed tolerance.');
    const elapsed: number[] = [], pushing: number[] = [];
    for (let i = -warmup; i < samples; i++) {
      const timing = timeFrame(run);
      if (i >= 0) {
        elapsed.push(timing.elapsed);
        pushing.push(timing.pushing);
      }
    }
    report({ frame: snapshot.frame, elapsed: stats(elapsed), pushing: stats(pushing), delta });
  }
}
