import { readFileSync } from 'node:fs';
import { afterEach, expect, it, vi } from 'vitest';
import type { ClothRequest, ClothResponse, GpuProblem } from '../src/garment/clothProtocol';
import { defaultTuning } from '../src/garment/garments';
import { CALM } from '../src/garment/Wind';

afterEach(() => {
  vi.unstubAllGlobals();
});

/** 预先算好的布形（src/garment/baked/）从磁盘读，Node 的 fetch 不认 file: 地址 */
function serveFiles() {
  const fetch = vi.fn(async (url: URL) => new Response(readFileSync(url)));
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

/** 走实际 Worker 消息队列，显卡申请由各用例控制。problems 记录改由 CPU 计算的原因，收到后与主线程一样重新发来衣服 */
async function worker(requestAdapter?: () => Promise<unknown>, isSecureContext = true) {
  vi.resetModules();
  const receive = vi.fn<(response: ClothResponse) => void>();
  const problems: GpuProblem[] = [];
  let request: ClothRequest;
  // 移交缓冲后，Worker 端的原数组会失效。再次穿同款可检出误移交的版型缓存。
  const postMessage = (response: ClothResponse, transfer: Transferable[]) => {
    if (response.type === 'software') {
      problems.push(response.problem);
      scope.onmessage!({ data: request });
    } else receive(structuredClone(response, { transfer }));
  };
  const scope = { isSecureContext, postMessage, onmessage: null as null | ((e: { data: ClothRequest }) => void) };
  vi.stubGlobal('self', scope);
  vi.stubGlobal('navigator', { gpu: requestAdapter && { requestAdapter } });
  await import('../src/garment/cloth.worker');
  const dress = async (id: number, kind: 'shirt' | 'pleated' | 'yukata' = 'shirt', tuning = defaultTuning(kind)) => {
    receive.mockClear();
    request = { type: 'dress', id, kind, upperFigure: 'female', fit: 'regular', sleeve: 2, pleatedLength: null, tuning, unbuttoned: 0, detail: 1, restore: 'default' };
    scope.onmessage!({ data: request });
    await vi.waitFor(() => expect(receive).toHaveBeenCalledTimes(1), { timeout: 30000 });
    return receive.mock.calls[0][0];
  };
  /** 不等返回，与 step 排在同一个队列里 */
  const send = (message: ClothRequest) => scope.onmessage!({ data: message });
  return Object.assign(dress, { problems, send, receive });
}

it('用不了 WebGPU 时说明原因，由 CPU 穿上衣服，换衣不再重新申请显卡', async () => {
  const dress = await worker();
  for (const [id, kind] of [[1, 'shirt'], [2, 'pleated']] as const) {
    const result = await dress(id, kind);
    if (result.type !== 'dressed') throw new Error(JSON.stringify(result));
    expect(result.id).toBe(id);
    expect(result.frame.positions.every(Number.isFinite)).toBe(true);
  }
  expect(dress.problems).toEqual([{ reason: 'unsupported', detail: 'WorkerNavigator.gpu missing' }]);
});

it('分清不安全的连接、没有适配器、设备创建失败和着色器编译失败，释放编译失败的设备', async () => {
  const insecure = await worker(undefined, false);
  expect(await insecure(1, 'pleated')).toMatchObject({ type: 'dressed' });
  expect(insecure.problems).toMatchObject([{ reason: 'insecure' }]);

  const missing = await worker(async () => null);
  expect(await missing(1, 'pleated')).toMatchObject({ type: 'dressed' });
  expect(missing.problems).toMatchObject([{ reason: 'adapter' }]);

  const rejected = await worker(vi.fn()
    .mockRejectedValueOnce(new Error('adapter rejected'))
    .mockResolvedValueOnce({ requestDevice: async () => { throw new Error('device rejected'); } })
    .mockResolvedValueOnce(null));
  expect(await rejected(1, 'pleated')).toMatchObject({ type: 'dressed' });
  expect(rejected.problems).toMatchObject([{ reason: 'device', detail: expect.stringMatching(/adapter rejected.*device rejected.*compatibility: no adapter/) }]);

  const destroy = vi.fn();
  const broken = await worker(async () => ({ requestDevice: async () => ({ destroy, createShaderModule() { throw new Error('shader rejected'); } }) }));
  expect(await broken(1, 'pleated')).toMatchObject({ type: 'dressed' });
  expect(broken.problems).toMatchObject([{ reason: 'pipeline', detail: expect.stringContaining('shader rejected') }]);
  expect(destroy).toHaveBeenCalledOnce();
});

it('标准模式均无适配器时，兼容模式能求解衬衫与百褶裙，换衣复用设备', async () => {
  const { instance } = await import('./webgpu');
  // 只控制标准模式的可用性，兼容设备、着色器编译和布料求解都交给 Dawn。
  const requestAdapter = vi.fn(async (options?: GPURequestAdapterOptions) =>
    options?.featureLevel === 'compatibility' ? instance.requestAdapter(options) : null);
  const dress = await worker(requestAdapter);
  for (const [id, kind] of [[1, 'shirt'], [2, 'pleated']] as const) {
    const result = await dress(id, kind);
    if (result.type !== 'dressed') throw new Error(JSON.stringify(result));
    expect(result.frame.positions.length).toBeGreaterThan(0);
    expect(result.frame.positions.every(Number.isFinite)).toBe(true);
  }
  expect(requestAdapter.mock.calls).toEqual([[{ powerPreference: 'high-performance' }], [], [{ featureLevel: 'compatibility' }]]);
});

it('浴衣的布腰带单独成段，从整三角形处开始：起点不是整数时显卡会拒绝画这一段', async () => {
  const { instance } = await import('./webgpu');
  serveFiles();
  const dress = await worker(() => instance.requestAdapter());
  const result = await dress(1, 'yukata');
  if (result.type !== 'dressed') throw new Error(JSON.stringify(result));
  const { parts, index } = result.garment;
  expect(parts.map(({ material }) => material)).toEqual(['cloth', 'sash']);
  for (const { start, count } of parts) expect([start % 3, count % 3]).toEqual([0, 0]);
  expect(parts[1].start + parts[1].count).toBe(index.length);
});

it('浴衣直接用预先算好的站姿和默认姿势，调过软硬的也从它起步，都不再从裁片模拟', async () => {
  const { instance } = await import('./webgpu');
  const fetch = serveFiles();
  const dress = await worker(() => instance.requestAdapter());
  for (const [id, tuning] of [[1, defaultTuning('yukata')], [2, { ...defaultTuning('yukata'), stiffness: 4 }]] as const) {
    const result = await dress(id, 'yukata', tuning);
    if (result.type !== 'dressed') throw new Error(JSON.stringify(result));
    expect(fetch).toHaveBeenCalledTimes(id);
    const shapes = [result.frame, result.restored!].map(({ particles }) => Buffer.from(particles.buffer));
    expect(Buffer.concat(shapes).equals(readFileSync('src/garment/baked/yukata-fine.bin'))).toBe(true);
  }
});

it('调软硬从现在的布形接着变，不回到站姿，也不重新穿上', async () => {
  const { instance } = await import('./webgpu');
  serveFiles();
  const dress = await worker(() => instance.requestAdapter());
  const dressed = await dress(1, 'yukata');
  if (dressed.type !== 'dressed') throw new Error(JSON.stringify(dressed));
  const { particles, pose } = dressed.restored!;
  dress.receive.mockClear();
  dress.send({ type: 'tune', id: 1, tuning: { ...defaultTuning('yukata'), stiffness: 4 } });
  for (let k = 0; k < 40; k++) dress.send({ type: 'step', id: 1, route: [pose], restart: null, wind: CALM, grab: null, dt: 1 / 60 });
  await vi.waitFor(() => expect(dress.receive).toHaveBeenCalledTimes(40), { timeout: 30000 });
  const shapes = dress.receive.mock.calls.flatMap(([message]) => message.type === 'stepped' && message.frame ? [message.frame.particles] : []);
  /** 离原来的布形最远的一点（米） */
  const change = (shape: Float32Array) => {
    let most = 0;
    for (let o = 0; o < shape.length; o += 3) most = Math.max(most, Math.hypot(shape[o] - particles[o], shape[o + 1] - particles[o + 1], shape[o + 2] - particles[o + 2]));
    return most;
  };
  // 原先停稳的布动了起来，但始终在原处附近
  expect(change(shapes[1])).toBeLessThan(0.01);
  expect(change(shapes.at(-1)!)).toBeGreaterThan(0.002);
  expect(change(shapes.at(-1)!)).toBeLessThan(0.1);
});

it('正穿着时直接换成另一份布形，之后静止不动；网格不同的不采用', async () => {
  const { instance } = await import('./webgpu');
  serveFiles();
  const dress = await worker(() => instance.requestAdapter());
  const dressed = await dress(1, 'yukata');
  if (dressed.type !== 'dressed') throw new Error(JSON.stringify(dressed));
  const { pattern, particles, pose } = dressed.restored!;
  const shape = { pattern, particles, pose };
  dress.receive.mockClear();
  dress.send({ type: 'step', id: 1, route: [pose], restart: 'standing', wind: CALM, grab: null, dt: 1 / 60 });
  dress.send({ type: 'restore', id: 1, shape: { ...shape, pattern: pattern + 1 } });
  dress.send({ type: 'restore', id: 1, shape });
  dress.send({ type: 'step', id: 1, route: [pose], restart: null, wind: CALM, grab: null, dt: 1 / 60 });
  await vi.waitFor(() => expect(dress.receive).toHaveBeenCalledTimes(4), { timeout: 30000 });
  const [, refused, restored, next] = dress.receive.mock.calls.map(([message]) => message);
  expect(refused).toEqual({ type: 'restored', id: 1, frame: null });
  expect(restored).toMatchObject({ type: 'restored', frame: { particles } });
  expect(next).toEqual({ type: 'stepped', id: 1, frame: null });
});
