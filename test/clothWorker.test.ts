import { readFileSync } from 'node:fs';
import { afterEach, expect, it, vi } from 'vitest';
import type { ClothRequest, ClothResponse } from '../src/garment/clothProtocol';
import { defaultTuning, defaultWind } from '../src/garment/garments';
import { defaultPose } from '../src/garment/poses';
import { CALM } from '../src/garment/Wind';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

/** 预先算好的布形（src/garment/baked/）从磁盘读，Node 的 fetch 不认 file: 地址 */
function serveFiles() {
  const fetch = vi.fn(async (url: URL) => new Response(readFileSync(url)));
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

/** 走实际 Worker 消息队列，显卡申请由各用例控制。 */
async function worker(requestAdapter?: () => Promise<unknown>) {
  const receive = vi.fn<(response: ClothResponse) => void>();
  // 移交缓冲后，Worker 端的原数组会失效。再次穿同款可检出误移交的版型缓存。
  const postMessage = (response: ClothResponse, transfer: Transferable[]) => receive(structuredClone(response, { transfer }));
  const scope = { isSecureContext: true, postMessage, onmessage: null as null | ((e: { data: ClothRequest }) => void) };
  vi.stubGlobal('self', scope);
  vi.stubGlobal('navigator', { gpu: requestAdapter && { requestAdapter } });
  await import('../src/garment/cloth.worker');
  const dress = async (id: number, kind: 'shirt' | 'pleated' | 'yukata' = 'shirt', tuning = defaultTuning(kind)) => {
    receive.mockClear();
    scope.onmessage!({ data: { type: 'dress', id, kind, upperFigure: 'female', fit: 'regular', sleeve: 2, pleatedLength: null, tuning, unbuttoned: 0, detail: 1, restore: { preset: defaultPose(kind), wind: defaultWind(kind) } } });
    await vi.waitFor(() => expect(receive).toHaveBeenCalledTimes(1), { timeout: 30000 });
    return receive.mock.calls[0][0];
  };
  /** 不等返回，与 step 排在同一个队列里 */
  const send = (message: ClothRequest) => scope.onmessage!({ data: message });
  return Object.assign(dress, { send, receive });
}

it('未提供 WebGPU 时区分安全连接和浏览器能力', async () => {
  const dress = await worker();
  expect(await dress(1)).toMatchObject({ id: 1, type: 'unavailable', failure: { reason: 'unsupported' } });
  Object.assign(self, { isSecureContext: false });
  expect(await dress(2)).toMatchObject({ id: 2, type: 'unavailable', failure: { reason: 'insecure' } });
});

it('申请异常和编译失败均可重试，释放编译失败的设备，保留各次失败阶段', async () => {
  const destroy = vi.fn(), features = new Set();
  const requestAdapter = vi.fn()
    .mockRejectedValueOnce(new Error('adapter rejected'))
    .mockResolvedValueOnce({ features, requestDevice: async () => { throw new Error('device rejected'); } })
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce({ features, requestDevice: async () => ({
      destroy,
      features,
      limits: { maxComputeWorkgroupSizeX: 256, maxComputeInvocationsPerWorkgroup: 256 },
      createShaderModule() { throw new Error('shader rejected'); },
    }) })
    .mockResolvedValue(null);
  const dress = await worker(requestAdapter);
  expect(await dress(1)).toMatchObject({ id: 1, failure: { reason: 'device', detail: expect.stringMatching(/adapter rejected.*device rejected.*compatibility: no adapter/) } });
  expect(await dress(2)).toMatchObject({ id: 2, failure: { reason: 'pipeline', detail: expect.stringContaining('shader rejected') } });
  expect(destroy).toHaveBeenCalledOnce();
  expect(await dress(3)).toMatchObject({ id: 3, failure: { reason: 'adapter' } });
});

it('首次申请均失败，重试时默认显卡能完成真实布料计算，成功后复用设备', async () => {
  const { instance } = await import('./webgpu');
  const requestAdapter = vi.fn()
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce(null)
    .mockImplementationOnce(() => instance.requestAdapter());
  const dress = await worker(requestAdapter);
  expect(await dress(1)).toMatchObject({ id: 1, type: 'unavailable', failure: { reason: 'adapter' } });
  for (const id of [2, 3]) {
    const result = await dress(id);
    if (result.type !== 'dressed') throw new Error(JSON.stringify(result));
    expect(result.id).toBe(id);
    expect(result.frame.positions.length).toBeGreaterThan(0);
    expect(result.frame.positions.every(Number.isFinite)).toBe(true);
  }
  const high = [{ powerPreference: 'high-performance' }];
  expect(requestAdapter.mock.calls).toEqual([high, [], [{ featureLevel: 'compatibility' }], high, []]);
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
    // 站姿、默认姿势，穿好后再提前取两个姿势
    expect(fetch).toHaveBeenCalledTimes(4 * id);
    const shapes = [result.frame, result.restored!].map(({ particles }) => Buffer.from(particles.buffer));
    for (const [i, name] of ['standing', 'standClasped'].entries()) expect(shapes[i].equals(readFileSync(`src/garment/baked/yukata-fine-${name}.bin`))).toBe(true);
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

it('从头摆时第一帧就是站好的衣服；直接换成另一份布形，之后静止不动；网格不同的不采用', async () => {
  const { instance } = await import('./webgpu');
  serveFiles();
  const dress = await worker(() => instance.requestAdapter());
  const dressed = await dress(1, 'yukata');
  if (dressed.type !== 'dressed') throw new Error(JSON.stringify(dressed));
  const { pattern, particles, pose } = dressed.restored!;
  const shape = { pattern, particles, pose };
  dress.receive.mockClear();
  dress.send({ type: 'step', id: 1, route: [pose], restart: 'standing', wind: CALM, grab: null, dt: 1 / 60 });
  dress.send({ type: 'restore', id: 1, restore: { ...shape, pattern: pattern + 1 } });
  dress.send({ type: 'restore', id: 1, restore: shape });
  dress.send({ type: 'step', id: 1, route: [pose], restart: null, wind: CALM, grab: null, dt: 1 / 60 });
  await vi.waitFor(() => expect(dress.receive).toHaveBeenCalledTimes(4), { timeout: 30000 });
  const [stood, refused, restored, next] = dress.receive.mock.calls.map(([message]) => message);
  // 不能是上一个动作的衣服套在站立的人台上
  expect(stood).toMatchObject({ type: 'stepped', frame: { positions: dressed.frame.positions, pose: dressed.frame.pose } });
  expect(refused).toEqual({ type: 'restored', id: 1, frame: null });
  expect(restored).toMatchObject({ type: 'restored', frame: { particles } });
  expect(next).toEqual({ type: 'stepped', id: 1, frame: null });
});
