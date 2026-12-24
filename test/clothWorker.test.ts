import { afterEach, expect, it, vi } from 'vitest';
import type { ClothRequest, ClothResponse } from '../src/garment/clothProtocol';
import { defaultTuning } from '../src/garment/garments';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

/** 走实际 Worker 消息队列，显卡申请由各用例控制。 */
async function worker(requestAdapter?: () => Promise<unknown>) {
  const receive = vi.fn<(response: ClothResponse) => void>();
  // 移交缓冲后，Worker 端的原数组会失效。再次穿同款可检出误移交的版型缓存。
  const postMessage = (response: ClothResponse, transfer: Transferable[]) => receive(structuredClone(response, { transfer }));
  const scope = { isSecureContext: true, postMessage, onmessage: null as null | ((e: { data: ClothRequest }) => void) };
  vi.stubGlobal('self', scope);
  vi.stubGlobal('navigator', { gpu: requestAdapter && { requestAdapter } });
  await import('../src/garment/cloth.worker');
  return async (id: number, kind: 'shirt' | 'pleated' = 'shirt') => {
    receive.mockClear();
    scope.onmessage!({ data: { type: 'dress', id, kind, upperFigure: 'female', fit: 'regular', sleeve: 'long', pleatedLength: null, tuning: defaultTuning(kind), unbuttoned: 0 } });
    await vi.waitFor(() => expect(receive).toHaveBeenCalledTimes(1), { timeout: 15000 });
    return receive.mock.calls[0][0];
  };
}

it('未提供 WebGPU 时区分安全连接和浏览器能力', async () => {
  const dress = await worker();
  expect(await dress(1)).toMatchObject({ id: 1, type: 'unavailable', failure: { reason: 'unsupported' } });
  Object.assign(self, { isSecureContext: false });
  expect(await dress(2)).toMatchObject({ id: 2, type: 'unavailable', failure: { reason: 'insecure' } });
});

it('申请异常和编译失败均可重试，释放编译失败的设备，保留各次失败阶段', async () => {
  const destroy = vi.fn();
  const requestAdapter = vi.fn()
    .mockRejectedValueOnce(new Error('adapter rejected'))
    .mockResolvedValueOnce({ requestDevice: async () => { throw new Error('device rejected'); } })
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce({ requestDevice: async () => ({ destroy, createShaderModule() { throw new Error('shader rejected'); } }) })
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
