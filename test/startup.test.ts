import { readFileSync } from 'node:fs';
import { afterEach, expect, it, vi } from 'vitest';
import { SubjectModels } from '../src/app/SubjectModels';
import { downloadFiles, pruneImmutableCache } from '../src/core/download';
import { ClothClient } from '../src/garment/ClothClient';
import type { ClothResponse } from '../src/garment/clothProtocol';
import { defaultTuning } from '../src/garment/garments';

afterEach(() => vi.unstubAllGlobals());

it('上装不下载模型，腿模失败不影响手部，重试仅下载失败的模型，再次切换复用解析结果', async () => {
  const models = new SubjectModels();
  const fetch = vi.fn(async (url: string) => new Response(readFileSync('public' + url.split('?')[0])));
  for (let i = 0; i < 3; i++) fetch.mockResolvedValueOnce(new Response(null, { status: 503 }));
  vi.stubGlobal('fetch', fetch);
  await models.prepare(null);
  expect(fetch).not.toHaveBeenCalled();
  vi.useFakeTimers();
  const failed = expect(models.prepare('legs')).rejects.toThrow('503');
  await vi.runAllTimersAsync();
  await failed;
  vi.useRealTimers();
  await models.prepare('hand-right');
  const hand = models.hand;
  expect(hand.geometry.attributes.position.count).toEqual(hand.geometry.attributes.skinWeight.count);
  await models.prepare('legs');
  expect(models.form('legs').attributes.skinWeight.count).toEqual(models.form('legs').attributes.position.count);
  await models.prepare('hand-right');
  expect(models.hand).toBe(hand);
  const legs = expect.stringMatching(/^\/models\/legs\.glb\?v=[0-9a-f]{8}$/);
  expect(fetch.mock.calls.map(([url]) => url)).toEqual([legs, legs, legs, expect.stringContaining('hand-right.glb?v='), legs]);
});

it('快速切到上装时取消尚未完成的手模，过期的响应不能改变画面', async () => {
  const models = new SubjectModels();
  const request = Promise.withResolvers<Response>();
  const fetch = vi.fn((_path: string, _init: RequestInit) => request.promise);
  vi.stubGlobal('fetch', fetch);
  const old = models.prepare('hand-right');
  expect(await models.prepare(null)).toBe(true);
  expect(fetch.mock.calls[0][1].signal?.aborted).toBe(true);
  request.resolve(new Response(null, { status: 404 }));
  expect(await old).toBe(false);
});

it('浏览器拒绝持久缓存时仍可下载，响应不完整时重新取，进度不重复计', async () => {
  const bytes = readFileSync('public/models/selftest-hand.jpg');
  const file = { url: '/test', size: bytes.length, immutable: true };
  vi.stubGlobal('caches', { open: async () => { throw new DOMException('Blocked', 'SecurityError'); } });
  const fetch = vi.fn(async (_url: string, _init: RequestInit) => new Response(bytes)).mockResolvedValueOnce(new Response(bytes)).mockResolvedValueOnce(new Response(bytes.subarray(1)));
  vi.stubGlobal('fetch', fetch);
  const [loaded] = await downloadFiles([file]);
  expect(Buffer.from(loaded).equals(bytes)).toBe(true);
  await pruneImmutableCache([file]);
  const progress = vi.fn();
  const [again] = await downloadFiles([file], progress);
  expect(Buffer.from(again).equals(bytes)).toBe(true);
  expect(fetch.mock.calls[2][1].cache).toBe('reload');
  expect(progress).toHaveBeenLastCalledWith(1);
});

it('Worker 脚本加载失败后结束准备状态，重试新建 Worker，忽略旧响应', async () => {
  const workers: Worker[] = [];
  vi.stubGlobal('Worker', class {
    postMessage = vi.fn();
    terminate = vi.fn();
    constructor() { workers.push(this as unknown as Worker); }
  });
  const unavailable = vi.fn();
  const client = new ClothClient({ grab: () => null, dressed: vi.fn(), stepped: vi.fn(), unavailable, lost: vi.fn() });
  const dress = () => client.dress({
    kind: 'shirt', upperFigure: 'female', fit: 'regular', sleeve: 2,
    pleatedLength: null, tuning: defaultTuning('shirt'), unbuttoned: 0, detail: 1,
  }, Promise.resolve(undefined));
  await dress();
  workers[0].onerror?.call(workers[0], new Event('error') as ErrorEvent);
  expect(unavailable).toHaveBeenCalledWith(expect.objectContaining({ reason: 'worker' }));
  expect(workers[0].terminate).toHaveBeenCalledOnce();
  await dress();
  expect(workers[1].postMessage).toHaveBeenCalledWith(expect.objectContaining({ type: 'dress' }));
  workers[0].onmessageerror?.call(workers[0], new MessageEvent('messageerror'));
  expect(unavailable).toHaveBeenCalledOnce();
  workers[1].onmessageerror?.call(workers[1], new MessageEvent('messageerror'));
  expect(unavailable).toHaveBeenCalledTimes(2);
});

it('显卡丢失或申请失败后换新线程，旧线程的消息不再处理', async () => {
  const workers: Worker[] = [];
  vi.stubGlobal('Worker', class {
    postMessage = vi.fn();
    terminate = vi.fn();
    constructor() { workers.push(this as unknown as Worker); }
  });
  const listener = { grab: () => null, dressed: vi.fn(), stepped: vi.fn(), unavailable: vi.fn(), lost: vi.fn() };
  const client = new ClothClient(listener);
  const dress = () => client.dress({
    kind: 'shirt', upperFigure: 'female', fit: 'regular', sleeve: 2,
    pleatedLength: null, tuning: defaultTuning('shirt'), unbuttoned: 0, detail: 1,
  }, Promise.resolve(undefined));
  const answer = (worker: Worker, data: ClothResponse) => worker.onmessage?.call(worker, new MessageEvent('message', { data }));
  await dress();
  answer(workers[0], { type: 'lost', detail: 'unknown' });
  expect(listener.lost).toHaveBeenCalledWith('unknown');
  await dress();
  answer(workers[1], { type: 'unavailable', id: 2, failure: { reason: 'adapter', detail: 'no adapter' } });
  await dress();
  expect(workers).toHaveLength(3);
  expect(workers[0].terminate).toHaveBeenCalledOnce();
  expect(workers[1].terminate).toHaveBeenCalledOnce();
  answer(workers[1], { type: 'lost', detail: 'late' });
  expect(listener.lost).toHaveBeenCalledOnce();
  expect(listener.unavailable).toHaveBeenCalledOnce();
});
