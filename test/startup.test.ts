import { readFileSync } from 'node:fs';
import { afterEach, expect, it, vi } from 'vitest';
import { SubjectModels } from '../src/app/SubjectModels';
import { downloadFiles, pruneImmutableCache } from '../src/core/download';
import { ClothClient } from '../src/garment/ClothClient';
import { defaultTuning } from '../src/garment/garments';

afterEach(() => vi.unstubAllGlobals());

it('上装不下载模型，腿模失败不影响手部，重试仅下载失败的模型，再次切换复用解析结果', async () => {
  const models = new SubjectModels();
  const fetch = vi.fn(async (url: string) => new Response(readFileSync('public' + url)))
    .mockResolvedValueOnce(new Response(null, { status: 503 }));
  vi.stubGlobal('fetch', fetch);
  await models.prepare(null);
  expect(fetch).not.toHaveBeenCalled();
  await expect(models.prepare('legs')).rejects.toThrow('503');
  await models.prepare('hand-right');
  const hand = models.hand;
  expect(hand.geometry.attributes.position.count).toEqual(hand.geometry.attributes.skinWeight.count);
  await models.prepare('legs');
  expect(models.form('legs').attributes.skinWeight.count).toEqual(models.form('legs').attributes.position.count);
  await models.prepare('hand-right');
  expect(models.hand).toBe(hand);
  expect(fetch.mock.calls.map(([url]) => url)).toEqual(['/models/legs.glb', '/models/hand-right.glb', '/models/legs.glb']);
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

it('浏览器拒绝持久缓存时摄像头仍可下载，网络响应不完整时仍然报错', async () => {
  const bytes = readFileSync('public/models/selftest-hand.jpg');
  const file = { url: '/test', size: bytes.length, immutable: true };
  vi.stubGlobal('caches', { open: async () => { throw new DOMException('Blocked', 'SecurityError'); } });
  vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(new Response(bytes)).mockResolvedValueOnce(new Response(bytes.subarray(1))));
  const [loaded] = await downloadFiles([file]);
  expect(Buffer.from(loaded).equals(bytes)).toBe(true);
  await pruneImmutableCache([file]);
  await expect(downloadFiles([file])).rejects.toThrow(String(file.size));
});

it('Worker 脚本加载失败后结束准备状态，重试新建 Worker，忽略旧响应', async () => {
  const workers: Worker[] = [];
  vi.stubGlobal('location', { search: '' });
  vi.stubGlobal('Worker', class {
    postMessage = vi.fn();
    terminate = vi.fn();
    constructor() { workers.push(this as unknown as Worker); }
  });
  const unavailable = vi.fn();
  const client = new ClothClient({ grab: () => null, dressed: vi.fn(), stepped: vi.fn(), unavailable, software: vi.fn(), lost: vi.fn() });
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
