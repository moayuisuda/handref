import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { createUpdateCheck } from '../desktop/updates';

const day = 86_400_000;
const release = (tag_name: string, flags = {}) =>
  Response.json({ tag_name, draft: false, prerelease: false, ...flags });

beforeEach(() => {
  const data = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => data.set(key, value),
  });
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('升级提醒跨重启保留，满七天重新提醒，期间的新版本不被旧版免打扰挡住', async () => {
  let tag = 'v1.10.0';
  const fetch = vi.fn(async () => release(tag));
  vi.stubGlobal('fetch', fetch);
  const notify = vi.fn(() => true);
  const launch = () => createUpdateCheck('1.9.9', notify)();
  await launch();
  await launch();
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(notify.mock.calls).toEqual([['1.10.0']]);
  vi.advanceTimersByTime(6 * day);
  await launch();
  expect(notify).toHaveBeenCalledTimes(1);
  vi.advanceTimersByTime(day);
  await launch();
  expect(notify).toHaveBeenCalledTimes(2);
  tag = 'v2.0.0';
  vi.advanceTimersByTime(day);
  await launch();
  expect(notify).toHaveBeenLastCalledWith('2.0.0');
});

it('连续聚焦不并发请求，失败后可重试，保存对话框阻止的提示不算已读', async () => {
  const response = Promise.withResolvers<Response>();
  const fetch = vi.fn().mockReturnValueOnce(response.promise).mockRejectedValueOnce(new TypeError('offline'))
    .mockImplementation(async () => release('v1.2.1'));
  vi.stubGlobal('fetch', fetch);
  const notify = vi.fn().mockReturnValueOnce(false).mockReturnValue(true);
  const check = createUpdateCheck('1.2.0', notify);
  const pending = check();
  await check();
  response.resolve(new Response(null, { status: 403 }));
  await pending;
  await check();
  expect(fetch).toHaveBeenCalledTimes(1);
  for (let i = 0; i < 3; i++) {
    vi.advanceTimersByTime(3_600_000);
    await check();
  }
  expect(notify.mock.calls).toEqual([['1.2.1'], ['1.2.1']]);
});

it('相同版本、回退、草稿、预发布和非版本标签均不提示', async () => {
  const fetch = vi.fn()
    .mockResolvedValueOnce(release('v1.10.0'))
    .mockResolvedValueOnce(release('v1.9.9'))
    .mockResolvedValueOnce(release('v2.0.0', { draft: true }))
    .mockResolvedValueOnce(release('v2.0.0', { prerelease: true }))
    .mockResolvedValueOnce(release('v2.0.0-rc.1'))
    .mockResolvedValueOnce(release('v2.0.0/other'));
  vi.stubGlobal('fetch', fetch);
  const notify = vi.fn(() => true);
  const check = createUpdateCheck('1.10.0', notify);
  for (let i = 0; i < 6; i++) {
    await check();
    vi.advanceTimersByTime(day);
  }
  expect(fetch).toHaveBeenCalledTimes(6);
  expect(notify).not.toHaveBeenCalled();
});
