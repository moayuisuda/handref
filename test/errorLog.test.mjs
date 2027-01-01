import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import { expect, it } from 'vitest';
import { onRequestPost } from '../functions/api/errors.js';

// 用真实的 SQLite 执行建表和写入语句，只把同步接口接成 D1 的形状。
function setup() {
  const db = new DatabaseSync(':memory:');
  db.exec(readFileSync('functions/schema.sql', 'utf8'));
  const ERRORS = { prepare: (sql) => ({ bind: (...values) => ({ run: async () => db.prepare(sql).run(...values) }) }) };
  const send = async (body, origin = 'https://handref.top', browser = 'Chrome') => {
    const request = new Request('https://handref.top/api/errors', {
      method: 'POST', body, headers: { Origin: origin, 'User-Agent': browser, 'Content-Length': String(body.length) },
    });
    return (await onRequestPost({ request, env: { ERRORS } })).status;
  };
  return { send, rows: () => db.prepare('SELECT * FROM errors ORDER BY rowid').all() };
}

it('同一环境的同一错误合并计数，换了浏览器或应用另记一行，超长内容留头尾', async () => {
  const { send, rows } = setup();
  const report = JSON.stringify({ source: 'garment adapter', message: 'no adapter', webgl: 'Mali-G57', stack: 'x'.repeat(9000) + 'reason' });
  expect(await send(report)).toBe(204);
  expect(await send(report)).toBe(204);
  await send(report, 'https://handref.top', 'Firefox');
  await send(report, 'https://localhost');
  await send(report, 'tauri://localhost');
  await send(report, 'https://tauri.localhost');
  expect(rows().map(({ app, browser, count }) => [app, browser, count])).toEqual([['web', 'Chrome', 2], ['web', 'Firefox', 1], ['android', 'Chrome', 1], ['desktop', 'Chrome', 2]]);
  expect(rows()[0]).toMatchObject({ source: 'garment adapter', message: 'no adapter', webgl: 'Mali-G57', webgpu: '' });
  expect(rows()[0].stack).toHaveLength(3000);
  expect(rows()[0].stack).toMatch(/^x+…x+reason$/);
});

it('拒绝其他网站、格式不对和过大的请求', async () => {
  const { send, rows } = setup();
  const report = JSON.stringify({ source: 'load', message: 'failed' });
  expect(await send(report, 'https://example.com')).toBe(403);
  expect(await send('null')).toBe(400);
  expect(await send('{')).toBe(400);
  expect(await send(JSON.stringify({ source: 'load', message: 'x'.repeat(70_000) }))).toBe(413);
  expect(rows()).toEqual([]);
});
