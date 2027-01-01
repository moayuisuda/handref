// Cloudflare Pages Function：接收 src/core/errorReport.ts 与首页启动脚本发来的错误，写入 D1。

/** 只收正式站和安装包的错误，并据此区分来自哪个应用。本地开发和预览站的来源不在其中。 */
const APPS = new Map([
  ['https://handref.top', 'web'],
  ['tauri://localhost', 'desktop'], // macOS
  ['https://tauri.localhost', 'desktop'], // Windows，见 tauri.conf.json 的 useHttpsScheme
  ['https://localhost', 'android'],
]);

/** 接收的字段与各自保留的长度。接口是公开的，长度只能在这里限制。 */
const FIELDS = { source: 40, message: 1000, version: 20, scene: 40, system: 100, webgpu: 500, webgl: 200, stack: 3000 };
/** 太长时留下开头和结尾：显卡驱动的编译错误，真正的原因常在最后 */
const clip = (text, length) => {
  const head = Math.floor(length / 3);
  return text.length > length ? `${text.slice(0, head)}…${text.slice(head + 1 - length)}` : text;
};
const BROWSER_LENGTH = 400;
const BODY_LENGTH = 64 * 1024;

const columns = ['id', 'app', 'browser', ...Object.keys(FIELDS)];
const UPSERT = `INSERT INTO errors (${columns}) VALUES (${columns.map(() => '?')})
  ON CONFLICT (id) DO UPDATE SET count = count + 1, last_seen = CURRENT_TIMESTAMP`;

const reply = (status) => new Response(null, { status });

function parse(body) {
  try {
    const report = JSON.parse(body);
    return report?.source && report.message ? report : null;
  } catch {
    return null;
  }
}

export async function onRequestPost({ request, env }) {
  const app = APPS.get(request.headers.get('Origin'));
  if (!app) return reply(403);
  if (Number(request.headers.get('Content-Length')) > BODY_LENGTH) return reply(413);
  const report = parse(await request.text());
  if (!report) return reply(400);

  const browser = (request.headers.get('User-Agent') ?? '').slice(0, BROWSER_LENGTH);
  const fields = Object.entries(FIELDS).map(([name, length]) => clip(String(report[name] ?? ''), length));
  const values = [app, browser, ...fields];
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(JSON.stringify(values)));
  const id = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
  await env.ERRORS.prepare(UPSERT).bind(id, ...values).run();
  return reply(204);
}
