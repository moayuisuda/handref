import { createHash } from 'node:crypto';
import { readFile, readdir } from 'node:fs/promises';
import { join, relative, resolve, sep } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

// Cloudflare 规则和发布校验共用公开路径，避免公告和关于页的资源被重定向。
const notice = 'https://handref.top/notice/';
const allowedRegions = ['CN', 'HK', 'MO', 'TW', 'VN', 'JP', 'KR', 'SG', 'RU'];
const publicPages = ['/notice/', '/about/', '/en/about/', '/ja/about/'];
const publicPaths = new Set([
  ...publicPages.flatMap(path => [path.slice(0, -1), path]),
  '/favicon.png', '/apple-touch-icon.png',
]);
const publicAssets = [['/assets/about-', '.css'], ['/assets/geist-', '.woff2']];
const isPublic = path => publicPaths.has(path) ||
  publicAssets.some(([prefix, suffix]) => path.startsWith(prefix) && path.endsWith(suffix));

if (process.argv[2] === '--print-redirect') {
  const set = values => `{${Array.from(values, value => JSON.stringify(value)).join(' ')}}`;
  const path = 'http.request.uri.path';
  const exceptions = [
    `${path} in ${set(publicPaths)}`,
    ...publicAssets.map(([prefix, suffix]) =>
      `(starts_with(${path}, "${prefix}") and ends_with(${path}, "${suffix}"))`),
  ];
  console.log(`(http.host in {"handref.top" "www.handref.top"} and not (ip.src.country in ${set(allowedRegions)}) and not (${exceptions.join(' or ')}))`);
  process.exit(0);
}

const origin = new URL(process.argv[2]).origin;
const root = resolve(import.meta.dirname, '../dist');
const files = (await readdir(root, { recursive: true, withFileTypes: true }))
  .filter(entry => entry.isFile())
  .map(entry => relative(root, join(entry.parentPath, entry.name)).split(sep).join('/'))
  .filter(path => !['_headers', '_redirects'].includes(path));
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

// Pages 独立部署始终核验全部文件。正式域名按访问地核验整站或公告及每条跳转。
const restricted = origin === new URL(notice).origin &&
  (await fetch(origin, { method: 'HEAD', redirect: 'manual', signal: AbortSignal.timeout(30000) })).status === 302;

async function check(path, expected, mime, status, withOrigin) {
  // 部署完成后各边缘节点更新有时间差。始终以本次产物的哈希为准。
  for (let attempt = 0; ; attempt++) {
    try {
      const res = await fetch(new URL(path, origin), {
        headers: withOrigin ? { Origin: origin } : {},
        redirect: 'manual',
        signal: AbortSignal.timeout(30000),
      });
      if (restricted && !isPublic(path)) {
        if (res.status !== 302 || res.headers.get('location') !== notice) {
          throw new Error(`Expected 302 to ${notice}, got ${res.status} ${res.headers.get('location')}`);
        }
        return;
      }
      if (res.status !== status) throw new Error(`HTTP ${res.status}, expected ${status}`);
      if (status === 404 && /immutable|max-age=[1-9]/i.test(res.headers.get('cache-control') ?? '')) {
        throw new Error('Missing asset has a persistent cache policy');
      }
      const type = res.headers.get('content-type') || '';
      if (mime && !type.includes(mime)) throw new Error(`Content-Type: ${type}`);
      if (sha256(new Uint8Array(await res.arrayBuffer())) !== expected) throw new Error('SHA-256 mismatch');
      return;
    } catch (error) {
      if (attempt === 4) throw new Error(`${origin}${path} (Origin: ${withOrigin ? origin : 'none'}): ${error.message}`);
      await delay(2000 * 2 ** attempt);
    }
  }
}

for (const file of ['index.html', '404.html', ...publicPages.map(path => path.slice(1) + 'index.html'), 'favicon.png']) {
  if (!files.includes(file)) throw new Error(`dist/${file} missing`);
}
for (let i = 0; i < files.length; i += 6) {
  await Promise.all(files.slice(i, i + 6).map(async file => {
    // Pages 会把 /404.html 重定向到 /404。用一个不存在的脚本验证真实的缺失响应。
    const missing = file === '404.html';
    const path = missing ? '/assets/missing-' + crypto.randomUUID() + '.js' : ('/' + file).replace(/\/index\.html$/, '/');
    const mime = file.endsWith('.html') ? 'text/html' : path.endsWith('.js') ? 'javascript' : path.endsWith('.css') ? 'text/css' : null;
    const expected = sha256(await readFile(join(root, file)));
    // 同一脚本带 Origin 和不带 Origin 可能命中不同的边缘缓存。
    const variants = path.endsWith('.js') ? [false, true] : [false];
    await Promise.all(variants.map(withOrigin => check(path, expected, mime, missing ? 404 : 200, withOrigin)));
  }));
}
console.log(restricted
  ? `${origin} 已核对公告、各语言关于页、相关资源和受限路径跳转`
  : `${origin} 已核对 ${files.length} 个文件`);
