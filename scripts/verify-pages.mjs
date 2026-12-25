import { createHash } from 'node:crypto';
import { readFile, readdir } from 'node:fs/promises';
import { join, relative, resolve, sep } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

export async function verifyPages(origin, root, acceptResponse) {
  const files = (await readdir(root, { recursive: true, withFileTypes: true }))
    .filter(entry => entry.isFile())
    .map(entry => relative(root, join(entry.parentPath, entry.name)).split(sep).join('/'))
    .filter(path => !['_headers', '_redirects'].includes(path));
  const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
  async function check(path, expected, mime, status, withOrigin) {
    // Allow propagation time while checking against the exact build.
    for (let attempt = 0; ; attempt++) {
      try {
        const res = await fetch(new URL(path, origin), {
          headers: withOrigin ? { Origin: origin } : {},
          redirect: 'manual',
          signal: AbortSignal.timeout(30000),
        });
        if (acceptResponse?.(path, res)) return;
        if (res.status !== status) throw new Error(`HTTP ${res.status}, expected ${status}`);
        if (status === 200 && (path.startsWith('/assets/') || path.startsWith('/models/'))) {
          if (res.headers.has('access-control-allow-origin') ||
              res.headers.get('cross-origin-resource-policy') !== 'same-origin') {
            throw new Error('Expected same-origin asset policy');
          }
        }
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

  for (const file of ['index.html', '404.html', 'about/index.html', 'en/about/index.html', 'ja/about/index.html', 'favicon.png', 'favicon.ico', 'apple-touch-icon.png']) {
    if (!files.includes(file)) throw new Error(`dist/${file} missing`);
  }
  for (let i = 0; i < files.length; i += 6) {
    await Promise.all(files.slice(i, i + 6).map(async file => {
      // Request a missing script to exercise the actual 404 response.
      const missing = file === '404.html';
      const path = missing ? '/assets/missing-' + crypto.randomUUID() + '.js' : ('/' + file).replace(/\/index\.html$/, '/');
      const mime = file.endsWith('.html') ? 'text/html' : path.endsWith('.js') ? 'javascript' : path.endsWith('.css') ? 'text/css' : null;
      const expected = sha256(await readFile(join(root, file)));
      // Responses with and without Origin may use different cache entries.
      const variants = path.endsWith('.js') ? [false, true] : [false];
      await Promise.all(variants.map(withOrigin => check(path, expected, mime, missing ? 404 : 200, withOrigin)));
    }));
  }
  console.log(`${origin} verified ${files.length} files`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await verifyPages(new URL(process.argv[2]).origin, resolve('dist'));
}
