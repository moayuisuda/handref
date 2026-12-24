import { readFile, readdir } from 'node:fs/promises';
import { extname, join, sep } from 'node:path';

// A stable, reserved origin keeps IndexedDB across upgrades. Electron intercepts
// HTTPS in this session before any DNS lookup, including requests from workers.
export const origin = 'https://handref.invalid';

const types = new Map(Object.entries({
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.glb': 'model/gltf-binary',
  '.gzip': 'application/gzip',
  '.txt': 'text/plain; charset=utf-8',
}));

const policy = [
  "default-src 'self'",
  "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob:",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' blob: data:",
  "connect-src 'self' blob: data:",
  "worker-src 'self' blob:",
  "object-src 'none'",
  "frame-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
].join('; ');

export async function serveSite(root) {
  // Only generated paths can resolve to a file. Never join request input to a filesystem path.
  const files = new Map();
  for (const name of await readdir(root, { recursive: true })) {
    const mime = types.get(extname(name));
    if (!mime) continue;
    const path = '/' + name.split(sep).join('/');
    files.set(path.replace(/\/index\.html$/, '/'), { path: join(root, name), mime });
  }
  return async (request) => {
    const url = new URL(request.url);
    if (url.origin !== origin || request.method !== 'GET') return Response.error();
    const file = files.get(url.pathname);
    if (!file) return new Response(null, { status: 404 });
    return new Response(await readFile(file.path), {
      headers: {
        'Content-Type': file.mime,
        'Content-Security-Policy': policy,
        'X-Content-Type-Options': 'nosniff',
        'Cache-Control': 'no-store',
      },
    });
  };
}
