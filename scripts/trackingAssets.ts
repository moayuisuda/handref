import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import type { Plugin } from 'vite';

const vision = 'node_modules/@mediapipe/tasks-vision';

// 运行库和 JS 接口取自同一个锁定的包。开发服务器和生产构建共用同一组预压缩字节。
export function trackingAssets(): Plugin {
  const files = new Map<string, Buffer>();
  function asset(name: string, bytes: Buffer) {
    const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 16);
    const url = `/assets/${name}-${hash}.gzip`;
    files.set(url, bytes);
    return { url, size: bytes.length, immutable: true, gzip: true };
  }
  const runtime = (name: string) => asset(name, gzipSync(readFileSync(`${vision}/wasm/${name}`), { level: 9 }));
  const manifest = {
    loader: runtime('vision_wasm_internal.js'),
    binary: runtime('vision_wasm_internal.wasm'),
    model: asset('hand_landmarker.task', readFileSync('src/tracking/hand_landmarker.task.gzip')),
  };
  return {
    name: 'tracking-assets',
    config: () => ({ define: { __TRACKING_FILES__: JSON.stringify(manifest) } }),
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const bytes = files.get(req.url ?? '');
        if (!bytes) return next();
        res.setHeader('Content-Type', 'application/gzip');
        res.end(bytes);
      });
    },
    generateBundle() {
      for (const [url, source] of files) this.emitFile({ type: 'asset', fileName: url.slice(1), source });
      const licenses = {
        'handref.txt': 'LICENSE',
        'handref-notice.txt': 'NOTICE',
        'mediapipe.txt': `${vision}/LICENSE`,
        'mediapipe-notice.txt': `${vision}/NOTICE`,
        'three.txt': 'node_modules/three/LICENSE',
        'geist.txt': 'node_modules/@fontsource-variable/geist/LICENSE',
        'geist-mono.txt': 'node_modules/@fontsource-variable/geist-mono/LICENSE',
        'webxr-assets.txt': 'scripts/licenses/webxr-assets.md',
        'tinynedo.txt': 'scripts/licenses/tinynedo.txt',
        'tinynedo-notice.txt': 'scripts/licenses/tinynedo-notice.txt',
      };
      for (const [name, path] of Object.entries(licenses)) {
        this.emitFile({ type: 'asset', fileName: `licenses/${name}`, source: readFileSync(path) });
      }
    },
  };
}
