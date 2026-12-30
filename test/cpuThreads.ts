import { Worker as NodeWorker } from 'node:worker_threads';
import { build, type Rollup } from 'vite';
import { vi } from 'vitest';

/** Node 里的浏览器 Worker：把入口打包成一段脚本，交给 worker_threads 运行。CPU 设备由此能像在跨源隔离的网页里一样开多个线程。用 vi.unstubAllGlobals 恢复 */
export async function enableThreads(): Promise<void> {
  const entry = new URL('../src/garment/cpu/cpuThread.worker.ts', import.meta.url).pathname;
  const built = await build({
    configFile: false, logLevel: 'silent', publicDir: false,
    build: { write: false, minify: false, lib: { entry, formats: ['cjs'] } },
  }) as Rollup.RollupOutput[];
  const { code } = built[0].output[0];
  const script = `const { parentPort } = require('node:worker_threads'); globalThis.self = {}; ${code}; parentPort.on('message', (data) => self.onmessage({ data }));`;
  class Worker {
    private readonly thread = new NodeWorker(script, { eval: true });
    constructor() { this.thread.unref(); }
    postMessage(message: unknown): void { this.thread.postMessage(message); }
    terminate(): void { void this.thread.terminate(); }
  }
  vi.stubGlobal('Worker', Worker);
  vi.stubGlobal('crossOriginIsolated', true);
}
