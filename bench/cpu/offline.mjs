import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { deserialize } from 'node:v8';
import { gzipSync } from 'node:zlib';
import { transformWithOxc } from 'vite';
import { offline } from './replay.ts';

const snapshots = deserialize(readFileSync('node_modules/samples.bin'));
const wasm = new Uint8Array(readFileSync('node_modules/solver.wasm')).buffer;
const json = JSON.stringify({ wasm, snapshots }, (_, value) =>
  value instanceof ArrayBuffer ? Buffer.from(value).toString('base64') : value);
const payload = gzipSync(json).toString('base64');

// 打包前先从压缩数据独立重放，确保 CPU 端不依赖 WebGPU 或现场求解器。
await offline(payload, console.log);
const { code } = await transformWithOxc(readFileSync('replay.ts', 'utf8'), 'replay.ts');
const page = readFileSync('template.html', 'utf8')
  .replace('/* REPLAY */', () => code)
  .replace('/* SAMPLES */', () => JSON.stringify(payload));
mkdirSync('dist', { recursive: true });
writeFileSync('dist/HandRef-CPU.html', page);
