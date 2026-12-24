import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PNG } from 'pngjs';

// The test-only entry calls model preparation directly. It never starts a video stream.
process.chdir('..');
const { build } = await import('vite');
await build({
  build: { outDir: 'desktop/target/test-site' },
  plugins: [{
    name: 'desktop-check',
    transformIndexHtml: {
      order: 'pre',
      handler(html, { path }) {
        if (path === '/index.html') return html.replace('</body>', '<script type="module" src="/desktop/check.js"></script></body>');
      },
    },
  }],
});
process.chdir('desktop');
const dir = mkdtempSync(join(tmpdir(), 'handref-test-'));
try {
  execFileSync('cargo', ['build', '--release', '--locked', '--features', 'custom-protocol,smoke'], {
    stdio: 'inherit',
    env: { ...process.env, TAURI_CONFIG: JSON.stringify({ build: { frontendDist: 'target/test-site' } }) },
  });
  const executable = process.platform === 'win32' ? 'handref.exe' : 'handref';
  for (const phase of ['save', 'load']) {
    const output = execFileSync(join('target', 'release', executable), {
      env: { ...process.env, HANDREF_TEST_DIR: dir, HANDREF_TEST_PHASE: phase },
      timeout: 120000, stdio: ['ignore', 'pipe', 'inherit'], encoding: 'utf8',
    });
    console.log(phase, output.trim());
    if (!/^passed$/m.test(output)) throw Error('Desktop check closed before completion');
    if (phase === 'save') {
      const { width, height, data } = PNG.sync.read(readFileSync(join(dir, 'capture.png')));
      if (!width || !height || !data.some((value, i) => i % 4 === 0 && value !== data[0])) throw Error('Empty screenshot');
    }
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
