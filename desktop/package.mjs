import { run } from '@tauri-apps/cli';
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const arch = process.argv[2] ?? process.arch;
const mac = process.platform === 'darwin';
if (!(mac && ['arm64', 'x64'].includes(arch)) && !(process.platform === 'win32' && arch === 'x64')) {
  throw Error('Build on macOS (arm64 or x64) or Windows (x64).');
}

// Use the package's Cargo version for both the native bundle and GitHub assets.
const { packages: [pkg] } = JSON.parse(execFileSync('cargo', ['metadata', '--format-version', '1', '--no-deps', '--locked']));
// MSVC links WebView2Loader statically so the Windows download stays a single executable.
const macTargets = { arm64: 'aarch64-apple-darwin', x64: 'x86_64-apple-darwin' };
const target = mac ? (arch === process.arch ? '' : macTargets[arch]) : 'x86_64-pc-windows-msvc';
const flags = mac ? ['--bundles', 'dmg'] : ['--no-bundle'];
if (target) flags.push('--target', target);
await run(['build', '--ci', ...flags, '--', '--locked']);
const release = join('target', target, 'release');
const source = mac ? join('bundle', 'dmg', `HandRef_${pkg.version}_${arch === 'arm64' ? 'aarch64' : 'x64'}.dmg`) : 'handref.exe';
const file = `HandRef-${pkg.version}-${mac ? 'mac' : 'win'}-${arch}.${mac ? 'dmg' : 'exe'}`;
mkdirSync('out', { recursive: true });
copyFileSync(join(release, source), join('out', file));
console.log('Packaged', file);
