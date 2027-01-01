import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { gunzipSync } from 'node:zlib';
import { build } from 'vite';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import { downloadMediaPipe } from '../src/tracking/mediapipeFiles';

let files, bundle, chunks;
beforeAll(async () => {
  const { output } = await build({ build: { write: false }, logLevel: 'error' });
  chunks = output.filter(f => f.type === 'chunk');
  bundle = chunks.map(f => f.code).join('\n');
  files = new Map(output.map(file => ['/' + file.fileName, Buffer.from(file.type === 'chunk' ? file.code : file.source)]));
});

// 安装包的链接（关于页、安卓的更新提示）走代理，国内才下得动。它要用户点了才访问，网站本身加载不依赖它
const APK_PROXY = /https:\/\/xget-5sd\.pages\.dev\/gh\//g;

it('整站构建可独立加载模型、运行库、布料 Worker 与字体，摄像头运行库和安装包一致', async () => {
  // 其他版本的脚本 URL 不得匹配本版本的一年缓存规则。
  const rules = files.get('/_headers').toString().trim().split('\n\n');
  const paths = rules.filter(rule => rule.includes('Cache-Control:')).map(rule => rule.split('\n')[0]);
  expect(paths.sort()).toEqual([...files.keys()].filter(path => path.startsWith('/assets/')).sort());
  for (const pattern of ['/assets/*', '/models/*']) {
    const rule = rules.find(rule => rule.startsWith(pattern + '\n'));
    expect(rule).toContain('! Access-Control-Allow-Origin');
    expect(rule).toContain('Cross-Origin-Resource-Policy: same-origin');
    expect(rule).not.toContain('Cache-Control:');
  }
  const html = files.get('/index.html').toString();
  const entry = files.get(html.match(/<script type="module"[^>]*src="([^"]+)"/)[1]).toString();
  expect(html).not.toContain('importmap');
  for (const [, url] of html.matchAll(/(?:modulepreload|stylesheet)"[^>]*href="([^"]+)"/g)) {
    expect(files.has(url)).toBe(true);
  }
  const worker = entry.match(/\/assets\/cloth\.worker-[\w-]+\.js/)[0];
  expect(files.has(worker)).toBe(true);
  for (const [name, bytes] of files) {
    if (!/\.(css|js|html)$/.test(name)) continue;
    const text = bytes.toString();
    expect(text.replace(APK_PROXY, '')).not.toMatch(/\b[\w-]+\.(?:pages\.dev|netlify\.app)\b/);
    if (name.endsWith('.css')) {
      for (const [, url] of text.matchAll(/url\(([^)]+\.woff2)\)/g)) expect(files.has(url)).toBe(true);
    }
  }
  const runtime = [...files.keys()].filter(name => name.endsWith('.gzip'));
  expect(runtime).toHaveLength(3);
  for (const url of runtime) {
    const bytes = files.get(url);
    expect(bundle).toContain(url);
    expect(bundle).toContain(String(bytes.length));
    const filename = url.slice('/assets/'.length, url.lastIndexOf('-'));
    if (filename === 'hand_landmarker.task') {
      expect(bytes.equals(readFileSync('src/tracking/hand_landmarker.task.gzip'))).toBe(true);
    } else {
      expect(gunzipSync(bytes).equals(readFileSync('node_modules/@mediapipe/tasks-vision/wasm/' + filename))).toBe(true);
    }
  }
});

it('构建后的首页和关于页按浏览器语言或显式选择切换，保留域名、参数和锚点', () => {
  const pages = ['/index.html', '/about/index.html', '/en/about/index.html', '/ja/about/index.html'];
  for (const file of pages) {
    const html = files.get(file).toString();
    const links = Array.from(html.matchAll(/<link rel="alternate" hreflang="([^"]+)" href="([^"]+)"/g),
      ([, hreflang, href]) => ({ hreflang, href }));
    const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
    const about = file !== '/index.html';
    for (const [language, choice, tag, path] of [
      ['ja-JP', '', 'ja', '/ja/about/'],
      ['zh-TW', 'ja', 'ja', '/ja/about/'],
      ['ja', 'zh', 'zh-CN', '/about/'],
      ['ja-JP', 'en', 'en', '/en/about/'],
      ['ko-KR', '', 'en', '/en/about/'],
    ]) {
      const suffix = '?ref=test' + (choice ? '&lang=' + choice : '') + '#credits';
      const href = 'https://preview.example' + file.replace('index.html', '') + suffix;
      const expected = 'https://preview.example' + (about ? path : '/') + suffix;
      const document = { documentElement: {}, querySelectorAll: () => links };
      const redirects = [];
      const location = { href, replace: url => redirects.push(String(url)) };
      runInNewContext(script, { URL, location, document, navigator: { language } });
      expect(document.documentElement.lang).toBe(tag);
      expect(redirects).toEqual(href === expected ? [] : [expected]);
    }
  }
});

it('首页静态依赖不包含摄像头识别库，开启摄像头时仍有单独的动态入口', () => {
  const html = files.get('/index.html').toString();
  const camera = chunks.find(chunk => chunk.moduleIds.some(id => id.includes('@mediapipe/tasks-vision')));
  expect(camera).toBeDefined();
  expect(html).not.toContain(camera.fileName);
  expect(chunks.some(chunk => chunk.imports.includes(camera.fileName))).toBe(false);
  expect(chunks.some(chunk => chunk.dynamicImports.includes(camera.fileName))).toBe(true);
});

it('首页入口失败无需主程序即可重试，入口成功后停止监听和慢网计时', () => {
  const html = files.get('/index.html').toString();
  const guard = html.match(/<script data-startup>([\s\S]*?)<\/script>/)[1];
  expect(html.indexOf(guard)).toBeLessThan(html.indexOf('<script type="module"'));
  const events = new Map();
  let timer, button, failed, reloads = 0;
  const sendBeacon = vi.fn();
  const window = {
    addEventListener: (key, callback) => events.set(key, callback),
    removeEventListener: (key) => events.delete(key),
  };
  const document = {
    readyState: 'interactive', documentElement: { lang: 'zh-CN' },
    createElement: () => ({}),
    getElementById: id => id === 'boot' && ({
      parentElement: { classList: { toggle: (_, on) => { failed = on; } } },
      appendChild: (control) => { button = control; },
    }),
  };
  runInNewContext(guard, {
    window, document, navigator: { sendBeacon, onLine: true }, location: { origin: 'https://handref.top', reload: () => reloads++ },
    performance: { getEntriesByName: () => [{ responseStatus: 404 }] },
    setTimeout: callback => (timer = callback), clearTimeout: () => { timer = null; },
  });
  timer();
  expect(failed).toBe(false);
  // 插件往页面里注入的脚本出错，页面照常等待
  events.get('error')({ target: window, message: 'Script error.', filename: 'https://handref.top/', lineno: 1 });
  expect(failed).toBe(false);
  expect(sendBeacon).not.toHaveBeenCalled();
  events.get('error')({ target: { src: '/assets/index.js', matches: selector => selector.includes('script[type="module"]') } });
  expect(failed).toBe(true);
  const [endpoint, report] = sendBeacon.mock.calls[0];
  expect(bundle).toContain(endpoint); // 与主程序上报到同一个地址
  expect(JSON.parse(report)).toEqual({ source: 'startup', message: 'Failed to load /assets/index.js (status 404)', version: expect.stringMatching(/^\d+\.\d+\.\d+$/) });
  expect(button.textContent).toBe('重新加载');
  button.onclick();
  expect(reloads).toBe(1);
  events.get('handref:ready')();
  expect(events.has('error')).toBe(false);
  expect(timer).toBeNull();
});

afterEach(() => vi.unstubAllGlobals());

// 用实际构建的三个压缩文件重放命中、损坏与修复过程，只有浏览器存储和网络由测试控制。
function cameraCache() {
  const entries = new Map([...files].filter(([path]) => path.endsWith('.gzip')));
  const url = [...entries.keys()].find(path => path.includes('hand_landmarker'));
  const original = entries.get(url);
  const corrupt = Buffer.from(original);
  corrupt[corrupt.length - 8] ^= 1; // 仅破坏 gzip 校验和，保持文件长度不变
  const cache = {
    match: async path => entries.has(path) ? new Response(entries.get(path)) : undefined,
    put: vi.fn(async (path, response) => entries.set(path, Buffer.from(await response.arrayBuffer()))),
    delete: vi.fn(async path => entries.delete(path)),
    keys: async () => [...entries.keys()].map(path => new Request(new URL(path, location.href))),
  };
  const fetch = vi.fn(async path => new Response(files.get(path)));
  vi.stubGlobal('location', new URL('https://handref.test/'));
  vi.stubGlobal('caches', { open: async () => cache });
  vi.stubGlobal('fetch', fetch);
  return { entries, cache, fetch, url, original, corrupt };
}

it.each(['截断', '校验和错误'])('摄像头缓存%s时只重取坏文件，修复后再次加载无需联网', async fault => {
  const { entries, cache, fetch, url, original, corrupt } = cameraCache();
  entries.set(url, fault === '截断' ? original.subarray(1) : corrupt);
  for (let pass = 0; pass < 2; pass++) {
    const progress = [];
    const runtime = await downloadMediaPipe(value => progress.push(value));
    try {
      expect(Buffer.from(runtime.model).equals(gunzipSync(original))).toBe(true);
      expect(progress.at(-1)).toBe(1);
      expect(progress.every((value, i) => value <= 1 && (!i || value >= progress[i - 1]))).toBe(true);
    } finally {
      runtime.release();
    }
  }
  expect(fetch).toHaveBeenCalledExactlyOnceWith(url, expect.objectContaining({ cache: 'reload' }));
  expect(cache.delete).toHaveBeenCalledExactlyOnceWith(url);
  expect(cache.put).toHaveBeenCalledOnce();
  expect(entries.get(url).equals(original)).toBe(true);
});

it('缓存与重取的文件都损坏时，重试后报错，不写入损坏内容', async () => {
  const { entries, cache, fetch, url, corrupt } = cameraCache();
  entries.set(url, corrupt);
  fetch.mockImplementation(async () => new Response(corrupt));
  await expect(downloadMediaPipe(() => {})).rejects.toThrow();
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([url, url, url]);
  expect(entries.has(url)).toBe(false);
  expect(cache.put).not.toHaveBeenCalled();
  expect(entries.size).toBe(2);
});
