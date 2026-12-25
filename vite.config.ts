import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { languages, LOCALES } from './src/i18n/locales.ts';
import { trackingAssets } from './scripts/trackingAssets.ts';
import type { Plugin } from 'vite';
import { configDefaults, defineConfig } from 'vitest/config';

/**
 * public/ 下各文件的字节数（键为站点内路径，如 models/hand-right.glb）。
 * 下载进度据此计算：服务器压缩传输时响应里没有原始大小。
 */
function publicFileSizes(dir = 'public'): Record<string, number> {
  const files = readdirSync(dir, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
  return Object.fromEntries(
    files.map((entry) => {
      const path = join(entry.parentPath, entry.name);
      return [relative(dir, path).split(sep).join('/'), statSync(path).size];
    }),
  );
}

/** WGSL 以字符串嵌在布料 Worker 中，JS 压缩器不会处理其中的注释。 */
function compactWgsl(): Plugin {
  return {
    name: 'compact-wgsl',
    apply: 'build',
    enforce: 'pre',
    load(id) {
      if (!id.endsWith('.wgsl?raw')) return;
      const source = readFileSync(id.split('?')[0], 'utf8');
      // 保留词元之间的分隔，也让拼接的两个着色器片段保持分隔。
      const code = source.replace(/\/\/[^\r\n]*|\/\*[\s\S]*?\*\//g, ' ').replace(/\s+/g, ' ');
      return 'export default ' + JSON.stringify(code);
    },
  };
}

const localizedPages = ['index.html', ...LOCALES.map((id) => languages[id].about.slice(1) + 'index.html')];

function pageLanguage(): Plugin {
  return {
    name: 'page-language',
    transformIndexHtml(_, { filename }) {
      const page = relative(process.cwd(), filename).split(sep).join('/');
      if (!localizedPages.includes(page)) return;
      const links = LOCALES.map((id) => ({
        tag: 'link',
        attrs: { rel: 'alternate', hreflang: languages[id].tag, href: 'https://handref.top' + (page === 'index.html' ? '/?lang=' + id : languages[id].about) },
        injectTo: 'head' as const,
      }));
      return [...links, { tag: 'script', injectTo: 'head', children: readFileSync('src/page-language.js', 'utf8') }];
    },
  };
}

// Pages 按请求路径应用缓存规则。只给本次构建实际生成的静态资源长缓存，
// 避免部署交替期间，旧版本把新版本尚不存在的脚本缓存为错误页面。
function assetHeaders(): Plugin {
  return {
    name: 'asset-headers',
    apply: 'build',
    enforce: 'post',
    generateBundle(_, bundle) {
      // Pages defaults to wildcard CORS. Block cross-origin reads and no-cors
      // embeds without tying the build to a production or preview hostname.
      const sameOrigin = ['/assets/*', '/models/*'].map(path =>
        `${path}\n  ! Access-Control-Allow-Origin\n  Cross-Origin-Resource-Policy: same-origin\n`);
      const cache = Object.keys(bundle)
        .filter((path) => path.startsWith('assets/'))
        .sort()
        .map((path) => `/${path}\n  Cache-Control: public, max-age=31536000, immutable\n`);
      this.emitFile({ type: 'asset', fileName: '_headers', source: [...sameOrigin, ...cache].join('\n') });
    },
  };
}

export default defineConfig({
  worker: { plugins: () => [compactWgsl()] },
  plugins: [trackingAssets(), pageLanguage(), assetHeaders()],
  define: { __PUBLIC_FILE_SIZES__: JSON.stringify(publicFileSizes()) },
  // 构建的页面：工具与说明页（bench 等开发工具页不参与构建）
  build: {
    sourcemap: false,
    rolldownOptions: {
      input: localizedPages,
      output: {
        codeSplitting: {
          groups: [
            { name: 'three', test: /node_modules\/three\// },
            { name: 'mediapipe', test: /node_modules\/@mediapipe\// },
          ],
        },
      },
    },
  },
  // 噪声测试与真实录制的双手测试要连续求解数百次，单项约 5~15 秒（随机器负载），超过 vitest 默认的 5 秒
  test: {
    environment: 'node',
    exclude: [...configDefaults.exclude, '.claude/**'],
    testTimeout: 30_000,
  },
});
