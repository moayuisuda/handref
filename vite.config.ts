import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { apk } from './desktop/version.ts';
import { languages, LOCALES } from './src/i18n/locales.ts';
import { trackingAssets } from './scripts/trackingAssets.ts';
import type { Plugin } from 'vite';
import { configDefaults, defineConfig } from 'vitest/config';

/** public/ 下各文件的字节数和内容哈希（键为站点内路径，如 models/hand-right.glb） */
function listPublicFiles(dir: string): Record<string, { size: number; hash: string }> {
  const files = readdirSync(dir, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
  return Object.fromEntries(
    files.map((entry) => {
      const path = join(entry.parentPath, entry.name);
      const bytes = readFileSync(path);
      const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 8);
      return [relative(dir, path).split(sep).join('/'), { size: bytes.length, hash }];
    }),
  );
}

/**
 * 把 public/ 的文件清单写进代码，下载地址和进度据此计算：服务器压缩传输时响应里没有原始大小。
 * 清单在读配置时生成，开发时 public/ 有变动就重启服务，否则新加的模型会被当成不存在。
 */
function publicFiles(): Plugin {
  return {
    name: 'public-files',
    config: () => ({ define: { __PUBLIC_FILES__: JSON.stringify(listPublicFiles('public')) } }),
    configureServer(server) {
      const inside = server.config.publicDir + '/';
      server.watcher.on('all', (event, path) => {
        if (['add', 'change', 'unlink'].includes(event) && path.split(sep).join('/').startsWith(inside)) void server.restart();
      });
    },
  };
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

/** 网站、桌面和安卓应用同时发布，版本号只写在 desktop/Cargo.toml。 */
const version = /^version = "(.+)"/m.exec(readFileSync('desktop/Cargo.toml', 'utf8'))![1];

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

/**
 * 把版本号写进页面。首页启动脚本报错时要用。说明页的安卓下载地址也带版本号：
 * 若各版共用一个地址，代理续传时不核对文件是否换过，
 * 发布前没下完的旧包会接上新包的内容，安装时报没有签名。
 */
function versionedPages(): Plugin {
  return { name: 'versioned-pages', transformIndexHtml: (html) => html.replace('%APK_URL%', apk(version)).replace('%APP_VERSION%', version) };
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
  define: { __APP_VERSION__: JSON.stringify(version) },
  worker: { plugins: () => [compactWgsl()] },
  // 神经优化器的权重，内嵌在布料 Worker 里
  assetsInclude: ['**/*.f16.bin'],
  plugins: [publicFiles(), trackingAssets(), pageLanguage(), versionedPages(), assetHeaders()],
  // 构建的页面：工具与说明页（bench 等开发工具页不参与构建）
  build: {
    sourcemap: false,
    // 手部不需要 WebGPU，旧手机也能用，语法按它们的内核转换
    target: ['chrome80', 'safari15'],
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
  // 只用来兜住卡死。布料测试单项最长约 1 分钟，各文件并行、显卡满载时再慢一倍；统一在这里定，测试里不另写
  test: {
    environment: 'node',
    exclude: [...configDefaults.exclude, '.claude/**'],
    testTimeout: 240_000,
  },
});
