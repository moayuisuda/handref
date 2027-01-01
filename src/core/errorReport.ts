/** 错误日志的接口（functions/api/errors.js）。安装包从本地文件打开，所以用完整地址。首页启动脚本也发到这里。 */
const ENDPOINT = 'https://handref.top/api/errors';

let hiddenAt = NaN;
let shownAt = NaN;
document.addEventListener('visibilitychange', () => {
  if (document.hidden) hiddenAt = performance.now();
  else shownAt = performance.now();
});

/** 页面最近有没有切到后台。系统可能在后台收回显卡 */
export function describeVisibility(): string {
  const ago = (time: number) => `${Math.round((performance.now() - time) / 1000)} s`;
  if (document.hidden) return `hidden for ${ago(hiddenAt)}`;
  return Number.isNaN(shownAt) ? 'never hidden' : `back for ${ago(shownAt)}`;
}

/** 主线程能否拿到显卡。与布料线程的报错对照，可以区分浏览器不支持、线程里不支持和显卡被禁用。 */
async function describeWebGpu(): Promise<string> {
  if (!window.isSecureContext) return 'insecure context';
  if (!navigator.gpu) return 'navigator.gpu missing';
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return 'no adapter';
    const { vendor, architecture, device, description, isFallbackAdapter } = adapter.info;
    const name = [vendor, architecture, device, description].filter(Boolean).join(' ');
    return `${name}, fallback: ${isFallbackAdapter}, storage buffers: ${adapter.limits.maxStorageBuffersPerShaderStage}`;
  } catch (error) {
    return String(error);
  }
}

/** 没有 WebGPU 时只能从 WebGL 得知显卡型号 */
function describeWebGl(): string {
  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return 'webgl2 missing';
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const renderer = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  // 浏览器限制同时存在的上下文数量，用完立即归还
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return renderer;
}

/** Chrome 的 User-Agent 隐去了真实的系统版本和机型，要另外询问。安卓能否用 WebGPU 取决于这两项。 */
async function describeSystem(): Promise<string> {
  const hints = await navigator.userAgentData?.getHighEntropyValues(['platformVersion', 'model']);
  return hints ? [hints.platform, hints.platformVersion, hints.model].filter(Boolean).join(' ') : '';
}

/**
 * 上报错误和当时的运行环境，不含姿势、存档和摄像头画面。scene 返回正在看的内容，如 full/yukata。
 * 同一个错误每次打开只报一次，反复点重试不重复计数。
 */
export function createErrorReport(scene: () => string): (source: string, error: unknown) => void {
  const reported = new Set<string>();

  async function send(source: string, message: string, stack: string) {
    const shown = scene();
    const [webgpu, system] = await Promise.all([describeWebGpu(), describeSystem()]);
    navigator.sendBeacon(ENDPOINT, JSON.stringify({
      source, message, stack, version: __APP_VERSION__, scene: shown, system, webgpu, webgl: describeWebGl(),
    }));
  }

  return (source, error) => {
    const message = String(error);
    const key = source + message;
    if (reported.has(key)) return;
    reported.add(key);
    void send(source, message, error instanceof Error ? error.stack ?? '' : '');
  };
}

/** 上报没有被处理的错误。浏览器扩展注入的脚本也会触发这些事件，与本站无关。 */
export function watchUncaughtErrors(report: (source: string, error: unknown) => void): void {
  const uncaught = (error: unknown) => {
    if (error instanceof Error && !error.stack?.includes('-extension://')) report('uncaught', error);
  };
  window.addEventListener('error', (event) => uncaught(event.error));
  window.addEventListener('unhandledrejection', (event) => uncaught(event.reason));
}
