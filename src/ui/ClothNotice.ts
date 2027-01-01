import { usesRealGpu, webglRenderer } from '../core/webglRenderer';
import type { ClothFailure } from '../garment/clothProtocol';
import { MESSAGES, tr, type Messages } from '../i18n';
import { shownCategory, type AppState, type Store } from '../state';
import { button, h, showWhen, text } from './controls';

/** 微软的手机版 Edge 下载页，按浏览器的语言自动跳转 */
const EDGE_DOWNLOAD = 'https://www.microsoft.com/edge/mobile';

/** 这一版起，Chromium 在只有 OpenGL ES 的安卓设备上也提供 WebGPU。更新的版本仍用不了，就是显卡不行 */
const ANDROID_COMPLETE = 146;

type Advice = keyof Messages['garment']['advice'];

/** 用不了 WebGPU 时该怎么办，因设备而异。与显卡无关的错误没有建议 */
function adviceFor({ reason }: ClothFailure): Advice | null {
  if (reason === 'worker' || reason === 'insecure' || reason === 'simulation') return null;
  const { userAgent, maxTouchPoints } = navigator;
  if (/Android/.test(userAgent)) return androidAdvice();
  // iPad 默认自称 Mac，只有它带触摸屏。iOS 的浏览器都用系统的内核，换哪个都一样；
  // 26 起才有 WebGPU，能装 26 的设备显卡都支持，有了却打不开只是这一次没能启动
  if (/iPhone|iPad/.test(userAgent) || (/Macintosh/.test(userAgent) && maxTouchPoints > 1)) return reason === 'unsupported' ? 'ios' : 'reopen';
  if (!/Windows/.test(userAgent) || reason !== 'adapter') return 'browser';
  // 软件显卡不提供给 WebGPU，要先让浏览器用上真的显卡
  return usesRealGpu() ? 'driver' : 'acceleration';
}

function androidAdvice(): Advice {
  const { userAgent, userAgentData } = navigator;
  const app = !!window.handrefFiles;
  // 手机自带的浏览器常常不开放 WebGPU，显卡本身可能能用。应用用的是系统 WebView，换浏览器没有用
  if (!app && !userAgentData?.brands.some(({ brand }) => /^(Google Chrome|Microsoft Edge)$/.test(brand))) return 'edge';
  const version = Number(/Chrome\/(\d+)/.exec(userAgent)?.[1]);
  if (version >= ANDROID_COMPLETE) return 'device';
  return app ? 'webview' : 'update';
}

/** 用户可以复制诊断信息发给作者，不包含页面地址和姿势数据。错误另由 core/errorReport.ts 自动上报。 */
export function clothNotice(store: Store<AppState>, retry: () => void): HTMLElement {
  const report = h('textarea', { readonly: '', rows: '4' });
  const manual = h('label', {}, text(store, tr((m) => m.garment.manualCopy)), report);
  manual.hidden = true;
  const copied = h('span', { role: 'status' }, text(store, tr((m) => m.garment.copied)));
  copied.hidden = true;
  const copy = button(store, tr((m) => m.garment.copy), async () => {
    const { failure } = store.get().garment;
    if (!failure) return;
    copied.hidden = manual.hidden = true;
    const diagnostics = [
      failure.reason === 'worker' ? 'HandRef · Worker' : 'HandRef · WebGPU',
      `${failure.reason}: ${failure.detail}`,
      `WebGL: ${webglRenderer()}`,
      `Secure context: ${window.isSecureContext}, Navigator.gpu: ${!!navigator.gpu}`,
      navigator.userAgent,
    ].join('\n');
    try {
      await navigator.clipboard.writeText(diagnostics);
      if (failure === store.get().garment.failure) copied.hidden = false;
    } catch {
      if (failure !== store.get().garment.failure) return;
      report.value = diagnostics;
      manual.hidden = false;
      report.select();
    }
  });
  store.subscribe((s, prev) => {
    const { failure } = s.garment;
    if (s.subject !== prev.subject || failure?.reason !== prev.garment.failure?.reason || failure?.detail !== prev.garment.failure?.detail) {
      copied.hidden = manual.hidden = true;
    }
  });
  const reason = text(store, ({ garment, locale }) => garment.failure ? MESSAGES[locale].garment.unavailable[garment.failure.reason] : '');
  const advice = ({ garment: { failure } }: AppState) => failure && adviceFor(failure);
  const edge = h('a', { href: EDGE_DOWNLOAD, target: '_blank', rel: 'noopener' }, text(store, tr((m) => m.garment.downloadEdge)));
  const steps = showWhen(store, h('p', {},
    text(store, (s) => { const key = advice(s); return key ? MESSAGES[s.locale].garment.advice[key] : ''; }), ' ',
    showWhen(store, edge, (s) => advice(s) === 'edge')), (s) => !!advice(s));
  const actions = h('div', { class: 'notice-actions' }, button(store, tr((m) => m.garment.retry), retry, 'primary'), copy);
  const notice = h('div', { class: 'viewport-notice' }, h('div', { role: 'alert' }, reason, steps), actions, copied, manual);
  return showWhen(store, notice, (s) => shownCategory(s) !== null && !!s.garment.failure);
}
