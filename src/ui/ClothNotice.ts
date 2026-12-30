import { MESSAGES, tr, type Messages } from '../i18n';
import { shownCategory, type AppState, type Store } from '../state';
import { button, h, showWhen, text } from './controls';
import { showMessage } from './message';

/** 微软的手机版 Edge 下载页，按浏览器的语言自动跳转 */
const EDGE_DOWNLOAD = 'https://www.microsoft.com/edge/mobile';
// 安卓应用用的是系统 WebView，换浏览器没有用
const EDGE_HELPS = /Android/i.test(navigator.userAgent) && !window.handrefFiles;

/** 用不了 WebGPU、衣服改由 CPU 计算时告诉用户为什么慢 */
export function showSoftwareNotice({ software, downloadEdge }: Messages['garment']): void {
  showMessage(software, ...(EDGE_HELPS ? [h('a', { href: EDGE_DOWNLOAD, target: '_blank', rel: 'noopener' }, downloadEdge)] : []));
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
      'HandRef',
      `${failure.reason}: ${failure.detail}`,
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
  const actions = h('div', { class: 'notice-actions' }, button(store, tr((m) => m.garment.retry), retry, 'primary'), copy);
  const notice = h('div', { class: 'viewport-notice' }, h('div', { role: 'alert' }, reason), actions, copied, manual);
  return showWhen(store, notice, (s) => shownCategory(s) !== null && !!s.garment.failure);
}
