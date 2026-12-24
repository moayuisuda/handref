import { MESSAGES, tr } from '../i18n';
import { shownHalf, type AppState, type Store } from '../state';
import { button, h, showWhen, text } from './controls';

/** 诊断只在用户点复制时生成，不上传，不包含页面地址和姿势数据。 */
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
  const advice = showWhen(store, h('p', {}, text(store, tr((m) => m.garment.browserAdvice))),
    (s) => s.garment.failure?.reason !== 'worker');
  const actions = h('div', { class: 'notice-actions' }, button(store, tr((m) => m.garment.retry), retry, 'primary'), copy);
  const notice = h('div', { class: 'viewport-notice' }, h('div', { role: 'alert' }, reason, advice), actions, copied, manual);
  return showWhen(store, notice, (s) => shownHalf(s) !== null && !!s.garment.failure);
}
