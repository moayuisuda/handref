import type { AppState, Store } from '../state';
import { h, watch } from './controls';

/** 画面中央的大号倒计时数字，倒数时才显示；每秒重新触发一次缩放动画 */
export function createCountdown(store: Store<AppState>): HTMLElement {
  const el = h('div', { class: 'countdown' });
  watch(store, (s) => {
    const { countdown } = s.tracking;
    el.hidden = countdown === null;
    if (countdown === null || el.textContent === String(countdown)) return;
    el.textContent = String(countdown);
    el.classList.remove('tick');
    void el.offsetWidth; // 强制重排以重新播放动画
    el.classList.add('tick');
  });
  return el;
}
