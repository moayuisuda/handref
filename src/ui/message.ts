import { h } from './controls';

/** 画面上方的短消息，几秒后自己消失，不打断画画 */
export function showMessage(...content: (Node | string)[]): void {
  const message = h('div', { class: 'message', role: 'status' }, ...content);
  document.querySelector('#viewport')!.append(message);
  setTimeout(() => message.remove(), 6000);
}
