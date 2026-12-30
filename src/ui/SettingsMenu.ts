import { DETAIL } from '../garment/garments';
import { languages, LOCALES, tr } from '../i18n';
import { alterGarment, BACKGROUNDS, type AppState, type Store } from '../state';
import { button, h, row, segmented, swatches } from './controls';

/**
 * 右上角的设置：与正在画什么无关、调一次就不常动的选项。
 * 点外面或按 Esc 关闭；不遮画面，改背景、精度时能直接看到效果。
 * 不用浏览器自带的 popover：旧浏览器不认识它，浮层会一直摊开、关不掉
 */
export function settingsMenu(store: Store<AppState>): HTMLElement[] {
  const locales = segmented(
    store,
    LOCALES.map((locale) => ({ value: locale, label: languages[locale].name })),
    { get: (s) => s.locale, set: (s, locale) => (s.locale = locale) },
  );
  LOCALES.forEach((locale, i) => locales.children[i].setAttribute('lang', languages[locale].tag));
  const detail = segmented(
    store,
    [{ value: DETAIL.fast, label: tr((m) => m.settings.fast) }, { value: DETAIL.fine, label: tr((m) => m.settings.fine) }],
    { get: (s) => s.garment.detail, set: (s, v) => alterGarment(s, (garment) => (garment.detail = v)) },
  );
  const menu = h('div', { id: 'settings', class: 'settings', hidden: '' }, h('div', { class: 'section-body' },
    row(store, tr((m) => m.settings.language), locales),
    row(store, tr((m) => m.settings.background), swatches(store, BACKGROUNDS, { get: (s) => s.view.background, set: (s, v) => (s.view.background = v) })),
    row(store, tr((m) => m.settings.detail), detail, tr((m) => m.settings.detailHelp)),
  ));
  const toggle = (on: boolean) => {
    menu.hidden = !on;
    open.setAttribute('aria-expanded', String(on));
  };
  const open = button(store, { icon: 'settings', label: tr((m) => m.settings.title) }, () => toggle(menu.hasAttribute('hidden')), 'tool');
  open.setAttribute('aria-controls', menu.id);
  toggle(false);
  // 按在开关上时不算点外面，否则先关上、紧接着的点击又打开。捕获阶段监听：画布上的拖拽会拦下事件
  document.addEventListener('pointerdown', (e) => {
    const target = e.target as Node;
    if (!menu.contains(target) && !open.contains(target)) toggle(false);
  }, true);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') toggle(false);
  });
  return [open, menu];
}
