import { DETAIL } from '../garment/garments';
import { languages, LOCALES, tr } from '../i18n';
import { alterGarment, BACKGROUNDS, clothDetail, type AppState, type Store } from '../state';
import { button, h, row, segmented, swatches } from './controls';

/**
 * 右上角的设置：与正在画什么无关、调一次就不常动的选项。
 * 用浏览器自带的浮层，点外面或按 Esc 关闭；不遮画面，改背景、精度时能直接看到效果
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
    { get: (s) => clothDetail(s.garment), set: (s, v) => alterGarment(s, (garment) => (garment.chosenDetail = v)) },
  );
  // 排版放在里层：display 写在浮层上会盖过浏览器对收起状态的隐藏
  const menu = h('div', { id: 'settings', class: 'settings', popover: 'auto' }, h('div', { class: 'section-body' },
    row(store, tr((m) => m.settings.language), locales),
    row(store, tr((m) => m.settings.background), swatches(store, BACKGROUNDS, { get: (s) => s.view.background, set: (s, v) => (s.view.background = v) })),
    row(store, tr((m) => m.settings.detail), detail, tr((m) => m.settings.detailHelp)),
  ));
  // 开关交给浏览器（popovertarget）：自己在点击时开关，会和点外面关闭撞在一起，关了又开
  const open = button(store, { icon: 'settings', label: tr((m) => m.settings.title) }, () => {}, 'tool');
  open.setAttribute('popovertarget', menu.id);
  return [open, menu];
}
