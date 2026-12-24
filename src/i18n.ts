import { en } from './i18n/en';
import { ja } from './i18n/ja';
import { languages, LOCALES, type Locale } from './i18n/locales';
import { zh } from './i18n/zh';

/**
 * 界面文案（国际化）。中文是文案的结构来源（Messages 由它推出），其他语言按同一结构给出，缺一条即类型错误；
 * 手型、光照预设按 id 取名的表由测试检查覆盖了全部 id。
 * 当前语言在应用状态里（AppState.locale），界面文字随状态更新，切换语言不重建界面、不丢失手型与设置。
 */
export type Messages = typeof zh;
export const MESSAGES: Readonly<Record<Locale, Messages>> = { zh, en, ja };
export { LOCALES, languages, type Locale };

/** 状态中的文字：按当前语言从文案中取，供界面控件随语言更新 */
export const tr =
  (pick: (m: Messages) => string) =>
  (s: { readonly locale: Locale }): string =>
    pick(MESSAGES[s.locale]);

/** 页面入口已按浏览器首选语言或显式 lang 参数设置文档语言。 */
export function initialLocale(): Locale {
  const lang = document.documentElement.lang;
  return LOCALES.find((locale) => languages[locale].tag === lang)!;
}

export function applyLocale(locale: Locale): void {
  document.documentElement.lang = languages[locale].tag;
  document.title = MESSAGES[locale].app.title;
}

/** 按显示时的界面语言生成的文字：保存它而不是生成好的字符串，切换语言时可重新生成 */
export type LocalizedText = (m: Messages) => string;

/** 文字按显示时的语言生成的错误（下载失败等会显示给用户的错误） */
export class LocalizedError extends Error {
  constructor(readonly text: LocalizedText) {
    super(text(MESSAGES.en));
  }
}

/** 错误显示给用户的文字：本地化的错误按当前语言，其余（浏览器、第三方库的错误）用原文 */
export const errorText = (error: Error, m: Messages): string => (error instanceof LocalizedError ? error.text(m) : error.message);
