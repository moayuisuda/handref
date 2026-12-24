// 工具界面和 Vite 静态页面共用语言标识、原生名称及关于页路径。
export const languages = {
  zh: { tag: 'zh-CN', name: '中文', about: '/about/' },
  en: { tag: 'en', name: 'English', about: '/en/about/' },
  ja: { tag: 'ja', name: '日本語', about: '/ja/about/' },
} as const;

export type Locale = keyof typeof languages;
export const LOCALES = Object.keys(languages) as Locale[];
