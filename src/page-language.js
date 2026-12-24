// 各语言入口由 Vite 按文案表生成。语言选择只跟随当前链接，公告页不注入脚本。
(() => {
  const url = new URL(location.href);
  const links = [...document.querySelectorAll('link[rel="alternate"][hreflang]')];
  const find = (locale) => links.find((link) => link.hreflang.split('-')[0] === locale);
  const preferred = navigator.language.split('-')[0].toLowerCase();
  const target = find(url.searchParams.get('lang')) ?? find(preferred) ?? find('en');

  document.documentElement.lang = target.hreflang;
  // 只替换关于页的路径，原有参数、锚点及本地预览域名保持不变。
  const path = new URL(target.href).pathname;
  if (url.pathname !== path) {
    url.pathname = path;
    location.replace(url);
  }
})();
