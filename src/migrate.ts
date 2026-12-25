import { rewriteCloths } from './garment/clothArchive';
import { rewriteSettings } from './settings';

/**
 * 打开网页时统一把用户浏览器里的旧数据（设置、布形存档）转成当前格式，之后其余代码只认当前格式。
 * 以后存储的内容变了格式，在这里转换；转换过的数据再跑一遍不变。
 */

/** 袖长原来只有两档，换成手臂上的位置：短袖到上臂的四分之三。大衣、羽绒服不可调，一律最长 */
const OLD_SLEEVES: Record<string, number> = { short: 0.75, long: 2 };

/** 返回是否有改动 */
function sleevePosition(target: { sleeve: number }, adjustable = true): boolean {
  if (typeof target.sleeve === 'number') return false;
  target.sleeve = OLD_SLEEVES[adjustable ? target.sleeve : 'long'];
  return true;
}

/**
 * 在读取任何本地数据之前调用，不必等它完成：设置在返回前已同步转好；布形的写事务最先创建，
 * IndexedDB 会让之后的读取排在它后面。入口若用顶层 await 等待，打包会把摄像头识别库并进首页的静态依赖。
 */
export async function migrateStoredData(): Promise<void> {
  const results = await Promise.allSettled([
    rewriteSettings(({ garment }) => sleevePosition(garment)),
    rewriteCloths(({ options }) => sleevePosition(options, options.kind === 'shirt')),
  ]);
  // 浏览器禁用站点存储或记录损坏时，仍允许打开工具
  for (const r of results) if (r.status === 'rejected') console.warn('无法迁移 HandRef 本地数据', r.reason);
}
