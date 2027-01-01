/** public/ 下各文件的字节数，构建时由 vite.config.ts 注入 */
declare const __PUBLIC_FILES__: Record<string, { size: number; hash: string }>;
declare const __TRACKING_FILES__: Record<'loader' | 'binary' | 'model', import('./core/download').RemoteFile>;
/** 应用版本，构建时由 vite.config.ts 从 desktop/Cargo.toml 注入 */
declare const __APP_VERSION__: string;

/** 仅 Chromium 提供，TypeScript 的 DOM 类型未收录 */
interface Navigator {
  readonly userAgentData?: {
    readonly brands: { brand: string; version: string }[];
    getHighEntropyValues(hints: string[]): Promise<{ platform: string; platformVersion?: string; model?: string }>;
  };
}
