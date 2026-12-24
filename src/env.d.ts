/** public/ 下各文件的字节数，构建时由 vite.config.ts 注入 */
declare const __PUBLIC_FILE_SIZES__: Record<string, number>;
declare const __TRACKING_FILES__: Record<'loader' | 'binary' | 'model', import('./core/download').RemoteFile>;
