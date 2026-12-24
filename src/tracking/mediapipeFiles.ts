import type { WasmFileset } from '@mediapipe/tasks-vision';
import { downloadFiles, pruneImmutableCache, type RemoteFile } from '../core/download';

export interface MediaPipeFiles {
  /** 运行时的 blob URL，交给 HandLandmarker.createFromOptions；创建完成后用 release 释放 */
  fileset: WasmFileset;
  /** 模型字节（modelAssetBuffer） */
  model: Uint8Array<ArrayBuffer>;
  /** extra 中各文件的字节，顺序不变 */
  extra: Uint8Array<ArrayBuffer>[];
  release(): void;
}

/**
 * 下载并解压运行时与模型。extra 为要一并下载的其他文件，与它们合在一起报告进度（0~1）。
 * 解压后通过 blob URL 将脚本和 WASM 交给 MediaPipe，初始化完成后释放。
 */
export async function downloadMediaPipe(onProgress: (fraction: number) => void, extra: readonly RemoteFile[] = []): Promise<MediaPipeFiles> {
  const runtime = [__TRACKING_FILES__.loader, __TRACKING_FILES__.binary, __TRACKING_FILES__.model];
  const [loaderScript, wasm, model, ...rest] = await downloadFiles([...runtime, ...extra], onProgress);
  await pruneImmutableCache(runtime);
  const fileset = {
    wasmLoaderPath: URL.createObjectURL(new Blob([loaderScript], { type: 'text/javascript' })),
    wasmBinaryPath: URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' })),
  };
  return {
    fileset,
    model,
    extra: rest,
    release: () => {
      URL.revokeObjectURL(fileset.wasmLoaderPath);
      URL.revokeObjectURL(fileset.wasmBinaryPath);
    },
  };
}
