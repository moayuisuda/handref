import { LocalizedError } from '../i18n';

/** 要下载的文件：地址与响应体（浏览器按 Content-Encoding 解压后）的字节数 */
export interface RemoteFile {
  url: string;
  size: number;
  /** 只对带内容哈希的文件启用持久缓存。 */
  immutable?: boolean;
  /** 文件本身为 gzip 格式。size 和持久缓存都对应压缩后的字节。 */
  gzip?: boolean;
}

/** 下载失败后，每次重试前等待的毫秒数 */
const RETRY_DELAYS = [1000, 3000];

/** 内容永不改变的文件存放处（Cache Storage） */
const IMMUTABLE_CACHE = 'handref-immutable-files';

/**
 * 站点 public/ 下的文件（path 为站点内路径），字节数和内容哈希在构建时记下（vite.config.ts）。
 * 地址带上哈希：文件换过之后，沿途的缓存不会再给出旧的。
 */
export function publicFile(path: string): RemoteFile {
  const file = __PUBLIC_FILES__[path];
  if (!file) throw new Error(`public/ 下没有文件：${path}`);
  return { url: `/${path}?v=${file.hash}`, size: file.size };
}

/** 持久缓存只用于节省流量。拒绝站点存储或空间不足时仍走同一套下载和校验。 */
async function withCache<T>(operation: (cache: Cache) => Promise<T>): Promise<T | undefined> {
  try {
    // Cache Storage 只接受 HTTP(S) 请求，桌面端的自定义协议直接读取包内资源。
    if (globalThis.location && !['http:', 'https:'].includes(location.protocol)) return;
    if (globalThis.caches) return await operation(await caches.open(IMMUTABLE_CACHE));
  } catch (error) {
    console.warn('HandRef cache unavailable', error);
  }
}

async function readFile(response: Response, { url, size, gzip }: RemoteFile, advance?: (bytes: number) => void) {
  if (!response.ok || !response.body) throw new LocalizedError((m) => m.errors.downloadFailed(url, response.status));
  const bytes = new Uint8Array(size);
  let offset = 0;
  const reader = response.body.getReader();
  for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) {
    const end = offset + chunk.value.length;
    if (end > size) {
      await reader.cancel();
      throw new LocalizedError((m) => m.errors.downloadIncomplete(url, end, size));
    }
    bytes.set(chunk.value, offset);
    offset = end;
    advance?.(chunk.value.length);
  }
  if (offset !== size) throw new LocalizedError((m) => m.errors.downloadIncomplete(url, offset, size));
  return { bytes, data: gzip ? await gunzip(bytes) : bytes };
}

/** 从网络下载。连接中断、服务器暂时出错时重试，跳过缓存重新取；没下完的那次从进度里扣掉。 */
async function fetchFile(file: RemoteFile, cache: RequestCache, advance: (bytes: number) => void, signal?: AbortSignal) {
  for (let attempt = 0; ; attempt++) {
    let received = 0;
    try {
      const response = await fetch(file.url, { signal, cache: attempt ? 'reload' : cache });
      return await readFile(response, file, (bytes) => {
        received += bytes;
        advance(bytes);
      });
    } catch (error) {
      if (signal?.aborted || attempt === RETRY_DELAYS.length) throw error;
      advance(-received);
      await new Promise((resolve) => setTimeout(resolve, RETRY_DELAYS[attempt]));
    }
  }
}

/**
 * 下载若干文件，onProgress 报告总进度（0~1）。
 * 进度按读到的字节数对照预先知道的大小计算：服务器压缩传输时响应里没有原始大小。
 */
export async function downloadFiles(
  files: readonly RemoteFile[],
  onProgress?: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<Uint8Array<ArrayBuffer>[]> {
  const total = files.reduce((sum, file) => sum + file.size, 0);
  let loaded = 0;
  function advance(bytes: number) {
    loaded += bytes;
    onProgress?.(loaded / total);
  }
  return Promise.all(files.map(async (file) => {
    const { url, size, immutable } = file;
    const hit = immutable ? await withCache((cache) => cache.match(url)) : undefined;
    if (hit) {
      // 命中后先校验再计入进度，损坏的文件只从网络重取一次。
      const cached = await readFile(hit, file).catch(async () => {
        signal?.throwIfAborted();
        await withCache((cache) => cache.delete(url));
      });
      if (cached) {
        advance(size);
        return cached.data;
      }
    }
    const { bytes, data } = await fetchFile(file, hit ? 'reload' : 'default', advance, signal);
    if (immutable) await withCache((cache) => cache.put(url, new Response(bytes)));
    return data;
  }));
}

/** 从 Cache Storage 中删掉不在 keep 里的文件（换了版本后的旧文件） */
export async function pruneImmutableCache(keep: readonly RemoteFile[]): Promise<void> {
  await withCache(async (cache) => {
    const urls = new Set(keep.map((file) => new URL(file.url, location.href).href));
    const stale = (await cache.keys()).filter((request) => !urls.has(request.url));
    await Promise.all(stale.map((request) => cache.delete(request)));
  });
}

/** 解压 gzip 数据（预先压缩存放的文件，见 tracking/mediapipeFiles.ts） */
async function gunzip(bytes: Uint8Array<ArrayBuffer>): Promise<Uint8Array<ArrayBuffer>> {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
