import type { AppState } from '../state';
import { presetSeat } from '../torso/presets';
import type { ClothShape, DressOptions } from './clothProtocol';
import type { GarmentKind } from './garments';
import type { WindState } from './Wind';

/** 同款一份自动记录，手动存档按名称区分。两者都只保存求解顶点，不保存显示网格和速度。 */
export interface ClothRecord {
  options: DressOptions;
  angles: number[];
  presetId: string | null;
  seat?: string;
  wind: WindState;
  shape: ClothShape;
}

export type ArchiveAction = 'save' | 'load';
export type ArchiveStatus = 'saved' | 'loaded' | 'empty' | 'busy' | 'failed' | 'incompatible';

export function applyRecord(s: AppState, record: ClothRecord): void {
  const { garment: g, subject } = s;
  const { options, angles, presetId, seat, wind } = record;
  if (subject === 'hands') return;
  if (subject === 'upper') {
    g.upperFigure = options.upperFigure;
    if (options.kind === 'shirt') {
      g.fit = options.fit;
      g.sleeve = options.sleeve;
      g.unbuttoned = options.unbuttoned;
    }
  } else {
    if (options.kind === 'pleated') g.pleatedLength = options.pleatedLength;
    g.wind = { ...wind };
  }
  g.tuning[options.kind] = { ...options.tuning };
  Object.assign(g[subject], { angles: angles.slice(), presetId, seat: seat ? presetSeat(seat) : null });
  g.held = false;
  g.pulling = false;
}

const TABLE = 'folds';
let connection: Promise<IDBDatabase> | undefined;

function open(): Promise<IDBDatabase> {
  return connection ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('handref', 1);
    request.onupgradeneeded = () => request.result.createObjectStore(TABLE);
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => db.close();
      db.onclose = () => { connection = undefined; };
      resolve(db);
    };
  }).catch((error) => {
    connection = undefined;
    throw error;
  });
}

// 自动记录不在命名空间内，即使用户把存档取名为 draft 也不会冲突。
function recordKey(kind: GarmentKind, name?: string): string[] {
  return name === undefined ? [kind, 'draft'] : [kind, 'manual', name];
}

/** 列表只读取键名，无需把所有布形都加载进内存。 */
export async function clothNames(kind: GarmentKind): Promise<string[]> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const keys = db.transaction(TABLE).objectStore(TABLE).getAllKeys();
    keys.onsuccess = () => resolve(keys.result.flatMap((key) =>
      Array.isArray(key) && key[0] === kind && key[1] === 'manual' && typeof key[2] === 'string' ? [key[2]] : []));
    keys.onerror = () => reject(keys.error);
  });
}

export async function readCloth(kind: GarmentKind, name?: string): Promise<ClothRecord | undefined> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const request = db.transaction(TABLE).objectStore(TABLE).get(recordKey(kind, name));
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

/** 就地改写全部记录，change 返回是否有改动，没有改动的不写回 */
export async function rewriteCloths(change: (record: ClothRecord) => boolean): Promise<void> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(TABLE, 'readwrite');
    const cursors = tx.objectStore(TABLE).openCursor();
    cursors.onsuccess = () => {
      const cursor = cursors.result;
      if (!cursor) return;
      if (change(cursor.value)) cursor.update(cursor.value);
      cursor.continue();
    };
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error);
  });
}

/** 保存时同时更新自动记录，重铺仅清除自动记录。事务提交后才能提示保存成功。 */
export async function writeCloth(kind: GarmentKind, record: ClothRecord | null, name?: string): Promise<void> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(TABLE, 'readwrite');
    const table = tx.objectStore(TABLE);
    if (record) {
      table.put(record, recordKey(kind));
      if (name !== undefined) table.put(record, recordKey(kind, name));
    } else table.delete(recordKey(kind));
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error);
  });
}
