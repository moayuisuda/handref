import { database } from '../core/database';
import { bodyParts, limbCones } from '../torso/bodyShape';
import { figureFor } from '../torso/figures';
import type { Seat } from '../torso/stool';
import type { ClothShape, DressOptions } from './clothProtocol';
import { garmentSpec, tunedFabric } from './garments';
import type { WindState } from './Wind';

/**
 * 算过的布形存在用户的浏览器里：同一套搭配再摆一次，直接显示停稳后的样子，不必重算。
 * 可以随时整个丢掉，与用户的存档（clothArchive.ts）分开放；存满后先删最久没用到的
 */
const TABLE = 'shapes';
const BY_USE = 'used';
/** 一份几十到一百多 KB */
const LIMIT = 200;

interface Entry {
  shape: ClothShape;
  used: number;
}

const open = database('handref-folds', (db) => db.createObjectStore(TABLE).createIndex(BY_USE, 'used'));

/**
 * 一套搭配：裁法、扣子、精度、面料、姿势、风。用面料、关节的数值而不是它们的名字：
 * 以后改了面料或预设的角度，旧的自然对不上。版型改了的，还原时由网格的编号查出来。
 * 最后两项是挡着布面的圆台、两侧各自碰布的关节的个数：以前没有这些，那时算的布会被大腿顶穿、膝窝和肘窝夹得不对
 */
export function foldKey(options: DressOptions, angles: readonly number[], seat: Seat | null, { speed, azimuth }: WindState): string {
  const { kind, fit, upperFigure, sleeve, pleatedLength, unbuttoned, detail, tuning } = options;
  const spec = garmentSpec(kind, fit, upperFigure);
  const fabric = tunedFabric(spec, tuning);
  const figure = figureFor(spec.category, upperFigure);
  return JSON.stringify([kind, kind === 'shirt' ? fit : null, upperFigure, sleeve, pleatedLength, unbuttoned, detail, fabric, angles, seat, speed > 0 ? [speed, azimuth] : null, limbCones(figure).length, bodyParts(figure).joints.length]);
}

export async function readFold(key: string): Promise<ClothShape | undefined> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(TABLE, 'readwrite');
    const table = tx.objectStore(TABLE);
    const request: IDBRequest<Entry | undefined> = table.get(key);
    request.onsuccess = () => {
      const entry = request.result;
      if (entry) table.put({ ...entry, used: Date.now() }, key);
      resolve(entry?.shape);
    };
    tx.onabort = () => reject(tx.error);
  });
}

export async function writeFold(key: string, shape: ClothShape): Promise<void> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(TABLE, 'readwrite');
    const table = tx.objectStore(TABLE);
    table.put({ shape, used: Date.now() } satisfies Entry, key);
    const count = table.count();
    count.onsuccess = () => {
      let extra = count.result - LIMIT;
      if (extra <= 0) return;
      const oldest = table.index(BY_USE).openCursor();
      oldest.onsuccess = () => {
        const cursor = oldest.result;
        if (!cursor || extra-- <= 0) return;
        cursor.delete();
        cursor.continue();
      };
    };
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error);
  });
}
