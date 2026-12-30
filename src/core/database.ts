/** 打开浏览器里的一个数据库，之后都用同一个连接；被浏览器关掉或打开失败的，下次重新打开。create 在第一次打开时建表 */
export function database(name: string, create: (db: IDBDatabase) => void): () => Promise<IDBDatabase> {
  let connection: Promise<IDBDatabase> | undefined;
  return () => connection ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(name, 1);
    request.onupgradeneeded = () => create(request.result);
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
