// 本地存储：录音 Blob 放 IndexedDB，进度/设置/自定义文本放 kv。
// 隐私模式等导致 IndexedDB 打不开时，退回内存态（ephemeral=true），并在界面上提示「录完即导」。

const DB_NAME = 'whispertype-recorder';
const DB_VERSION = 2; // v2：新增 uploads（上传队列）

function wrap(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function openDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB 不可用'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains('takes')) db.createObjectStore('takes', { keyPath: 'key' });
      if (!db.objectStoreNames.contains('kv')) db.createObjectStore('kv', { keyPath: 'k' });
      if (!db.objectStoreNames.contains('uploads')) db.createObjectStore('uploads', { keyPath: 'key' });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('IndexedDB 打开失败'));
    req.onblocked = () => reject(new Error('IndexedDB 被其它标签页占用'));
  });
}

export async function openStore() {
  let db = null;
  let ephemeral = false;
  try {
    db = await openDb();
  } catch (e) {
    ephemeral = true;
  }

  if (ephemeral) {
    const takes = new Map();
    const kv = new Map();
    const uploads = new Map();
    return {
      ephemeral,
      async getTake(key) {
        return takes.get(key) || null;
      },
      async putTake(take) {
        takes.set(take.key, take);
      },
      async delTake(key) {
        takes.delete(key);
      },
      async allTakes() {
        return [...takes.values()];
      },
      async getKV(k, dflt) {
        return kv.has(k) ? kv.get(k) : dflt;
      },
      async setKV(k, v) {
        kv.set(k, v);
      },
      async clearTakes() {
        takes.clear();
      },
      async putUpload(row) {
        uploads.set(row.key, row);
      },
      async allUploads() {
        return [...uploads.values()];
      },
      async delUpload(key) {
        uploads.delete(key);
      },
      async clearUploads() {
        uploads.clear();
      },
      async estimate() {
        return { usage: 0, quota: 0 };
      },
      async persist() {
        return false;
      },
      async persisted() {
        return false;
      },
    };
  }

  const store = (name, mode) => db.transaction(name, mode || 'readonly').objectStore(name);
  return {
    ephemeral,
    async getTake(key) {
      return (await wrap(store('takes').get(key))) || null;
    },
    async putTake(take) {
      await wrap(store('takes', 'readwrite').put(take));
    },
    async delTake(key) {
      await wrap(store('takes', 'readwrite').delete(key));
    },
    async allTakes() {
      return await wrap(store('takes').getAll());
    },
    async getKV(k, dflt) {
      const row = await wrap(store('kv').get(k));
      return row ? row.v : dflt;
    },
    async setKV(k, v) {
      await wrap(store('kv', 'readwrite').put({ k, v }));
    },
    async clearTakes() {
      await wrap(store('takes', 'readwrite').clear());
    },
    async putUpload(row) {
      await wrap(store('uploads', 'readwrite').put(row));
    },
    async allUploads() {
      return await wrap(store('uploads').getAll());
    },
    async delUpload(key) {
      await wrap(store('uploads', 'readwrite').delete(key));
    },
    async clearUploads() {
      await wrap(store('uploads', 'readwrite').clear());
    },
    async estimate() {
      if (!navigator.storage || !navigator.storage.estimate) return { usage: 0, quota: 0 };
      try {
        const e = await navigator.storage.estimate();
        return { usage: e.usage || 0, quota: e.quota || 0 };
      } catch {
        return { usage: 0, quota: 0 };
      }
    },
    async persist() {
      if (!navigator.storage || !navigator.storage.persist) return false;
      try {
        return await navigator.storage.persist();
      } catch {
        return false;
      }
    },
    async persisted() {
      if (!navigator.storage || !navigator.storage.persisted) return false;
      try {
        return await navigator.storage.persisted();
      } catch {
        return false;
      }
    },
  };
}
