/**
 * Durable per-device event log in IndexedDB so logs survive refresh and disconnect.
 * Separate from the live in-memory view because writes are batched off the training hot path
 * and reads (filter/export) must work even when no room connection exists.
 */
import { EventFilter, LogEvent, matchesFilter, toJsonl } from "./events";

const DB_NAME = "gpucollab-logs";
const STORE = "events";
const MAX_STORED = 200_000;

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const store = req.result.createObjectStore(STORE, { keyPath: "key", autoIncrement: true });
      store.createIndex("run", "e.run");
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

const done = (tx: IDBTransaction) =>
  new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  });

export async function appendEvents(events: LogEvent[]): Promise<void> {
  if (!events.length) return;
  const db = await open();
  const tx = db.transaction(STORE, "readwrite");
  for (const e of events) tx.objectStore(STORE).add({ e });
  await done(tx);
  db.close();
}

export async function readEvents(filter: EventFilter = {}, limit = Infinity): Promise<LogEvent[]> {
  const db = await open();
  const out: LogEvent[] = [];
  await new Promise<void>((resolve, reject) => {
    const req = db.transaction(STORE).objectStore(STORE).openCursor();
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor || out.length >= limit) return resolve();
      const e = (cursor.value as { e: LogEvent }).e;
      if (matchesFilter(e, filter)) out.push(e);
      cursor.continue();
    };
    req.onerror = () => reject(req.error);
  });
  db.close();
  return out;
}

export async function exportJsonl(filter: EventFilter = {}): Promise<string> {
  return toJsonl(await readEvents(filter));
}

/** Drops the oldest events once the store exceeds its cap, so logging can run indefinitely. */
export async function trimOldest(): Promise<void> {
  const db = await open();
  const store = db.transaction(STORE, "readwrite").objectStore(STORE);
  const count = await new Promise<number>((r) => { const q = store.count(); q.onsuccess = () => r(q.result); });
  if (count > MAX_STORED) {
    let remaining = count - MAX_STORED;
    await new Promise<void>((resolve) => {
      const req = store.openCursor();
      req.onsuccess = () => {
        const c = req.result;
        if (!c || remaining-- <= 0) return resolve();
        c.delete();
        c.continue();
      };
    });
  }
  db.close();
}

export async function clearEvents(): Promise<void> {
  const db = await open();
  const tx = db.transaction(STORE, "readwrite");
  tx.objectStore(STORE).clear();
  await done(tx);
  db.close();
}
