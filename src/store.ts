// Transcripts kept on this device (IndexedDB), so the same audio opens with its transcript instead of being
// transcribed again, and an interrupted run carries on where it stopped. Kept per audio and per setting that changes
// the words (model, language, clean or verbatim). Speakers aren't kept: they're labelled again from the audio.

import type { Segment } from "./types.ts";

export interface SavedTranscript {
  key: string;
  /** what the audio was called, for the list */
  name: string;
  duration: number;
  savedAt: number;
  /** every chunk is transcribed */
  complete: boolean;
  segments: Segment[];
}

// Two stores: one small record per transcript (for the list and for keeping the newest few dozen), and one record per
// chunk of words. A save during transcription writes just the chunks that are new, so it costs the same at minute 90
// as at minute 1. (Version 1 kept each transcript as one record and rewrote all of it on every save.)
const DB = "earshot", META = "transcripts", CHUNKS = "chunks", KEEP = 40;

let db: Promise<IDBDatabase | null> | null = null;
function open() {
  db ??= new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB, 2);
      req.onupgradeneeded = (e) => {
        const d = req.result, t = req.transaction!;
        if (e.oldVersion < 1) d.createObjectStore(META, { keyPath: "key" });
        const chunks = d.createObjectStore(CHUNKS, { keyPath: ["key", "start"] });
        if (e.oldVersion < 1) return;
        // version 1 transcripts: their segments move into the chunk store
        const meta = t.objectStore(META);
        meta.openCursor().onsuccess = function () {
          const c = this.result;
          if (!c) return;
          const { segments, ...rest } = c.value as SavedTranscript;
          for (const seg of segments || []) chunks.put({ key: rest.key, ...slim(seg) });
          c.update({ ...rest, segments: segments?.length || 0 });
          c.continue();
        };
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null); // private browsing in some browsers: nothing is kept
    } catch { resolve(null); }
  });
  return db;
}

/** Runs f in one transaction over both stores; resolves with what f returns once the transaction is done. */
async function tx<T>(mode: IDBTransactionMode, f: (meta: IDBObjectStore, chunks: IDBObjectStore) => T | (() => T)): Promise<T | undefined> {
  const d = await open();
  if (!d) return undefined;
  return new Promise((resolve) => {
    const t = d.transaction([META, CHUNKS], mode);
    const out = f(t.objectStore(META), t.objectStore(CHUNKS));
    t.oncomplete = () => resolve(typeof out === "function" ? (out as () => T)() : out);
    t.onerror = t.onabort = () => resolve(undefined);
  });
}
const req = <T>(r: IDBRequest<T>) => { const box: { v?: T } = {}; r.onsuccess = () => { box.v = r.result; }; return () => box.v; };
const range = (key: string) => IDBKeyRange.bound([key, -Infinity], [key, Infinity]);

/** Just the words and their times. */
const slim = ({ start, end, text, words, language }: Segment) => ({ start, end, text, ...(language ? { language } : {}),
  ...(words ? { words: words.map(({ text, start, end }) => ({ text, start, end })) } : {}) });

/** Identifies audio by its size and a hash of its first and last MB (hashing a podcast whole takes a while). */
export async function fingerprint(blob: Blob) {
  const MB = 1 << 20, size = new Uint8Array(new Float64Array([blob.size]).buffer);
  const parts = [size, blob.slice(0, MB), blob.slice(Math.max(MB, blob.size - MB))];
  const bytes = await new Blob(parts).arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(hash.subarray(0, 12), (b) => b.toString(16).padStart(2, "0")).join("");
}

export const transcriptKey = (audio: string, model: string, language: string | null, mode: string) =>
  `${audio}|${model}|${language || "auto"}|${mode}`;

interface Meta extends Omit<SavedTranscript, "segments"> { segments: number }

export async function loadTranscript(key: string): Promise<SavedTranscript | undefined> {
  const got = await tx("readonly", (m, c) => { const meta = req(m.get(key)), segs = req(c.getAll(range(key))); return () => ({ meta: meta() as Meta | undefined, segs: segs() }); });
  if (!got?.meta) return undefined;
  const segments = ((got.segs || []) as (Segment & { key?: string })[]).map(({ key: _k, ...s }) => s as Segment);
  return { ...got.meta, segments };
}

/** Saves a transcript as it is made: start() once (it drops chunks an earlier run left), then add() the chunks as they
 * come and finish() with the whole transcript. Keeps the most recent few dozen transcripts. */
export function transcriptSaver(info: Omit<SavedTranscript, "segments" | "complete" | "savedAt">, opts: { fresh: boolean }) {
  let count = 0, chain: Promise<unknown> = Promise.resolve();
  const meta = (complete: boolean): Meta => ({ ...info, savedAt: Date.now(), complete, segments: count });
  const queue = (f: () => Promise<unknown>) => (chain = chain.then(f).catch((e) => console.warn("not saved", e)));
  queue(async () => {
    const r = await tx("readwrite", (m, c) => {
      if (opts.fresh) c.delete(range(info.key));
      const n = req(c.count(range(info.key)));
      return () => n() || 0;
    });
    count = r || 0;
    await prune(info.key);
  });
  return {
    add(segs: Segment[]) {
      if (!segs.length) return;
      const rows = segs.map((s) => ({ key: info.key, ...slim(s) }));
      queue(() => tx("readwrite", (m, c) => { for (const r of rows) c.put(r); count += rows.length; m.put(meta(false)); }));
    },
    /** the finished transcript replaces the chunks (in case the last pass changed any) */
    finish(segs: Segment[]) {
      const rows = segs.map((s) => ({ key: info.key, ...slim(s) }));
      return queue(() => tx("readwrite", (m, c) => { c.delete(range(info.key)); for (const r of rows) c.put(r); count = rows.length; m.put(meta(true)); }));
    },
  };
}

async function prune(keep: string) {
  const all = (await listTranscripts()) || [];
  for (const old of all.filter((t) => t.key !== keep).slice(KEEP - 1)) await forgetTranscript(old.key);
}

/** Every saved transcript, newest first, with how many chunks it has. */
export async function listTranscripts() {
  const all = (await tx("readonly", (m) => req(m.getAll() as IDBRequest<Meta[]>))) || [];
  return all.sort((a, b) => b.savedAt - a.savedAt);
}

export const forgetTranscript = (key: string) => tx("readwrite", (m, c) => { m.delete(key); c.delete(range(key)); });

/** How many transcripts are saved, and roughly how much space they take (their JSON's length). */
export async function transcriptsSize(): Promise<{ count: number; bytes: number }> {
  const out = { count: 0, bytes: 0 };
  await tx("readonly", (m, c) => {
    m.count().onsuccess = function () { out.count = this.result; };
    c.openCursor().onsuccess = function () {
      const cur = this.result;
      if (!cur) return;
      out.bytes += JSON.stringify(cur.value).length;
      cur.continue();
    };
  });
  return out;
}

/** Deletes every saved transcript. */
export const forgetAllTranscripts = () => tx("readwrite", (m, c) => { m.clear(); c.clear(); });
