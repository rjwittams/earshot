// Transcripts kept on this device (IndexedDB), so the same audio opens with its transcript instead of being
// transcribed again, and an interrupted run carries on where it stopped. Kept per audio and per setting that changes
// the words (model, language, clean or verbatim). Who said each word, and the names given in that recording, are kept
// with it (its own store, written whenever they change), so a transcript reopens with its speakers as they were left.

import type { Segment } from "./types.ts";
import type { SpeakerState } from "./speakers.ts";

/** A transcript's speakers: who is who, and each segment's word labels by the segment's start (null: not labelled). */
export interface SavedSpeakers { state: SpeakerState; labels: [start: number, speakers: (number | null)[] | null][] }

export interface SavedTranscript {
  key: string;
  /** what the audio was called, for the list */
  name: string;
  duration: number;
  savedAt: number;
  /** every chunk is transcribed */
  complete: boolean;
  segments: Segment[];
  speakers?: SavedSpeakers;
}

// Two stores: one small record per transcript (for the list and for keeping the newest few dozen), and one record per
// chunk of words. A save during transcription writes just the chunks that are new, so it costs the same at minute 90
// as at minute 1. (Version 1 kept each transcript as one record and rewrote all of it on every save.)
const DB = "earshot", META = "transcripts", CHUNKS = "chunks", SPEAKERS = "speakers", KEEP = 40;

let db: Promise<IDBDatabase | null> | null = null;
function open() {
  db ??= new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB, 3);
      req.onupgradeneeded = (e) => {
        const d = req.result, t = req.transaction!;
        if (e.oldVersion < 3) d.createObjectStore(SPEAKERS, { keyPath: "key" });
        if (e.oldVersion >= 2) return;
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

/** Runs f in one transaction over the stores; resolves with what f returns once the transaction is done. */
async function tx<T>(mode: IDBTransactionMode, f: (meta: IDBObjectStore, chunks: IDBObjectStore, speakers: IDBObjectStore) => T | (() => T)): Promise<T | undefined> {
  const d = await open();
  if (!d) return undefined;
  return new Promise((resolve) => {
    const t = d.transaction([META, CHUNKS, SPEAKERS], mode);
    const out = f(t.objectStore(META), t.objectStore(CHUNKS), t.objectStore(SPEAKERS));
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
  const got = await tx("readonly", (m, c, sp) => {
    const meta = req(m.get(key)), segs = req(c.getAll(range(key))), spk = req(sp.get(key));
    return () => ({ meta: meta() as Meta | undefined, segs: segs(), spk: spk() as (SavedSpeakers & { key: string }) | undefined });
  });
  if (!got?.meta) return undefined;
  const segments = ((got.segs || []) as (Segment & { key?: string })[]).map(({ key: _k, ...s }) => s as Segment);
  const speakers = got.spk ? { state: got.spk.state, labels: got.spk.labels } : undefined;
  return { ...got.meta, segments, ...(speakers ? { speakers } : {}) };
}

/** Saves a transcript as it is made: start() once (it drops chunks an earlier run left), then add() the chunks as they
 * come and finish() with the whole transcript. Keeps the most recent few dozen transcripts. */
export function transcriptSaver(info: Omit<SavedTranscript, "segments" | "complete" | "savedAt">, opts: { fresh: boolean }) {
  let count = 0, chain: Promise<unknown> = Promise.resolve();
  const meta = (complete: boolean): Meta => ({ ...info, savedAt: Date.now(), complete, segments: count });
  const queue = (f: () => Promise<unknown>) => (chain = chain.then(f).catch((e) => console.warn("not saved", e)));
  queue(async () => {
    const r = await tx("readwrite", (m, c, sp) => {
      if (opts.fresh) { c.delete(range(info.key)); sp.delete(info.key); }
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

export const forgetTranscript = (key: string) => tx("readwrite", (m, c, sp) => { m.delete(key); c.delete(range(key)); sp.delete(key); });

/** Keeps a transcript's speakers (replacing what was kept), if the transcript is still kept. */
export const saveSpeakers = (key: string, speakers: SavedSpeakers) =>
  tx("readwrite", (m, c, sp) => { m.getKey(key).onsuccess = function () { if (this.result !== undefined) sp.put({ key, ...speakers }); }; });

/** How many transcripts are saved, and roughly how much space they take (their JSON's length, voice prints at their size). */
export async function transcriptsSize(): Promise<{ count: number; bytes: number }> {
  const out = { count: 0, bytes: 0 };
  await tx("readonly", (m, c, sp) => {
    m.count().onsuccess = function () { out.count = this.result; };
    for (const st of [c, sp]) st.openCursor().onsuccess = function () {
      const cur = this.result;
      if (!cur) return;
      let packed = 0; // typed arrays (voice prints) at their own size, not as JSON
      out.bytes += JSON.stringify(cur.value, (_, v) => (ArrayBuffer.isView(v) ? ((packed += v.byteLength), 0) : v)).length + packed;
      cur.continue();
    };
  });
  return out;
}

/** Deletes every saved transcript. */
export const forgetAllTranscripts = () => tx("readwrite", (m, c, sp) => { m.clear(); c.clear(); sp.clear(); });
