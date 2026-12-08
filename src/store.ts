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

const DB = "earshot", STORE = "transcripts", KEEP = 40;

let db: Promise<IDBDatabase | null> | null = null;
function open() {
  db ??= new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB, 1);
      req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "key" });
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null); // private browsing in some browsers: nothing is kept
    } catch { resolve(null); }
  });
  return db;
}
async function tx<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T | undefined> {
  const d = await open();
  if (!d) return undefined;
  return new Promise((resolve) => {
    const req = f(d.transaction(STORE, mode).objectStore(STORE));
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(undefined);
  });
}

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

export const loadTranscript = (key: string) => tx<SavedTranscript>("readonly", (s) => s.get(key));

/** Saves a transcript (just the words and their times), keeping the most recent few dozen. */
export async function saveTranscript(t: SavedTranscript) {
  const segments = t.segments.map(({ start, end, text, words }) => ({ start, end, text,
    ...(words ? { words: words.map(({ text, start, end }) => ({ text, start, end })) } : {}) }));
  await tx("readwrite", (s) => s.put({ ...t, segments }));
  const all = (await listTranscripts()) || [];
  for (const old of all.slice(KEEP)) await forgetTranscript(old.key);
}

/** Every saved transcript, newest first (without their segments' words, which can be large). */
export async function listTranscripts() {
  const all = (await tx<SavedTranscript[]>("readonly", (s) => s.getAll())) || [];
  return all.sort((a, b) => b.savedAt - a.savedAt).map(({ segments, ...rest }) => ({ ...rest, segments: segments.length }));
}

export const forgetTranscript = (key: string) => tx("readwrite", (s) => s.delete(key));
