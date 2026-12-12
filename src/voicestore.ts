// Saved voices, kept on this device. They live in IndexedDB (prints as Float32Array, about 1 KB each, so there's
// no need to cap how many a name keeps) and are read from memory: openVoices() loads them once at startup, and
// every change is written back whole (changes come from naming people, so they're rare and small).
// Before IndexedDB they were JSON in localStorage, which holds about 5 MB: openVoices() moves them over once.
// Where IndexedDB isn't there (tests, some private browsing), they stay in localStorage as before.
// Roles go with them: a host is kept with their show, an ad reader across shows.

import type { SavedAct, SavedPrint, SavedRole, SavedVoice } from "./speakers.ts";

const LS_VOICES = "voices", LS_ACTS = "voice-acts", LS_ROLES = "voice-roles", DB = "earshot-voices", OS = "kept", REC = "all";

/** A voice saved before names could have several prints. */
interface OldSavedVoice { name: string; print: number[]; n?: number; prints?: undefined }
interface Kept { voices: SavedVoice[]; acts: SavedAct[]; roles: SavedRole[] }
/** As stored: prints packed. */
type StoredPrint = Omit<SavedPrint, "print"> & { print: Float32Array };
interface Stored { id: string; voices: { name: string; prints: StoredPrint[] }[]; acts: (Omit<SavedAct, "prints"> & { prints: StoredPrint[] })[]; roles?: SavedRole[] }

let kept: Kept | null = null;
let db: IDBDatabase | null = null;

function fromLocal(): Kept {
  const read = <T>(k: string): T[] => { try { return JSON.parse(localStorage.getItem(k) as string) || []; } catch { return []; } };
  const voices = read<SavedVoice | OldSavedVoice>(LS_VOICES).map((x) => (x.prints ? x : { name: x.name, prints: [{ print: x.print, n: x.n || 1 }] })); // one print, as saved before
  return { voices, acts: read<SavedAct>(LS_ACTS), roles: read<SavedRole>(LS_ROLES) };
}
const pack = (ps: SavedPrint[]): StoredPrint[] => ps.map((p) => ({ ...p, print: Float32Array.from(p.print) }));
const unpack = (ps: StoredPrint[]): SavedPrint[] => ps.map((p) => ({ ...p, print: Array.from(p.print) }));

function put(d: IDBDatabase, k: Kept) {
  return new Promise<boolean>((resolve) => {
    try {
      const t = d.transaction(OS, "readwrite");
      const rec: Stored = { id: REC, voices: k.voices.map((v) => ({ ...v, prints: pack(v.prints) })), acts: k.acts.map((a) => ({ ...a, prints: pack(a.prints) })), roles: k.roles };
      t.objectStore(OS).put(rec);
      t.oncomplete = () => resolve(true);
      t.onerror = t.onabort = () => resolve(false);
    } catch { resolve(false); }
  });
}

/** Load the saved voices (moving any in localStorage over). Call once before naming or recognising anyone. */
export async function openVoices(): Promise<void> {
  if (typeof indexedDB === "undefined") return;
  const d = await new Promise<IDBDatabase | null>((resolve) => {
    try {
      const req = indexedDB.open(DB, 1);
      req.onupgradeneeded = () => req.result.createObjectStore(OS, { keyPath: "id" });
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch { resolve(null); }
  });
  if (!d) return; // localStorage it is
  const rec = await new Promise<Stored | undefined>((resolve) => {
    try {
      const r = d.transaction(OS).objectStore(OS).get(REC);
      r.onsuccess = () => resolve(r.result as Stored | undefined);
      r.onerror = () => resolve(undefined);
    } catch { resolve(undefined); }
  });
  if (rec) {
    kept = { voices: rec.voices.map((v) => ({ ...v, prints: unpack(v.prints) })), acts: rec.acts.map((a) => ({ ...a, prints: unpack(a.prints) })), roles: rec.roles || [] };
  } else {
    kept = fromLocal();
    if ((kept.voices.length || kept.acts.length || kept.roles.length) && !(await put(d, kept))) return; // couldn't move them: they stay where they are
  }
  db = d;
  localStorage.removeItem(LS_VOICES); localStorage.removeItem(LS_ACTS); localStorage.removeItem(LS_ROLES);
}

const now = () => (kept ??= fromLocal());
/** The saved voices (the copy in memory: change it, then saveVoices()). */
export const voices = () => now().voices;
/** Voices people were heard doing (the copy in memory: change it, then saveVoices()). */
export const acts = () => now().acts;
/** The roles people have (the copy in memory: change it, then saveVoices()). */
export const roles = () => now().roles;

/** Write the saved voices back, dropping names and acts left with no prints (and the roles of names gone).
 * `next` replaces them when given. */
export function saveVoices(next: Partial<Kept> = {}) {
  const k = now();
  k.voices = (next.voices ?? k.voices).filter((v) => v.prints.length);
  k.acts = (next.acts ?? k.acts).filter((a) => a.prints.length);
  const names = new Set(k.voices.map((v) => v.name));
  k.roles = (next.roles ?? k.roles).filter((r) => names.has(r.name));
  if (db) { void put(db, k); return; }
  try {
    if (k.voices.length) localStorage.setItem(LS_VOICES, JSON.stringify(k.voices)); else localStorage.removeItem(LS_VOICES);
    if (k.acts.length) localStorage.setItem(LS_ACTS, JSON.stringify(k.acts)); else localStorage.removeItem(LS_ACTS);
    if (k.roles.length) localStorage.setItem(LS_ROLES, JSON.stringify(k.roles)); else localStorage.removeItem(LS_ROLES);
  } catch { /* full: kept for this visit only */ }
}

/** Roughly how much space the saved voices take (bytes). */
export function voicesBytes() {
  const k = now();
  let prints = 0;
  for (const v of [...k.voices, ...k.acts]) prints += v.prints.length;
  return prints * 1100;
}

/** Forget the copy in memory, so the next read is from localStorage (tests). */
export function reloadVoices() { kept = null; db = null; }
