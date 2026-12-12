// What is playing, as opposed to who is speaking (docs/mockups/categories.html): stretches of a recording marked
// as an ad, the theme music, or a clip played in the show (a news report, a voicemail). Marks are on time, not on
// people: a host reading a sponsor's message is a host doing an ad.
//
// A stretch is marked by hand (select the words, then Ad, Theme, Clip or Talk), or implied: what an ad reader says
// is an ad. A hand mark wins over an implied one, so "Talk" over an ad reader's words says they're not an ad.
// Marks are kept with the recording's speakers (Speakers.marks), so they're saved and reopened with the transcript.

export type MarkKind = "talk" | "ad" | "theme" | "clip";
/** A stretch marked by hand (s). */
export interface Mark { start: number; end: number; kind: MarkKind }
/** What a word is part of, and why. */
export interface MarkAt { kind: Exclude<MarkKind, "talk">; why: string }

export const MARK_NAME: Record<MarkKind, string> = { talk: "Talk", ad: "Ad", theme: "Theme", clip: "Clip" };

/** `marks` with start-end marked as `kind` (what was marked there before is cut back or split around it). Sorted,
 * and runs of the same kind that touch become one. */
export function markRange(marks: readonly Mark[], start: number, end: number, kind: MarkKind): Mark[] {
  if (!(end >= start)) return [...marks];
  const out: Mark[] = [];
  for (const m of marks) {
    if (m.end < start || m.start > end) { out.push(m); continue; }
    if (m.start < start) out.push({ ...m, end: Math.min(m.end, start) });
    if (m.end > end) out.push({ ...m, start: Math.max(m.start, end) });
  }
  out.push({ start, end, kind });
  out.sort((a, b) => a.start - b.start);
  const joined: Mark[] = [];
  for (const m of out) {
    const last = joined.at(-1);
    if (last && last.kind === m.kind && m.start <= last.end) last.end = Math.max(last.end, m.end);
    else joined.push({ ...m });
  }
  return joined.filter((m) => m.end > m.start || m.start === start); // (the new mark stays, even with no length)
}

/** The hand mark at time t (a word's start), if any. A mark runs from its start up to (not including) its end. */
export function markAt(marks: readonly Mark[], t: number): Mark | null {
  for (const m of marks) if (m.start <= t && (t < m.end || (m.start === m.end && t === m.start))) return m;
  return null;
}
