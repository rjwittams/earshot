// Finding podcast episodes and fetching their audio from this page. Apple's directory search and episode lookup
// answer any page; feeds and audio hosts mostly do too (Simplecast, Megaphone, Libsyn, Transistor, Substack, the BBC),
// though some don't, and then the browser won't let the page read them.

export interface Podcast { id?: number; name: string; author: string; art?: string; feed?: string }
export interface Episode { title: string; url: string; date?: number; duration?: number; podcast: string }

/** A host that doesn't let other pages read it. */
export class Blocked extends Error {}

async function get(url: string) {
  let r: Response;
  try { r = await fetch(url); } catch { throw new Blocked(url); } // CORS refusals look like network errors
  if (!r.ok) throw new Error(`${new URL(url).host} answered ${r.status}`);
  return r;
}

export async function searchPodcasts(term: string): Promise<Podcast[]> {
  const q = new URLSearchParams({ media: "podcast", entity: "podcast", limit: "12", term });
  const { results } = await (await get(`https://itunes.apple.com/search?${q}`)).json();
  return results.filter((r: any) => r.feedUrl).map((r: any): Podcast =>
    ({ id: r.collectionId, name: r.collectionName, author: r.artistName, art: r.artworkUrl100, feed: r.feedUrl }));
}

/** Recent episodes: from Apple's directory (up to 200) for a podcast found there, else from its feed. */
export async function episodesOf(p: Podcast): Promise<Episode[]> {
  if (p.id) {
    const q = new URLSearchParams({ id: String(p.id), entity: "podcastEpisode", limit: "200" });
    const { results } = await (await get(`https://itunes.apple.com/lookup?${q}`)).json();
    const eps = results.filter((r: any) => r.episodeUrl).map((r: any): Episode => ({ title: r.trackName, url: r.episodeUrl,
      date: Date.parse(r.releaseDate) || undefined, duration: r.trackTimeMillis ? r.trackTimeMillis / 1000 : undefined, podcast: p.name }));
    if (eps.length || !p.feed) return eps;
  }
  return (await readFeed(p.feed!)).episodes;
}

/** "1:02:03", "3723" or "62:03" → seconds. */
export function parseDuration(s: string | null | undefined) {
  if (!s) return undefined;
  const n = s.trim().split(":").reduce((a, x) => a * 60 + Number(x), 0);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

/** A podcast's RSS feed: its name and episodes. */
export async function readFeed(url: string): Promise<{ podcast: Podcast; episodes: Episode[] }> {
  const xml = new DOMParser().parseFromString(await (await get(url)).text(), "application/xml");
  if (xml.querySelector("parsererror")) throw new Error("that address isn't a podcast feed");
  const text = (el: Element | Document, sel: string) => el.querySelector(sel)?.textContent?.trim() || "";
  const ch = xml.querySelector("channel");
  if (!ch) throw new Error("that address isn't a podcast feed");
  const name = text(ch, ":scope > title");
  const art = ch.querySelector(":scope > image > url")?.textContent || ch.getElementsByTagName("itunes:image")[0]?.getAttribute("href") || undefined;
  const episodes = [...ch.querySelectorAll(":scope > item")].flatMap((it): Episode[] => {
    const url = it.querySelector("enclosure")?.getAttribute("url");
    if (!url) return [];
    return [{ title: text(it, "title") || "Untitled", url, date: Date.parse(text(it, "pubDate")) || undefined,
      duration: parseDuration(it.getElementsByTagName("itunes:duration")[0]?.textContent), podcast: name }];
  });
  return { podcast: { name, author: it(ch.getElementsByTagName("itunes:author")[0]?.textContent), art, feed: url }, episodes };
}
const it = (s: string | null | undefined) => s?.trim() || "";

/** Whether a pasted address is an audio file rather than a feed (by its extension). */
export const isAudioUrl = (url: string) => /\.(mp3|m4a|aac|mp4|ogg|oga|opus|wav|flac|webm)$/i.test(new URL(url).pathname);

/** An episode's audio, with progress; Blocked if its host doesn't allow it. */
export async function fetchAudio(url: string, onProgress?: (got: number, total: number) => void, signal?: AbortSignal) {
  let r: Response;
  try { r = await fetch(url, { signal }); } catch (e) { if (signal?.aborted) throw e; throw new Blocked(url); }
  if (!r.ok) throw new Error(`the host answered ${r.status}`);
  const total = Number(r.headers.get("content-length")) || 0;
  if (!r.body) return r.blob();
  const reader = r.body.getReader(), parts: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress?.(got, total);
  }
  return new Blob(parts as BlobPart[], { type: r.headers.get("content-type") || "audio/mpeg" });
}
