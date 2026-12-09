// Method calls across postMessage (the page and the model worker). One side serves an object; the other calls its
// methods and gets promises. Functions among the arguments (or as values of an options object) are passed as
// callbacks: the serving side can call them, and gets back what they return (awaited, if it's a promise).
// Arguments and results are structured-cloned, so a typed array that is a view of a bigger buffer copies all of
// that buffer: slice it first (see own()).

/** Anything that posts and receives messages: a Worker, a worker's global scope, a MessagePort. */
export interface Endpoint {
  postMessage(msg: unknown): void;
  addEventListener(type: "message", fn: (e: MessageEvent) => void): void;
}

/** T's methods, each returning a promise. */
export type Remote<T> = { [K in keyof T]: T[K] extends (...a: infer A) => infer R ? (...a: A) => Promise<Awaited<R>> : never };

type Msg =
  | { t: "call"; id: number; method: string; args: unknown[] }
  | { t: "cb"; id: number; cb: number; args: unknown[] }
  | { t: "ret"; id: number; ok: boolean; value: unknown };

const CB = "\u0000cb"; // marks a callback among the arguments: { [CB]: id }
type ErrorLike = { name: string; message: string; stack?: string };

const isPlain = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && Object.getPrototypeOf(v) === Object.prototype;
const toError = (e: unknown): ErrorLike => (e instanceof Error ? { name: e.name, message: e.message, stack: e.stack } : { name: "Error", message: String(e) });
const fromError = (e: ErrorLike) => Object.assign(new Error(e.message), { name: e.name, stack: e.stack });

/** A typed array that owns its whole buffer (a copy if it's a view of a bigger one), so posting it copies no more. */
export function own<T extends Float32Array>(a: T): T {
  return a.byteOffset === 0 && a.byteLength === a.buffer.byteLength ? a : (a.slice() as T);
}

class Peer {
  ep: Endpoint;
  next = 1;
  /** our outstanding calls and callback calls: id -> [resolve, reject] */
  waiting = new Map<number, [(v: unknown) => void, (e: Error) => void]>();
  /** callbacks we passed, by id */
  callbacks = new Map<number, (...a: unknown[]) => unknown>();

  constructor(ep: Endpoint, target?: object) {
    this.ep = ep;
    ep.addEventListener("message", (e: MessageEvent<Msg>) => {
      const m = e.data;
      if (m.t === "ret") {
        const w = this.waiting.get(m.id);
        this.waiting.delete(m.id);
        if (w) (m.ok ? w[0](m.value) : w[1](fromError(m.value as ErrorLike)));
      } else if (m.t === "cb") {
        this.answer(m.id, () => this.callbacks.get(m.cb)!(...m.args));
      } else if (m.t === "call" && target) {
        const fn = (target as Record<string, (...a: unknown[]) => unknown>)[m.method];
        this.answer(m.id, () => fn.apply(target, m.args.map((a) => this.decode(a))));
      }
    });
  }

  async answer(id: number, run: () => unknown) {
    try { this.ep.postMessage({ t: "ret", id, ok: true, value: await run() }); }
    catch (e) { this.ep.postMessage({ t: "ret", id, ok: false, value: toError(e) }); }
  }

  request(msg: { t: "call"; method: string; args: unknown[] } | { t: "cb"; cb: number; args: unknown[] }): Promise<unknown> {
    const id = this.next++;
    return new Promise((res, rej) => {
      this.waiting.set(id, [res, rej]);
      this.ep.postMessage({ ...msg, id });
    });
  }

  /** Our side of a call: functions become callback ids (dropped once the call returns). */
  call(method: string, args: unknown[]): Promise<unknown> {
    const ids: number[] = [];
    const enc = (v: unknown): unknown => {
      if (typeof v !== "function") return v;
      const id = this.next++;
      this.callbacks.set(id, v as (...a: unknown[]) => unknown);
      ids.push(id);
      return { [CB]: id };
    };
    const out = args.map((a) => (isPlain(a) ? Object.fromEntries(Object.entries(a).map(([k, v]) => [k, enc(v)])) : enc(a)));
    return this.request({ t: "call", method, args: out }).finally(() => ids.forEach((id) => this.callbacks.delete(id)));
  }

  /** Their side of a call: callback ids become functions that call back. */
  decode(a: unknown): unknown {
    const dec = (v: unknown) => (isPlain(v) && CB in v ? (...args: unknown[]) => this.request({ t: "cb", cb: v[CB] as number, args }) : v);
    return isPlain(a) && !(CB in a) ? Object.fromEntries(Object.entries(a).map(([k, v]) => [k, dec(v)])) : dec(a);
  }
}

/** Serve `target`'s methods to the other end of `ep`. */
export function serve(ep: Endpoint, target: object): void { new Peer(ep, target); }

/** Call the methods served at the other end of `ep`. */
export function connect<T>(ep: Endpoint): Remote<T> {
  const peer = new Peer(ep);
  return new Proxy({}, {
    get: (_, k) => (k === "then" || typeof k !== "string" ? undefined : (...a: unknown[]) => peer.call(k, a)),
  }) as Remote<T>;
}
