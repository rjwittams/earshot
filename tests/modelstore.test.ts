// Which stored files belong to which download: names are CACHE_NAME, the key's first 16 characters, then the path.
import { test } from "node:test";
import assert from "node:assert/strict";
(globalThis as { location?: { href: string } }).location ??= { href: "http://localhost/" };
const { storeName, storePath, under } = await import("../src/modelstore.ts");

const RUNTIME = "https://cdn.jsdelivr.net/npm/@browsermt/bergamot-translator@0.4.9/worker/bergamot-translator-worker.wasm";
const ES = "https://huggingface.co/rjwittams/firefox-translations-models/resolve/main/models/en-es/x/model.enes.bin.gz";
const NANO = "https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/main/";

test("a file is found under its directory, whatever its key's length", () => {
  assert.ok(under(storeName(RUNTIME, "npm-0.4.9"), storePath(RUNTIME)));
  assert.ok(under(storeName(RUNTIME, "npm-0.4.9") + ".ok", storePath(RUNTIME)));
  assert.ok(under(storeName(ES, "a".repeat(64)), storePath(ES.replace(/x\/.*/, ""))));
  assert.ok(under(storeName(`${NANO}encoder-fp16.onnx`, "0123456789abcdef0123"), storePath(NANO)));
});

test("and not under another's", () => {
  const es = storeName(ES, "b".repeat(64));
  assert.ok(!under(es, storePath(ES.replace("en-es", "en-de").replace(/x\/.*/, ""))));
  assert.ok(!under(es, storePath(NANO)));
  assert.ok(!under("other-cache_abc_" + storePath(NANO), storePath(NANO)));
});
