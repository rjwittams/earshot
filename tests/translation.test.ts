// node tests/translation.test.ts — splitting the transcript into sentences to translate, and guessing its language.
import { test } from "node:test";
import assert from "node:assert/strict";
import { sentences, guessLanguage } from "../src/translation.ts";

const w = (text: string, start: number) => ({ text, start, end: start + 0.3 });

test("sentences end at sentence punctuation, with the times of their words", () => {
  const segs = [{ start: 0, end: 4, text: "Yes, sir. Now, you're employed!", words: [w("Yes,", 0), w("sir.", 0.4), w("Now,", 1), w("you're", 1.5), w("employed!", 2)] }];
  assert.deepEqual(sentences(segs), [
    { start: 0, end: 0.7, text: "Yes, sir." },
    { start: 1, end: 2.3, text: "Now, you're employed!" },
  ]);
});

test("a chunk's last words are a sentence even without punctuation; a segment without words is one", () => {
  const segs = [
    { start: 0, end: 2, text: "and then", words: [w("and", 0), w("then", 0.5)] },
    { start: 2, end: 5, text: "  No words here.  " },
  ];
  assert.deepEqual(sentences(segs).map((s) => s.text), ["and then", "No words here."]);
});

test("Japanese words join without spaces", () => {
  const segs = [{ start: 0, end: 2, text: "今日は晴れです。", words: [w("今日は", 0), w("晴れです。", 0.5)] }];
  assert.equal(sentences(segs)[0].text, "今日は晴れです。");
});

test("guesses the language from the words", () => {
  assert.equal(guessLanguage("I don't think that is what the bill says, and it is not fair to you."), "en");
  assert.equal(guessLanguage("Ich glaube nicht, dass das Gesetz das sagt, und es ist nicht fair."), "de");
  assert.equal(guessLanguage("Je ne pense pas que la loi dise cela, et ce n'est pas juste pour vous."), "fr");
  assert.equal(guessLanguage("No creo que la ley diga eso, y no es justo para los ciudadanos."), "es");
  assert.equal(guessLanguage("ブログを適切に活用することで、学生はより分析的になる。"), "ja");
  assert.equal(guessLanguage("Hi."), null);
});
