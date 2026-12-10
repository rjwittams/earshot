import { test } from "node:test";
import assert from "node:assert/strict";
import { principalPlane } from "../src/voicemap.ts";

const DIM = 256;
/** n noisy prints around a centre: deterministic noise */
function cloud(centre: number[], n: number, seed: number, noise = 0.15) {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647) - 0.5;
  return Array.from({ length: n }, () => centre.map((c) => c + noise * rnd()));
}
const axis = (k: number) => Array.from({ length: DIM }, (_, j) => (j === k ? 1 : 0.05 * Math.sin(j)));

test("voices that differ land apart on the plane; repeats of one voice land together", () => {
  const a = cloud(axis(3), 60, 7), b = cloud(axis(90), 60, 11), c = cloud(axis(200), 30, 13);
  const rows = [...a, ...b, ...c], data = new Float32Array(rows.length * DIM);
  rows.forEach((r, i) => data.set(r, i * DIM));
  const { place } = principalPlane(data, rows.length);
  const centre = (rs: number[][]) => { const ps = rs.map(place); return [ps.reduce((s, p) => s + p[0], 0) / ps.length, ps.reduce((s, p) => s + p[1], 0) / ps.length]; };
  const spread = (rs: number[][]) => { const m = centre(rs); return Math.max(...rs.map(place).map((p) => Math.hypot(p[0] - m[0], p[1] - m[1]))); };
  const [ca, cb, cc] = [centre(a), centre(b), centre(c)];
  const apart = Math.min(Math.hypot(ca[0] - cb[0], ca[1] - cb[1]), Math.hypot(ca[0] - cc[0], ca[1] - cc[1]), Math.hypot(cb[0] - cc[0], cb[1] - cc[1]));
  assert.ok(apart > 2 * Math.max(spread(a), spread(b), spread(c)), `centres ${apart.toFixed(3)} apart, clouds up to ${Math.max(spread(a), spread(b), spread(c)).toFixed(3)} across`);
});

test("the plane is the same every time (no randomness)", () => {
  const rows = [...cloud(axis(1), 20, 3), ...cloud(axis(2), 20, 5)], data = new Float32Array(rows.length * DIM);
  rows.forEach((r, i) => data.set(r, i * DIM));
  assert.deepEqual(principalPlane(data, rows.length).place(rows[0]), principalPlane(data, rows.length).place(rows[0]));
});
