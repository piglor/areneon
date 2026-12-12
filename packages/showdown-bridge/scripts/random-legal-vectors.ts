// Write the Mulberry32 / `randomBelow` / `randomLegal` vectors the native loop's Rust twin is tested against
// (ADR-032, M-C slice MC-3):
//   node packages/showdown-bridge/scripts/random-legal-vectors.ts
// Rewrites fixtures/native-loop/random-legal-vectors.json from the TS reference (`src/random-legal.ts`). A vitest regenerates it in
// memory and compares, so a change of the stream shows as a diff here and a red test, never silently.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { randomBelow, randomLegal } from "../src/random-legal.ts";

export const VECTORS_FILE = join(import.meta.dirname, "..", "..", "..", "fixtures", "native-loop", "random-legal-vectors.json");

const SEEDS = [0, 1, 2, 42, 1000, 123456789, 0x6d2b79f5, 0x7fffffff, 0x80000000, 0xdeadbeef, 0xfffffffe, 0xffffffff];
const BOUNDS = [1, 2, 3, 5, 6, 16, 100, 384, 3_000_000_000, 4_294_967_295, 4_294_967_296];

export interface Vectors {
  data_class: "synthetic";
  /** Per bound and seed: the first draw and the state after it (a rejected draw advances the state further). */
  below: { n: number; state: number; value: number; next: number }[];
  /** Per candidate list and seed: four chained picks of `randomLegal`. */
  pick: { candidates: { choice: string; pending: boolean }[]; seed: number; picks: { choice: string; state: number }[] }[];
}

const LISTS: { choice: string; pending: boolean }[][] = [
  [{ choice: "only", pending: false }],
  [{ choice: "a", pending: false }, { choice: "b", pending: false }, { choice: "c", pending: false }],
  [{ choice: "a", pending: true }, { choice: "b", pending: false }, { choice: "c", pending: true }, { choice: "d", pending: false }, { choice: "e", pending: false }],
  [{ choice: "a", pending: true }, { choice: "b", pending: true }, { choice: "c", pending: true }],
  Array.from({ length: 11 }, (_, i) => ({ choice: `m${i}`, pending: i % 4 === 0 })),
];

export function buildVectors(): Vectors {
  const below: Vectors["below"] = [];
  for (const n of BOUNDS) {
    for (const state of SEEDS) {
      const draw = randomBelow(n, state);
      below.push({ n, state, value: draw.value, next: draw.state });
    }
  }
  const pick: Vectors["pick"] = [];
  for (const candidates of LISTS) {
    for (const seed of SEEDS) {
      let state = seed;
      const picks: { choice: string; state: number }[] = [];
      for (let i = 0; i < 4; i++) {
        const out = randomLegal({ choices: candidates.filter((c) => !c.pending).map((c) => c.choice), pending: candidates.filter((c) => c.pending).map((c) => c.choice) }, state);
        state = out.state;
        picks.push({ choice: out.choice, state });
      }
      pick.push({ candidates, seed, picks });
    }
  }
  return { data_class: "synthetic", below, pick };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  writeFileSync(VECTORS_FILE, `${JSON.stringify(buildVectors(), null, 1)}\n`);
  console.log(`wrote ${VECTORS_FILE}`);
}
