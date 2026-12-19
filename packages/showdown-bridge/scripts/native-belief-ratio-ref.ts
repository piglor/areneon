// The reference of the native belief's exact arithmetic (the loop crate, src/belief/ratio.rs): the TypeScript `Ratio`
// operations of `@areneon/opponent-model` over seeded operands from a few bits to about 1000 bits, with the results as decimal text.
//
// Usage: node packages/showdown-bridge/scripts/native-belief-ratio-ref.ts [--check]
//   writes fixtures/native-loop/belief-ratio.json, or with --check fails when the committed file is not what this run gives.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { add, div, gcd, greater, integerise, lcm, mul, ratio, type Ratio } from "../../opponent-model/src/ratio.ts";
import { roundPpm } from "../../opponent-model/src/sheet.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = join(root, "fixtures/native-loop/belief-ratio.json");

/** A 64-bit linear congruential generator over BigInt: the sequence the fixture is made from. */
let state = 0x9e3779b97f4a7c15n;
const next = (): bigint => {
  state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
  return state >> 11n;
};
/** A positive integer of up to `bits` bits. */
function big(bits: number): bigint {
  let out = 0n;
  for (let have = 0; have < bits; have += 53) out = (out << 53n) | next();
  return (out & ((1n << BigInt(bits)) - 1n)) + 1n;
}
const show = (r: Ratio): string => `${r.num}/${r.den}`;
const SIZES = [4, 20, 40, 64, 100, 200, 500, 1000];
const size = (): number => SIZES[Number(next() % BigInt(SIZES.length))] as number;

export function build(): unknown {
  const operand = (): Ratio => ratio(big(size()), big(size()));
  const pairs = Array.from({ length: 100 }, () => {
    const a = operand();
    // Every fifth pair shares a denominator, as the weights of one field do.
    const b = next() % 5n === 0n ? ratio(big(40), a.den) : operand();
    const proper = ratio(a.num % (a.den + 1n), a.den);
    return {
      a: show(a),
      b: show(b),
      add: show(add(a, b)),
      mul: show(mul(a, b)),
      div: show(div(a, b)),
      greater: greater(a, b),
      proper: show(proper),
      round_ppm: roundPpm(proper),
      gcd: gcd(a.num, b.num).toString(),
      lcm: lcm(a.den, b.den).toString(),
    };
  });
  const lists = Array.from({ length: 24 }, () => {
    const values = Array.from({ length: 2 + Number(next() % 6n) }, () => ratio(big(60), big(30)));
    const { scale, weights } = integerise(values);
    return { values: values.map(show), scale: scale.toString(), weights: weights.map(String) };
  });
  // The rounding rule at its edges: exactly half rounds up, exact multiples stay, zero and one.
  const edges = [
    [1n, 2_000_000n],
    [1n, 3n],
    [2n, 3n],
    [999_999n, 1_000_000n],
    [1n, 1n],
    [0n, 1n],
    [1_000_001n, 2_000_000n],
    [5n, 10_000_000n],
  ].map(([n, d]) => ({ ratio: `${n}/${d}`, round_ppm: roundPpm(ratio(n as bigint, d as bigint)) }));
  // Negative operands (a difference of two ratios is one), drawn after everything above so the sections above keep their values.
  const signed = Array.from({ length: 60 }, () => {
    const side = (): Ratio => {
      const r = operand();
      return next() % 2n === 0n ? ratio(-r.num, r.den) : r;
    };
    const a = side();
    const b = side();
    return { a: show(a), b: show(b), add: show(add(a, b)), mul: show(mul(a, b)), div: show(div(a, b)), greater: greater(a, b) };
  });
  return { pairs, lists, edges, signed };
}

const text = `${JSON.stringify(build(), null, 1)}\n`;
if (process.argv.includes("--check")) {
  if (readFileSync(OUT, "utf8") !== text) {
    process.stderr.write("fixtures/native-loop/belief-ratio.json is not what the arithmetic gives: regenerate it\n");
    process.exit(1);
  }
} else {
  writeFileSync(OUT, text);
}
