// The reference of the native belief's field distributions, move model and Item Clause (crates/areneon-loop/src/belief/
// {fields,moves,item_clause}.rs): the TypeScript functions of `@areneon/opponent-model` over seeded inputs, as the Rust
// tests read them, with every result as decimal text.
//
// Usage: node packages/showdown-bridge/scripts/native-belief-fields-ref.ts [--check]
//   writes fixtures/native-loop/belief-fields.json, or with --check fails when the committed file is not what this run gives.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { abilityDist, type Dist, type Floor, itemDist, spreadDist, uniformDist } from "../../opponent-model/src/fields.ts";
import { solveItemClause } from "../../opponent-model/src/item-clause.ts";
import { moveModel } from "../../opponent-model/src/moves.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const OUT = join(root, "fixtures/native-loop/belief-fields.json");

let state = 0x1234567890abcdefn;
const next = (): number => {
  state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
  return Number(state >> 33n);
};
const below = (n: number): number => next() % n;
const pick = <T>(list: readonly T[]): T => list[below(list.length)] as T;
const FLOORS = [0, 0, 10, 1000];
const NATURES = ["adamant", "bold", "jolly", "timid", "calm"];
const word = (prefix: string, k: number): string => `${prefix}${k}`;
const shown = <T>(dist: Dist<T>): unknown => ({ total: dist.total.toString(), options: dist.options.map((o) => [o.id, o.weight.toString()]) });
const floorOf = (ppm: number, denominator: number): Floor | undefined => (ppm === 0 ? undefined : { denominator, ppm });

/** Named entries over distinct ids, a residual and a pool that holds some of them and some more. */
function list(prefix: string, named: number, extra: number): { entries: { id: string; weight: number }[]; pool: string[]; denominator: number; residual: number } {
  const total = named + extra;
  const entries = Array.from({ length: named }, (_, k) => ({ id: word(prefix, k), weight: 1 + below(900) }));
  const pool = Array.from({ length: total }, (_, k) => word(prefix, k)).sort(() => below(3) - 1);
  const mass = entries.reduce((s, e) => s + e.weight, 0);
  return { entries, pool, denominator: mass + below(500), residual: below(3) === 0 ? 0 : below(400) };
}

function distributions(): unknown[] {
  const out: unknown[] = [];
  for (let k = 0; k < 40; k++) {
    const ppm = pick(FLOORS);
    const a = list("a", below(5), below(5));
    const floor = floorOf(ppm, a.denominator);
    out.push({ kind: "ability", entries: a.entries, residual: a.residual, pool: a.pool, floor_ppm: ppm, denominator: a.denominator, result: shown(abilityDist(a.entries, a.residual, a.pool, floor)) });
    const i = list("i", below(5), below(6));
    const leftOut = i.pool.filter(() => below(4) === 0);
    const none = below(300);
    const ifloor = floorOf(ppm, i.denominator);
    out.push({ kind: "item", entries: i.entries, none, residual: i.residual, items: i.pool, left_out: leftOut, floor_ppm: ppm, denominator: i.denominator, result: shown(itemDist(i.entries, none, i.residual, i.pool, new Set(leftOut), ifloor)) });
    const spreads = Array.from({ length: below(5) }, (_, s) => ({ nature: pick(NATURES), stat_points: { hp: below(33), atk: below(33), def: below(33), spa: s, spd: below(33), spe: below(33) }, weight: 1 + below(500) }));
    const residual = below(3) === 0 ? 0 : below(300);
    const denominator = spreads.reduce((s, e) => s + e.weight, 0) + residual;
    out.push({ kind: "spread", entries: spreads, residual, floor_ppm: ppm, denominator, result: shown(spreadDist(spreads, residual, floorOf(ppm, denominator))) });
    const pool = Array.from({ length: below(6) }, (_, j) => word("u", below(9) + j));
    out.push({ kind: "uniform", pool, result: shown(uniformDist(pool)) });
  }
  return out;
}

function moveCases(): unknown[] {
  const out: unknown[] = [];
  for (let k = 0; k < 90; k++) {
    const slots = 1 + below(4) + (below(3) === 0 ? 4 : 0);
    const pool = Array.from({ length: 3 + below(10) }, (_, j) => word("m", j));
    const denominator = 100 + below(900);
    const entries = pool.filter(() => below(3) !== 0).map((id) => ({ id, inclusion: below(5) === 0 ? denominator : 1 + below(denominator) }));
    const emptySlots = below(3) === 0 ? 0 : below(slots * denominator);
    const moves = { denominator, slots, entries, empty_slots: emptySlots, residual: below(3) === 0 ? 0 : below(denominator * 2) };
    const revealed = pool.filter(() => below(6) === 0).slice(0, 5);
    const ppm = pick(FLOORS);
    const exact = below(5) === 0 ? revealed.length : undefined;
    const found = moveModel(moves, pool, revealed, exact, ppm);
    out.push({
      moves,
      pool,
      revealed,
      exact_size: exact ?? null,
      floor_ppm: ppm,
      result:
        found === null
          ? null
          : {
              likelihood: `${found.likelihood.num}/${found.likelihood.den}`,
              count_mass: `${found.countMass.num}/${found.countMass.den}`,
              count_listed: found.countListed,
              forced: found.model.forced,
              revealed: found.model.revealed,
              candidates: found.model.candidates.map((c) => [c.id, c.odds.toString()]),
              outcomes: found.model.outcomes.map((o) => [o.size, `${o.weight.num}/${o.weight.den}`]),
              inclusion: found.model.inclusion.map((m) => [m.id, `${m.p.num}/${m.p.den}`]),
            },
    });
  }
  return out;
}

function clauseCases(): unknown[] {
  const out: unknown[] = [];
  for (let k = 0; k < 30; k++) {
    const slots = 1 + below(6);
    const items = 1 + below(7);
    const weights = Array.from({ length: slots }, () => Array.from({ length: items }, () => BigInt(below(4) === 0 ? 0 : 1 + below(1_000_000))));
    const none = Array.from({ length: slots }, () => BigInt(below(5) === 0 ? 0 : 1 + below(1_000_000)));
    for (const enforce of [true, false]) {
      const solved = solveItemClause({ items: weights, none }, enforce);
      out.push({
        enforce,
        items: weights.map((row) => row.map(String)),
        none: none.map(String),
        normaliser: solved.normaliser.toString(),
        result_items: solved.items.map((row) => row.map(String)),
        result_none: solved.none.map(String),
      });
    }
  }
  return out;
}

export function build(): unknown {
  return { distributions: distributions(), moves: moveCases(), clause: clauseCases() };
}

const text = `${JSON.stringify(build(), null, 1)}\n`;
if (process.argv.includes("--check")) {
  if (readFileSync(OUT, "utf8") !== text) {
    process.stderr.write("fixtures/native-loop/belief-fields.json is not what the functions give: regenerate it\n");
    process.exit(1);
  }
} else {
  writeFileSync(OUT, text);
}
