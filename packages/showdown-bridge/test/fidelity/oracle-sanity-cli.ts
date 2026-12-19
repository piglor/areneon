/* eslint-disable @typescript-eslint/no-explicit-any */
// Writes fixtures/showdown/<format>/search-fidelity/oracle-sanity.json: turns of the committed corpora on which the fork
// oracle's world reproduces the real turn line for line (no X item, only bookkeeping items written; F1 equal; some
// Pokemon acted; the turn wrote lines). The picks are the first turns that qualify, five per corpus, both seats in each.
// Test tooling, like the rest of test/fidelity: `node packages/showdown-bridge/test/fidelity/oracle-sanity-cli.ts`.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine } from "../../src/engine.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../../src/golden.ts";
import { loadMechanicsConfig } from "../../src/mechanics-config.ts";
import { checkScenario } from "../../src/mechanics-scenario.ts";
import { loadRandomCorpus, UNAVAILABLE_DIR } from "../../src/random-corpus.ts";
import { FIDELITY_DIR } from "../../src/search-fidelity-corpus.ts";
import { createWorldBuilder, type WorldContext } from "../../src/world-builder.ts";
import { loadWorldWriters } from "../../src/world-writers.ts";
import { captureDecisions, compare, copyRandomState, type OracleSpec, playerView, revive } from "./oracle.ts";

const PER_CORPUS = 5;
const CORPORA = ["random", "unavailable", "search-fidelity"] as const;
const specsOf = (corpus: (typeof CORPORA)[number]): OracleSpec[] =>
  loadRandomCorpus(corpus === "random" ? undefined : corpus === "unavailable" ? UNAVAILABLE_DIR : FIDELITY_DIR) as unknown as OracleSpec[];

const engine = loadEngine();
const writers = loadWorldWriters(engine, GOLDEN_FORMAT);
const context: WorldContext = { engine, format_id: GOLDEN_FORMAT, scenario_id: checkScenario(engine, loadMechanicsConfig(GOLDEN_FORMAT)), hp_rounding: "ceil", writers };
const builder = createWorldBuilder(context);
const picks: { corpus: string; battle: string; player: string; turn: number }[] = [];

for (const corpus of CORPORA) {
  const found: typeof picks = [];
  for (const spec of specsOf(corpus)) {
    if (found.length >= PER_CORPUS) break;
    const { decisions } = await captureDecisions(engine, spec);
    for (const d of decisions as any[]) {
      if (found.length >= PER_CORPUS) break;
      // Both seats: leave the third pick of one seat for the other until each has one.
      if (found.length >= PER_CORPUS - 1 && !found.some((p) => p.player !== d.player) && found.every((p) => p.player === d.player)) continue;
      const built = builder.build(d.input);
      if (built.kind !== "world" || built.world.resampled.length > 0) continue;
      copyRandomState(built.world.battle, revive(engine, d.fork));
      const f1 = compare(engine, d, built.world.battle.toJSON(), d.recorded.own, d.recorded.foe);
      if (!f1.equal || f1.actors.length === 0) continue;
      const real = revive(engine, d.fork);
      const before = real.log.length;
      real.sides.forEach((s: any) => s.clearChoice());
      real.choose(d.player, d.recorded.own);
      real.choose(d.player === "p1" ? "p2" : "p1", d.recorded.foe);
      if (playerView(real.log.slice(before), d.player).length <= 2) continue;
      found.push({ corpus, battle: spec.id, player: d.player, turn: d.turn });
    }
  }
  if (found.length < PER_CORPUS || new Set(found.map((p) => p.player)).size < 2) throw new Error(`${corpus}: ${found.length} qualifying turns, need ${PER_CORPUS} over both seats`);
  picks.push(...found);
}

const description =
  "Turns of the committed corpora on which the fork oracle's world reproduces the real turn line for line: a world built by the committed record with no X item and only the bookkeeping items written (turn number, active turns, last move, faint totals), the recorded joint choices (F1) and a fixed sample of own candidates against opponent replies (F2) all equal. Picked by test/fidelity/oracle-sanity-cli.ts: the first qualifying turns of each corpus.";
writeFileSync(join(GOLDEN_DIR, "search-fidelity", "oracle-sanity.json"), `${JSON.stringify({ schema_version: 1, data_class: "synthetic", description, picks }, null, 2)}\n`);
console.log(`wrote oracle-sanity.json with ${picks.length} picks`);
