// Hidden-information invariance of `probe-damage/4` and `probe-damage-sheet/1` (ADR-022 section 3), at either seat: two games whose lines agree up to
// a request, but whose opponents differ in what those lines do not show, give the same bytes there. In a closed-sheet game that is every unrevealed
// field; in an open-sheet game the sheet shows all but the Stat Points, so only those are changed. The control hands the builder the real team.
import type { PublicMon } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { candidateFeatures4 } from "../src/candidate-features-4.ts";
import type { FeatureConfigs } from "../src/candidate-features.ts";
import { candidateFeaturesSheet } from "../src/candidate-features-sheet.ts";
import { jcs, type Json } from "../src/canonical-json.ts";
import type { AssumedSet } from "../src/damage-aware-assumed-set.ts";
import type { PokemonSet } from "../src/engine.ts";
import { firstLegal, GOLDEN_FORMAT } from "../src/golden.ts";
import { loadOpenSheetCorpus, OPEN_SHEET_FORMAT } from "../src/open-sheet-corpus.ts";
import { playerChannel } from "../src/player-channel.ts";
import type { RandomBattleFile } from "../src/random-corpus.ts";
import { type Actor, runBattle } from "../src/runner.ts";
import { exportPaste } from "../src/teams.ts";
import { mutated } from "./damage-aware-invariance-support.ts";
import { config, corpus, engine, mechanics, snapshot, toId, vocabulary } from "./damage-aware-support.ts";

type Seat = "p1" | "p2";
type Regime = "closed" | "open";
interface Point { seq: number; lines: string; rows: (assume?: FeatureConfigs["assume"]) => { bytes: string; rows: number }[] }
const SEATS: readonly Seat[] = ["p1", "p2"];
const other = (seat: Seat): Seat => (seat === "p1" ? "p2" : "p1");

/** The move requests of `seat` in a game against `foes`, each with both feature sets built from that seat's own lines. */
async function points(battle: RandomBattleFile, seat: Seat, foes: PokemonSet[], regime: Regime): Promise<Point[]> {
  const out: Point[] = [];
  const watched: Actor = (request, context) => {
    if (request.phase === "move" && request.legal !== undefined && context?.team !== undefined) {
      const { choices, pending } = request.legal;
      const candidates = [...choices, ...pending].map((choice) => ({ choice, pending: pending.includes(choice) }));
      const lines = [...context.channel];
      const team = context.team as never;
      const build = (assume?: FeatureConfigs["assume"]) => {
        const configs: FeatureConfigs = { vocabulary, config, mechanics, snapshot, data_class: "synthetic", ...(assume === undefined ? {} : { assume }) };
        const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player: seat, lines }, regime);
        return [candidateFeatures4, candidateFeaturesSheet].map((features) => {
          const made = features(engine, configs, channel, team, candidates);
          return { bytes: jcs(made as unknown as Json), rows: made.rows.length };
        });
      };
      out.push({ seq: request.request_seq, lines: jcs(lines), rows: build });
    }
    return firstLegal(request, context as never);
  };
  const teams = { [seat]: battle.teams[seat], [other(seat)]: foes } as Record<Seat, PokemonSet[]>;
  await runBattle({ engine, formatId: regime === "open" ? OPEN_SHEET_FORMAT : GOLDEN_FORMAT, seed: battle.seed, teams, actors: { p1: seat === "p1" ? watched : firstLegal, p2: seat === "p2" ? watched : firstLegal }, maxTurns: 8 });
  return out;
}

/** Only what no sheet shows: the Stat Points, all put into bulk. */
const otherPoints = (team: PokemonSet[]): PokemonSet[] => team.map((set) => ({ ...structuredClone(set), evs: { hp: 32, atk: 0, def: 2, spa: 0, spd: 32, spe: 0 } }));

/** The same first move, which is what this opponent always plays, and the others in the reverse order: the battle stays the same to its end. */
const otherOrder = (team: PokemonSet[]): PokemonSet[] => team.map((set) => ({ ...structuredClone(set), moves: [set.moves[0] as string, ...set.moves.slice(1).reverse()] }));

/** The opponent's real set, as a builder that was handed the team would use it. */
const cheating = (real: PokemonSet[]) => (mon: PublicMon): AssumedSet => {
  const set = structuredClone(real.find((one) => [mon.species, mon.base_species].includes(toId(one.species)))) as PokemonSet;
  return { set, paste: exportPaste(engine, [structuredClone(set)]), revealed_moves: set.moves.map(toId), filler_moves: [], unplaceable_moves: [], shown_hp_percent: mon.fainted ? 0 : mon.hp_num, mega: mon.mega };
};

/** The requests of both games up to where the lines part. */
function equal(a: Point[], b: Point[]): [Point, Point][] {
  const out: [Point, Point][] = [];
  for (const [k, left] of a.entries()) {
    const right = b[k];
    if (right === undefined || left.seq !== right.seq || left.lines !== right.lines) break;
    out.push([left, right]);
  }
  return out;
}

const closed = ["b01", "b04", "b06", "b12"].map((id) => corpus.find((battle) => battle.id === id) as RandomBattleFile);
it("a closed-sheet game gives the same rows and hash to its end when the opponent's unused moves stand in another order", async () => {
  const requests = { p1: 0, p2: 0 };
  for (const battle of corpus.slice(0, 8)) {
    for (const seat of SEATS) {
      const real = battle.teams[other(seat)];
      const changed = otherOrder(real);
      expect(changed).not.toEqual(real);
      const [first, second] = [await points(battle, seat, real, "closed"), await points(battle, seat, changed, "closed")];
      const pairs = equal(first, second);
      expect(pairs, `${battle.id} ${seat}`).toHaveLength(first.length);
      for (const [a, b] of pairs) expect(b.rows(), `${battle.id} ${seat} request ${a.seq}`).toEqual(a.rows());
      requests[seat] += pairs.length;
    }
  }
  for (const seat of SEATS) expect(requests[seat]).toBeGreaterThanOrEqual(50);
}, 600_000);

describe.each([
  ["closed", closed, mutated],
  ["open", loadOpenSheetCorpus(), otherPoints],
] as [Regime, RandomBattleFile[], (team: PokemonSet[]) => PokemonSet[]][])("a %s-sheet game against an opponent that differs in what is not shown", (regime, battles, change) => {
  it("gives the same rows and hash at either seat, and a builder handed the real team does not", async () => {
    const found = { p1: { requests: 0, rows: 0, cheated: [0, 0] }, p2: { requests: 0, rows: 0, cheated: [0, 0] } };
    for (const battle of battles) {
      for (const seat of SEATS) {
        const real = battle.teams[other(seat)];
        const changed = change(real);
        expect(changed).not.toEqual(real);
        const [first, second] = [await points(battle, seat, real, regime), await points(battle, seat, changed, regime)];
        for (const [a, b] of equal(first, second)) {
          const [left, right] = [a.rows(), b.rows()];
          expect(right, `${battle.id} ${seat} request ${a.seq}`).toEqual(left);
          found[seat].requests += 1;
          found[seat].rows += left.reduce((sum, one) => sum + one.rows, 0);
          const [knowing, knowingOther] = [a.rows(cheating(real)), b.rows(cheating(changed))];
          for (const k of [0, 1]) if (knowing[k]?.bytes !== knowingOther[k]?.bytes) (found[seat].cheated as [number, number])[k as 0 | 1] += 1;
        }
      }
    }
    process.stdout.write(`invariance, ${regime}: ${JSON.stringify(found)}\n`);
    for (const seat of SEATS) {
      expect(found[seat].requests).toBeGreaterThanOrEqual(battles.length);
      expect(found[seat].rows).toBeGreaterThan(50);
      for (const differs of found[seat].cheated) expect(differs).toBeGreaterThan(0);
    }
  }, 600_000);
});
