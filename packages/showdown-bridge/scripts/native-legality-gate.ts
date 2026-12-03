// The legality-outcome gate fixtures of the native observation path (ADR-033 step A4):
//   node packages/showdown-bridge/scripts/native-legality-gate.ts
// Writes fixtures/native-observation/legality/gate.json: complete pre-validation sets with the reference's cache key and
// outcome. The sets are the distinct ones the corpora's opposing actives give (every refused one, every STRIDE-th legal one)
// and the hand-written sets below, which reach the reference's branches the corpora do not. The Rust test recomputes each key
// from the set and checks its cache replays the outcome byte for byte (JCS, canonical); test/native-legality-gate.test.ts holds
// this file equal to a fresh reference run.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Engine, PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { legalityKey, legalityOutcome, type LegalityOutcome } from "../src/legality-service.ts";
import { corpusLookups, toolContext, type ToolContext } from "./legality-tool.ts";

export const GATE_FILE = join(import.meta.dirname, "..", "..", "..", "fixtures", "native-observation", "legality", "gate.json");
const STRIDE = 25;

export interface GateEntry {
  name: string;
  /** The cache key (named `id` here: a 64-hex value under `key` trips the secret scanner). */
  id: string;
  set: PokemonSet;
  outcome: LegalityOutcome;
}

const evs = (over: Partial<PokemonSet["evs"]> = {}): PokemonSet["evs"] => ({ hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0, ...over });
const ivs = (): PokemonSet["ivs"] => ({ hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 });

/** Hand-written sets: each reaches an outcome shape the corpora's assumed sets do not (named in the entry). */
export function handSets(): [string, PokemonSet][] {
  const base = { name: "", species: "Garchomp", item: "", ability: "Rough Skin", moves: ["Earthquake"], nature: "Adamant", gender: "", evs: evs({ atk: 2 }), ivs: ivs(), level: 50 };
  return [
    ["legal-plain", base],
    ["legal-item-and-nickname", { ...base, name: "Zoë 😀 \"q\"", item: "Life Orb" }],
    ["refused-unknown-ability", { ...base, ability: "Illusion" }],
    ["refused-unknown-move", { ...base, moves: ["Earthquake", "Splash Splash"] }],
    ["refused-level-and-move", { ...base, ability: "Illusion", moves: ["Earthquake", "Splash Splash"], level: 101 }],
    ["refused-species", { ...base, species: "Missingno" }],
    ["legal-gendered", { ...base, species: "Meowstic", ability: "Keen Eye", moves: ["Psychic"], gender: "F", nature: "Timid", evs: evs({ spa: 2 }) }],
  ];
}

/**
 * An engine whose validator takes every set and whose paste does not import back: no real set of the pinned engine is legal with
 * a failing round trip, so this outcome (`verdict: legal`, `round_trip_ok: false`, which `buildAssumedSet` refuses) comes from here.
 * The entries made with it are named `stand-in-*`: the real service is not expected to agree with them.
 */
export const STAND_IN_ENGINE = { sim: { TeamValidator: { get: () => ({ validateSet: () => null }) }, Teams: { export: () => "stand-in paste", import: () => null } } } as unknown as Engine;

export function buildLegalityGate(context: ToolContext): { format_id: string; showdown_commit: string; entries: GateEntry[] } {
  const { engine } = context;
  const make = (name: string, set: PokemonSet): GateEntry => ({ name, id: legalityKey(GOLDEN_FORMAT, engine.commit, set), set, outcome: legalityOutcome(engine, GOLDEN_FORMAT, set) });
  const seen = new Set<string>();
  const entries: GateEntry[] = [];
  let legal = 0;
  for (const { set } of corpusLookups(context)) {
    const entry = make("corpus", set);
    if (seen.has(entry.id)) continue;
    seen.add(entry.id);
    if (entry.outcome.verdict === "legal" && legal++ % STRIDE !== 0) continue;
    entries.push(entry);
  }
  for (const [name, set] of handSets()) entries.push(make(name, set));
  const standIn: PokemonSet = { ...(handSets()[0] as [string, PokemonSet])[1], name: "stand-in" };
  entries.push({ name: "stand-in-legal-round-trip-fails", id: legalityKey(GOLDEN_FORMAT, engine.commit, standIn), set: standIn, outcome: legalityOutcome(STAND_IN_ENGINE, GOLDEN_FORMAT, standIn) });
  return { format_id: GOLDEN_FORMAT, showdown_commit: engine.commit, entries };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const gate = buildLegalityGate(toolContext());
  writeFileSync(GATE_FILE, `${JSON.stringify({ data_class: "synthetic", ...gate })}\n`);
  console.log(`wrote ${gate.entries.length} entries`);
}
