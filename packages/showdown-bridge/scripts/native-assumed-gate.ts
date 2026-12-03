// The assumed-set gate fixtures of the native observation path (ADR-033 step A4, core half):
//   node packages/showdown-bridge/scripts/native-assumed-gate.ts
// Writes, under fixtures/native-observation/assumed-sets/:
//   expected.json  the SHA-256 of the JCS bytes of each record the reference gives, for every channel of every channel corpus,
//                  both seats, and for the hand-written cases. A record is, at a `|request|` line, one entry per opposing active:
//                  the rounds `assumedForG` took (each legality question as the pre-validation set the validator was asked about,
//                  each declared-status question as the probe's query and whether the engine refused the status) and the result
//                  (the `AssumedSet` or the refusal).
//   answers.json   what the Rust test's oracles answer: the legality outcome of each distinct pre-validation set (computed by the
//                  legality service's own function, not read off the trace) and the declared-status verdict of each declared round
//                  by (channel, seat, request, slot, round).
// The Rust test makes the same records with `areneon-observe-core`'s assumed-set machine over the real `LegalityCache` and
// compares digests, so the comparison runs without Node; test/native-assumed-gate.test.ts holds these files equal to a fresh
// reference run. Where the languages differ the reference refuses as the Rust side does (an item the exported names lack).
import { createHash } from "node:crypto";
import { readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { interpretChannel, type PublicMon, type PublicState } from "@areneon/public-state";
import { jcs, type Json } from "../src/canonical-json.ts";
import { AssumedSetError, preValidationSet } from "../src/damage-aware-assumed-set.ts";
import { loadDamageAwareConfig } from "../src/damage-aware-config.ts";
import { damageView, type ProbeCounts, type ProbeMemo } from "../src/damage-aware-view.ts";
import { loadEngine, type Engine, type PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../src/golden.ts";
import { legalityKey, legalityOutcome, type LegalityOutcome } from "../src/legality-service.ts";
import { MechanicsProbeError } from "../src/mechanics-error.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { probeMechanics } from "../src/mechanics-probe.ts";
import { loadRulesSnapshot } from "../src/rules-load.ts";
import type { TeamVocabulary } from "../src/team-vocabulary.ts";
import { readBattle } from "./native-observation-ref.ts";

const ROOT = join(import.meta.dirname, "..", "..", "..");
export const GATE_DIR = join(ROOT, "fixtures", "native-observation", "assumed-sets");
const FORMAT_DIR = join(ROOT, "fixtures", "showdown", GOLDEN_FORMAT);
/** The channel corpora (the harness's `Kind::Channels`): directory and whether the files are `b<N>.json` or `battle.json`. */
const CORPORA: readonly [string, boolean][] = [["random", true], ["unavailable", true], ["illusion", false], ["transform", false], ["baton-pass", false], ["fling", false], ["revival", false], ["search-fidelity", true]];
/** The probe's words for a declared status the engine will not take (`damage-aware-view.ts` `STATUS_REFUSED`). */
const STATUS_REFUSED = "the engine does not take that status";
/** The refusal both sides give for an item the exported names do not hold: the one place the languages differ. */
export const UNKNOWN_ITEM = "assumed: an item outside the exported names";

export type Expected = Record<string, [number, string][]>;

export interface GateContext {
  engine: Engine;
  vocabulary: TeamVocabulary;
  config: ReturnType<typeof loadDamageAwareConfig>;
  mechanics: ReturnType<typeof loadMechanicsConfig>;
  snapshot: ReturnType<typeof loadRulesSnapshot>;
}

export function gateContext(): GateContext {
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const vocabulary = goldenTeamVocabulary();
  return { engine, vocabulary, config: loadDamageAwareConfig("v1", vocabulary), mechanics: loadMechanicsConfig(GOLDEN_FORMAT), snapshot: loadRulesSnapshot(engine.commit) };
}

export type Round =
  | { kind: "legality"; set: PokemonSet }
  | { kind: "declared"; query: { boosts: Record<string, number>; mega: boolean; move: string; paste: string; status: string | null }; blocked: boolean };

export interface Traced {
  rounds: Round[];
  result: unknown;
}

/** The id of the item `preValidationSet` names, or null when it throws first (the normal path then gives its refusal). */
function namedItem(context: GateContext, mon: PublicMon): string | null {
  try {
    preValidationSet({ engine: context.engine, vocabulary: context.vocabulary, config: context.config }, mon);
  } catch (error) {
    if (error instanceof AssumedSetError) return null;
    throw error;
  }
  const rule = context.config.assumed_set.item;
  return mon.mega ? (mon.mega_stone ?? "") : mon.item_known ? (mon.item ?? "") : rule.kind === "fixed" ? rule.item : "";
}

/** `assumedForG` for one opposing active with a fresh view (a probe memo would hide a repeated declared question), recording its rounds. */
export function traceActive(context: GateContext, mon: PublicMon, state: PublicState): Traced {
  const { engine } = context;
  const rounds: Round[] = [];
  const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(context.config.format_id).mod) as unknown as { items: { get(id: string): { exists: boolean } } };
  const item = namedItem(context, mon);
  if (item !== null && item !== "" && !dex.items.get(item).exists) return { rounds, result: { refusal: { class: "AssumedSetError", message: UNKNOWN_ITEM } } };
  const sim = new Proxy(engine.sim, {
    get(target, property, receiver) {
      if (property !== "TeamValidator") return Reflect.get(target, property, receiver) as unknown;
      return {
        get: (formatId: string) => {
          const validator = target.TeamValidator.get(formatId);
          return {
            validateSet: (set: PokemonSet, has: Record<string, number>) => {
              rounds.push({ kind: "legality", set: JSON.parse(JSON.stringify(set)) as PokemonSet });
              return validator.validateSet(set, has);
            },
          };
        },
      };
    },
  });
  const spied: Engine = { commit: engine.commit, sim };
  const counts: ProbeCounts = { queries: 0, probe_runs: 0, unsupported_queries: 0 };
  const memo: ProbeMemo = new Map();
  const view = damageView({ engine: spied, vocabulary: context.vocabulary, config: context.config, v1: context.config, mechanics: context.mechanics, snapshot: context.snapshot, data_class: "synthetic", probe: probeMechanics, counts, memo });
  const gen = view.assumedForG(mon, state);
  try {
    let step = gen.next();
    while (step.done !== true) {
      const call = step.value.query;
      if (call.kind !== "damage") throw new Error("a declared-status round asks a damage query");
      let blocked = false;
      let answer;
      try {
        answer = probeMechanics({ engine, config: context.mechanics, snapshot: context.snapshot }, step.value).result;
      } catch (error) {
        blocked = error instanceof MechanicsProbeError && error.message.startsWith(STATUS_REFUSED);
        rounds.push({ kind: "declared", query: { boosts: { ...call.attacker.boosts }, mega: call.attacker.mega, move: call.move, paste: call.attacker.set, status: call.defender.status }, blocked });
        step = gen.throw(error);
        continue;
      }
      rounds.push({ kind: "declared", query: { boosts: { ...call.attacker.boosts }, mega: call.attacker.mega, move: call.move, paste: call.attacker.set, status: call.defender.status }, blocked });
      step = gen.next(answer);
    }
    return { rounds, result: step.value };
  } catch (error) {
    if (error instanceof AssumedSetError) return { rounds, result: { refusal: { class: error.name, message: error.message } } };
    throw error;
  }
}

/** The records of one channel for `seat`: at each `|request|` line one entry per opposing active, in slot order. */
export function* assumedGateRecords(context: GateContext, seat: string, lines: readonly string[]): Generator<{ index: number; value: unknown; traces: Traced[]; slots: string[] }> {
  const run = interpretChannel(seat, lines);
  for (const [index, line] of lines.entries()) {
    if (!line.startsWith("|request|")) continue;
    const state = (run.frames[index + 1] as { state: PublicState }).state;
    const entries: unknown[] = [];
    const traces: Traced[] = [];
    const slots: string[] = [];
    for (const letter of Object.keys(state.opponent.slots).sort()) {
      const at = state.opponent.slots[letter];
      const mon = at === null || at === undefined ? undefined : state.opponent.roster[at];
      if (mon === undefined || mon.fainted) continue;
      const traced = traceActive(context, mon, state);
      traces.push(traced);
      slots.push(letter);
      entries.push({ name: mon.name, slot: letter, rounds: traced.rounds, result: traced.result });
    }
    yield { index, value: entries, traces, slots };
  }
}

const digest = (record: unknown): string => createHash("sha256").update(jcs(record as Json)).digest("hex");

export interface Answers {
  data_class: "synthetic";
  /** Outcome of each distinct pre-validation set, by legality key. */
  legality: Record<string, LegalityOutcome>;
  /** The declared-status verdict of each round, by `file|seat|request|slot|round`. */
  declared: Record<string, boolean>;
}

export interface Gate {
  expected: Expected;
  answers: Answers;
}

export function channelTargets(): { file: string; corpus: string }[] {
  const targets: { file: string; corpus: string }[] = [];
  for (const [dir, numbered] of CORPORA) {
    for (const name of readdirSync(join(FORMAT_DIR, dir)).filter((n) => (numbered ? /^b\d+\.json$/.test(n) : n === "battle.json")).sort()) targets.push({ file: `fixtures/showdown/${GOLDEN_FORMAT}/${dir}/${name}`, corpus: dir });
  }
  for (const name of readdirSync(join(GATE_DIR, "cases")).filter((n) => n.endsWith(".json")).sort()) targets.push({ file: `fixtures/native-observation/assumed-sets/cases/${name}`, corpus: "cases" });
  return targets;
}

export function buildAssumedGate(context: GateContext): Gate {
  const expected: Expected = {};
  const legality: Record<string, LegalityOutcome> = {};
  const declared: Record<string, boolean> = {};
  for (const { file, corpus } of channelTargets()) {
    for (const seat of ["p1", "p2"]) {
      const { lines } = readBattle({ view: "assumed-sets", root: ROOT, corpus, file, seat });
      const list: [number, string][] = [];
      for (const record of assumedGateRecords(context, seat, lines)) {
        list.push([record.index, digest({ index: record.index, value: record.value })]);
        record.traces.forEach((traced, n) => {
          let round = 0;
          for (const r of traced.rounds) {
            if (r.kind === "legality") {
              const key = legalityKey(GOLDEN_FORMAT, context.engine.commit, r.set);
              legality[key] ??= legalityOutcome(context.engine, GOLDEN_FORMAT, r.set);
            } else {
              declared[`${file}|${seat}|${record.index}|${record.slots[n] as string}|${round++}`] = r.blocked;
            }
          }
        });
      }
      expected[`${file}|${seat}`] = list;
    }
  }
  const sorted = (table: Record<string, unknown>): string[] => Object.keys(table).sort();
  return {
    expected,
    answers: { data_class: "synthetic", legality: Object.fromEntries(sorted(legality).map((k) => [k, legality[k] as LegalityOutcome])), declared: Object.fromEntries(sorted(declared).map((k) => [k, declared[k] as boolean])) },
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const gate = buildAssumedGate(gateContext());
  writeFileSync(join(GATE_DIR, "expected.json"), `${JSON.stringify({ data_class: "synthetic", records: gate.expected })}\n`);
  writeFileSync(join(GATE_DIR, "answers.json"), `${JSON.stringify(gate.answers)}\n`);
  console.log(`wrote ${Object.keys(gate.expected).length} jobs, ${Object.keys(gate.answers.legality).length} legality answers, ${Object.keys(gate.answers.declared).length} declared answers`);
}
