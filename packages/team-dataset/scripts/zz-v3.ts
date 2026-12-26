/* eslint-disable @typescript-eslint/no-explicit-any */

import { writeFileSync } from "node:fs";
import { interpretChannel } from "../../public-state/src/index.ts";
import { loadEngine, loadRulesSnapshot } from "../../showdown-bridge/src/index.ts";
import { goldenTeamVocabulary, GOLDEN_FORMAT } from "../../showdown-bridge/src/golden.ts";
import { loadDamageAwareConfig } from "../../showdown-bridge/src/damage-aware-config.ts";
import { loadMechanicsConfig } from "../../showdown-bridge/src/mechanics-config.ts";
import { terrainIds } from "../../showdown-bridge/src/candidate-features.ts";
import { newRecordedInto, playRecorded, recordedTables } from "../../showdown-bridge/src/zz-games.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { FRESH_MIXES, freshSpec } from "../src/differential-battle.ts";
const engine = loadEngine(), vocabulary = goldenTeamVocabulary(), T = [...terrainIds(engine, GOLDEN_FORMAT)];
const ctx = { engine, vocabulary, snapshot: loadRulesSnapshot(engine.commit), config: loadDamageAwareConfig("v3", vocabulary), mechanics: loadMechanicsConfig(GOLDEN_FORMAT) } as any;
const pool = armPoolDetail(engine, process.env.DATASET as string).pool; const into = newRecordedInto(); const games: any[] = [];
const setter = (t: any[]) => t.some((m) => /Surge$/.test(m.ability) || m.moves.some((x: string) => / Terrain$/.test(x)));
const aimed = { ...pool, teams: pool.teams.filter((t: any) => setter(t)) }; console.error("setter teams", aimed.teams.length, "of", pool.teams.length);
let wrong = 0, decisions = 0; const t0 = Date.now();
const one = async (name: string, seed: string, from: any, i: number, keep: boolean) => {
  const mix = FRESH_MIXES[i % FRESH_MIXES.length];
  for (const seat of ["p1", "p2"] as const) {
    const spec = freshSpec(seed, from, i, GOLDEN_FORMAT, 100, FRESH_MIXES) as any; // new actors for each seat's play
    const tmp = newRecordedInto();
    const g = await playRecorded(ctx, tmp, { corpus: name, battle: `${i}-${mix}`, pair: null, seat, opponent: "own", seed: spec.seed, teams: spec.teams, actor_seeds: { p1: 0, p2: 0 }, plays: spec.actors }, 100);
    let bad = 0;
    for (const d of g.decisions) { if (d.phase !== "move") continue; const lines = g.channel.slice(0, d.channel_len);
      const a = (interpretChannel(seat, lines).frames.at(-1) as any).state, b = (interpretChannel(seat, lines, { terrains: T } as never).frames.at(-1) as any).state;
      if ((a.field_conditions.find((x: string) => T.includes(x)) ?? null) !== b.terrain) bad++; }
    if (bad === 0 && !keep) continue;
    wrong += bad; decisions += g.decisions.length; games.push(g); for (const k of ["legality", "probe", "own"] as const) for (const [a, b] of tmp[k] as Map<string, any>) (into[k] as Map<string, any>).set(a, b);
    console.error(name, i, seat, "decisions", g.decisions.length, "wrong terrain", bad, Math.round((Date.now() - t0) / 1000) + "s");
  }
};
for (const i of [182, 574, 785]) await one("plain", "reader-terrain-1", pool, i, true);
for (let i = 0; i < 4000 && games.length < 6 + 24 && Date.now() - t0 < 420_000; i++) await one("aimed", "reader-terrain-2", aimed, i, false);
const { legality, probe } = recordedTables(ctx, into);
writeFileSync(process.argv[2] as string, JSON.stringify({ schema_version: 1, kind: "damage-aware-games", data_class: "synthetic", policy_id: "damage-aware@v3", format_id: GOLDEN_FORMAT, engine_commit: engine.commit, max_turns: 100, games, legality, probe }));
console.log(JSON.stringify({ games: games.length, decisions, scored: games.reduce((n, g) => n + g.counts.scored_decisions, 0), wrong, probe: Object.keys(probe).length })); process.exit(0);
