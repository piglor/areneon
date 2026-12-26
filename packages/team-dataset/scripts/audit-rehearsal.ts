// THROWAWAY: plays games on the installed native module with random picks (no network) through the real generation code, its writers and the digest
// service, with the audit's dump on. node audit-rehearsal.ts OUT KEY GAMES [generation]
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { newStanding } from "@areneon/native-engine-bridge";
import { dumpRequest, loadEngine, readTrainingRunConfig, resolveFormat, sheetSetup } from "@areneon/showdown-bridge";
import { readerSha256 } from "../../public-state/src/index.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { datasetTeamPool } from "../src/loop-pool.ts";
import { processDigestPort } from "../src/native-audit-port.ts";
import { playNativeGeneration } from "../src/native-generation.ts";
import { nativeSheetConfig } from "../src/native-sheet-config.ts";
import { parseWaveEvent, waveBackend, type WaveEvent, type WaveHost } from "../src/native-wave-host.ts";
import { waveSampling } from "../src/native-run.ts";
import { classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";

const ROOT = resolve(import.meta.dirname, "../../..");
const [out = "", key = "", games = "8", generation = "3"] = process.argv.slice(2);
const python = process.env.PYTHON as string;
const engine = loadEngine(join(ROOT, "vendor/pokemon-showdown"));
const raw = JSON.parse(readFileSync(join(ROOT, "config/training/colab-speed-test-inputs.json"), "utf8"));
const factory = (context: Parameters<typeof createBeliefFeatures>[0]) => createBeliefFeatures(context);
raw.model.encoder.options.opponent_sheet.feature_set_hash = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, raw.format_id).manifest }).features_hash;
raw.seeds.run_key = key;
raw.generation.games = Number(games);
raw.generation.baseline_games = [];
const config = readTrainingRunConfig(raw);
mkdirSync(join(out, "service"), { recursive: true });
writeFileSync(join(out, "config.json"), JSON.stringify(raw));
writeFileSync(join(out, "service/encoder-config.json"), JSON.stringify({ ...raw.model.encoder, sheet: nativeSheetConfig(engine, config) }));
const everyTeam = datasetTeamPool(engine, config);
// TRAP=1: only teams with a Mega that traces, and teams with a Gengar-Mega.
const holds = (name: string) => everyTeam.teams.flatMap((team, i) => (team.some((mon) => mon.item.toLowerCase() === name) ? [i] : [])).slice(0, 12);
// TEAMS=a,b: only these teams of the pool.
// SOURCE=NAME: a move or an ability that changes abilities: teams with a Gengar-Mega (first those that also hold it), and teams with another Mega and it.
const source = process.env.SOURCE;
const having = (test: (team: (typeof everyTeam.teams)[number]) => boolean) => everyTeam.teams.flatMap((team, i) => (test(team) ? [i] : []));
type Mon = (typeof everyTeam.teams)[number][number];
const gives = (mon: Mon) => mon.ability === source || mon.moves.includes(source as string);
const gengar = (mon: Mon) => mon.item === "Gengarite";
const other = (mon: Mon) => /ite( [XYZ])?$/.test(mon.item) && !gengar(mon) && mon.item !== "Eviolite";
const chosenTeams = source === undefined ? undefined : [
  ...[...having((t) => t.some(gengar) && t.some(gives)), ...having((t) => t.some(gengar) && !t.some(gives))].slice(0, 8),
  ...having((t) => t.some(other) && t.some(gives) && !t.some(gengar)).slice(0, 8),
];
const some = chosenTeams !== undefined ? chosenTeams : process.env.TEAMS !== undefined ? process.env.TEAMS.split(",").map(Number) : process.env.TRAP === undefined ? undefined : [...holds("alakazite"), ...holds("gengarite")];
const pool = some === undefined ? everyTeam : { ...everyTeam, teams: some.map((i) => everyTeam.teams[i] as (typeof everyTeam.teams)[number]), hashes: some.map((i) => everyTeam.hashes[i] as string) };
const TEAM = entitiesOf(traceNamed("x"));
const ledger = ledgerOf([{ count: 60, entities: TEAM }]);
const POLICY = `policy:${"c".repeat(64)}`;
const host: WaveHost = {
  async *play(request): AsyncGenerator<WaveEvent> {
    dumpRequest([request], join(out, "service"));
    writeFileSync(join(out, "request.json"), JSON.stringify(request));
    const child = spawn(process.env.PLAYER ?? python, [join(ROOT, "scripts/audit_random_play.py"), out], { stdio: ["ignore", "pipe", "inherit"] });
    let n = 0;
    for await (const line of createInterface({ input: child.stdout })) {
      n++;
      yield parseWaveEvent({ kind: "record", record: JSON.parse(line) });
    }
    yield { kind: "done", games: n };
  },
  close: () => Promise.resolve(),
};
const port = processDigestPort({ command: python, args: ["-m", "areneon_ml.loop.digest_service", "--config", join(out, "config.json"), "--engine-data", join(ROOT, "fixtures/showdown/gen9championsvgc2026regmd/engine-data-2.json")] });
const refuse = (): never => {
  throw new Error("not asked in this rehearsal");
};
const setup = sheetSetup(engine, config, factory);
try {
  const ran = await playNativeGeneration({
    options: { engine, config, generation: Number(generation), policy_id: POLICY, client: { beginGame: () => Promise.resolve(), ask: refuse, sheetSource: (setup as NonNullable<typeof setup>).statement } as never, pool, sheet: (setup as NonNullable<typeof setup>).setup },
    routed_policy_id: `policy:${"d".repeat(64)}`,
    out: join(out, "play"),
    standing: newStanding(ledger),
    backend: waveBackend({
      host, engine, format_id: config.format_id, teams: pool.teams, max_turns: config.generation.max_turns, backend_commit: raw.generation.backends[0].backend_commit, policy_id: POLICY, threads: 1, team_hashes: pool.hashes,
      sampling: waveSampling(config), inference_env_path: join(out, "play/inference-env.json"), open_format: raw.sheet_regimes.open_format, natural: refuse, forced: refuse,
    }),
    forms: { forms: [] } as never,
    classes,
    writers: 1,
    route: (plan) => new Set(plan.map((e) => e.game)),
    entities: () => TEAM,
    now: () => 1_800_000_000,
    shadow: () => Promise.resolve(null) as never,
    audit: { mode: "full", digest: port.digest },
  });
  console.log(JSON.stringify({ audit: ran.summary.tensor_audit, sheets: ran.summary.sheet_blocks, native: ran.summary.native }));
} catch (error) {
  console.log(`ended: ${(error as Error).message}`);
} finally {
  await port.close();
}
