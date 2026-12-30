// The native damage-aware seat's admission corpus and verdict (ADR-032 step L4b-2b-ii, ADR-031 `admission/1`, #1588). Never part of a
// training run. Three modes:
//
//   node packages/team-dataset/scripts/differential-native-seat.ts record --backend-commit SHA --shard K/S --decisions N --out SHARD.json
//       one shard of the fresh corpus: battles K, K+S, ... of the backend version's fresh draw, played by the TypeScript damage-aware@v3
//       actor, until the shard holds N decisions; the shard holds every probe answer and legality outcome the actor met.
//   node packages/team-dataset/scripts/differential-native-seat.ts verify --backend-commit SHA --probe-commit SHA --showdown-commit SHA --ledger LEDGER.jsonl --record RECORD.json
//       read the Rust example's record (`native_seat_admission`): hash, backend version, fresh draw, verdict; exit 1 unless admitted. A record that
//       names the tables its seat read is held to this checkout's.
//   node packages/team-dataset/scripts/differential-native-seat.ts tables
//       print the hash of the tables the seat reads in this checkout (`seat_tables_sha256` of a record).
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { readFileSync, writeFileSync } from "node:fs";
import { loadEngine, loadRulesSnapshot, goldenTeamVocabulary } from "@areneon/showdown-bridge";
import { datasetHash, readDataset } from "../src/dataset-reader.ts";
import { loadFixtureInputs } from "../src/fixtures.ts";
import { datasetPoolDetail } from "../src/loop-pool.ts";
import { ADMISSION_FLOOR, readSeatAdmission, recordFreshShard, seatDifferences, seatTablesSha256, shardText } from "../src/differential-native-seat.ts";

const FORMAT = ACTIVE_FORMAT;
const ROOT = new URL("../../..", import.meta.url).pathname;
const args = process.argv.slice(2);
const flag = (name: string): string => {
  const i = args.indexOf(`--${name}`);
  const value = i < 0 ? undefined : args[i + 1];
  if (value === undefined) {
    console.error(`native-seat-admission: --${name} is required`);
    process.exit(2);
  }
  return value;
};

if (args[0] === "record") {
  const engine = loadEngine();
  const dir = new URL(`../../../fixtures/teams/${ACTIVE_FORMAT}/datasets/fixtures-v1/`, import.meta.url).pathname;
  const dataset = readDataset(dir, loadFixtureInputs(engine, FORMAT, dir));
  const pool = datasetPoolDetail(engine, { format_id: FORMAT, team_dataset: { path: dir, dataset_hash: datasetHash(dataset) }, generation: { excluded_abilities: ["Illusion"] } } as never).pool;
  const [index, of] = flag("shard").split("/").map(Number) as [number, number];
  const shard = await recordFreshShard({ engine, vocabulary: goldenTeamVocabulary(), snapshot: loadRulesSnapshot(engine.commit), pool, backend_commit: flag("backend-commit"), shard: { index, of }, decisions: Number(flag("decisions")), max_turns: 100 });
  writeFileSync(flag("out"), shardText(shard));
  console.error(`shard ${index}/${of}: ${shard.games.length} games`);
} else if (args[0] === "verify") {
  const r = readSeatAdmission(readFileSync(flag("record"), "utf8"), { backend_commit: flag("backend-commit"), probe_commit: flag("probe-commit"), showdown_commit: flag("showdown-commit"), ledger: readFileSync(flag("ledger"), "utf8"), seat_tables: seatTablesSha256(ROOT), ...(args.includes("--forms") ? { form_table: readFileSync(flag("forms"), "utf8") } : {}) });
  console.log(`decisions ${r.decisions} (floor ${ADMISSION_FLOOR}), differences ${seatDifferences(r)}, admitted ${r.admitted}`);
  process.exit(r.admitted ? 0 : 1);
} else if (args[0] === "tables") {
  console.log(seatTablesSha256(ROOT));
} else {
  console.error("usage: differential-native-seat.ts record|verify|tables ...");
  process.exit(2);
}
