// Teams of a dataset for the worker profile: packed lines and the sets, in pool order.
import { writeFileSync } from "node:fs";
import { ACTIVE_FORMAT, loadEngine } from "../packages/showdown-bridge/src/index.ts";
import { freshPool } from "../packages/team-dataset/src/differential-native-fresh.ts";
const [dir, count, packed, sets] = process.argv.slice(2) as [string, string, string, string];
const engine = loadEngine();
const teams = freshPool(engine, ACTIVE_FORMAT, `dataset:${dir}`).teams.slice(0, Number(count));
writeFileSync(packed, teams.map((t) => (engine.sim.Teams as unknown as { pack(t: unknown): string }).pack(t)).join("\n") + "\n");
writeFileSync(sets, JSON.stringify(teams));
console.log(teams.length);
