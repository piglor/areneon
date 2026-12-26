// THROWAWAY: CONFIG GENERATION GAME: the plan entry and its two synthetic teams.
import { readFileSync } from "node:fs";
import { loadEngine, planGeneration, poolShape, readTrainingRunConfig } from "@areneon/showdown-bridge";
import { datasetTeamPool } from "../src/loop-pool.ts";
const [path = "", generation = "", game = ""] = process.argv.slice(2);
const config = readTrainingRunConfig(JSON.parse(readFileSync(path, "utf8")));
const pool = datasetTeamPool(loadEngine(`${process.cwd()}/vendor/pokemon-showdown`), config);
const plan = planGeneration(config, Number(generation), poolShape(pool));
const entry = plan.find((e) => e.game === Number(game));
if (entry === undefined) throw new Error("no such game");
console.log(JSON.stringify(entry));
for (const side of ["p1", "p2"] as const) for (const mon of pool.teams[entry.teams[side]] ?? []) console.log(side, mon.species, "|", mon.item, "|", mon.ability, "|", mon.moves.join(", "), "|", JSON.stringify(mon.evs), mon.nature);
