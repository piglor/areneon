// THROWAWAY: rebuilds the dumped Episodes' blocks in one thread, with the variants named, and prints its CPU time and the blocks' hash.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { createSheetService, type SheetRequest } from "../src/sheet-service.ts";
import { trial, type TrainingRunConfig } from "@areneon/showdown-bridge";

const [dir, names = ""] = process.argv.slice(2) as [string, string?];
(globalThis as { trialVariant?: Record<string, boolean> }).trialVariant = Object.fromEntries(names.split(",").map((n) => [n, true]));
const files = readdirSync(dir).filter((f) => f.endsWith(".jsonl")).sort();
const all = files.map((f) => readFileSync(`${dir}/${f}`, "utf8").trim().split("\n").map((l) => JSON.parse(l) as unknown));
const service = createSheetService({ config: all[0]?.[0] as TrainingRunConfig });
const requests = all.flatMap((lines) => lines.slice(1) as SheetRequest[]);
const warm = 150;
const hash = createHash("sha256");
let blocks = 0;
let from = process.threadCpuUsage();
requests.forEach((request, i) => {
  if (i === warm) from = process.threadCpuUsage();
  const answer = service.answer({ ...request, generation: 1 });
  if ("defect" in answer) throw new Error(answer.defect);
  hash.update(JSON.stringify([answer.built.blocks, answer.built.counts]));
  if (i >= warm) blocks += answer.built.blocks.length;
});
const used = process.threadCpuUsage(from);
console.log("REBUILD", JSON.stringify({ variant: names, episodes: requests.length, blocks, ms_per_block: Number(((used.user + used.system) / 1000 / blocks).toFixed(3)), hash: hash.digest("hex").slice(0, 16), ...(process.env.TRIAL_COUNT === undefined ? {} : { counts: trial() }) }));
