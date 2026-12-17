// Spike (never merged): run one engine build's TeamValidator over a collected team file for several formats.
//   SHOWDOWN_DIR=... node spike/md-revalidate/validate.ts TEAMS.jsonl OUT.json FORMAT...
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { loadEngine } from "../../packages/showdown-bridge/src/engine.ts";
import { importPaste, validateTeam } from "../../packages/showdown-bridge/src/teams.ts";
import type { ResolvedFormat } from "../../packages/showdown-bridge/src/formats.ts";

const [teamsArg, outArg, ...formats] = process.argv.slice(2);
const teamsFile = teamsArg ?? "teams.jsonl";
const out = outArg ?? "out.json";
const dir = (process.env.SHOWDOWN_DIR ?? "");
const head = execFileSync("git", ["-C", dir, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
const engine = loadEngine(dir, head);
const teams = readFileSync(teamsFile, "utf8").split("\n").filter((l) => l.trim() !== "").map((l) => JSON.parse(l) as { source: string; id: string; paste: string });

// The reason is the validator's first message with the Pokemon's own name and nickname removed.
const reasonOf = (p: string): string => p.replace(/^[^']*'s /, "").replace(/^\S+ /, (m) => m);
interface Cell { total: number; refused: number; reasons: Record<string, number>; examples: Record<string, string[]>; }
const result: Record<string, { engine_commit: string; formats: Record<string, Record<string, Cell>> }> = {};
const res: Record<string, Record<string, Cell>> = {};
for (const formatId of formats) {
  const exists = engine.sim.Dex.formats.get(formatId).exists;
  const bySource: Record<string, Cell> = {};
  for (const t of teams) {
    const cell = (bySource[t.source] ??= { total: 0, refused: 0, reasons: {}, examples: {} });
    cell.total++;
    if (!exists) { cell.refused++; cell.reasons["format does not exist"] = (cell.reasons["format does not exist"] ?? 0) + 1; continue; }
    let problems: string[];
    try {
      const team = importPaste(engine, t.paste);
      problems = validateTeam(engine, { formatId } as unknown as ResolvedFormat, team).problems;
    } catch (e) {
      problems = [`threw: ${(e as Error).message.slice(0, 120)}`];
    }
    if (problems.length === 0) continue;
    cell.refused++;
    for (const r of new Set(problems.map(reasonOf))) {
      cell.reasons[r] = (cell.reasons[r] ?? 0) + 1;
      const ex = (cell.examples[r] ??= []);
      if (ex.length < 3) ex.push(t.id);
    }
  }
  res[formatId] = bySource;
}
result[head] = { engine_commit: head, formats: res };
writeFileSync(out, JSON.stringify(result[head], null, 2));
console.log(head, Object.entries(res).map(([f, s]) => `${f}: ${Object.entries(s).map(([k, c]) => `${k} ${c.refused}/${c.total}`).join(", ")}`).join(" | "));
