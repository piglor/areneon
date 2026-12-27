// The snapshot of public tournament teams (`docs/public-teams.md`):
//   node packages/team-dataset/scripts/public-teams.ts build --intake FILE [--usage-table FILE] [--root DIR]
//   node packages/team-dataset/scripts/public-teams.ts report --snapshot HASH --format ID [--root DIR]
// Both print hashes and counts, never a team. --root is `.tmp/public-teams` when it is not given.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { exportTeamVocabulary, loadEngine, readUsageWeightTable, usageTableHash } from "@areneon/showdown-bridge";
import { PublicTeamRefusal, readPublicTeams, reportOf } from "../src/public-teams.ts";
import { buildPublicTeams, readIntake, writePublicTeams } from "../src/public-teams-build.ts";

class UsageError extends Error {}

try {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: { intake: { type: "string" }, "usage-table": { type: "string" }, root: { type: "string", default: ".tmp/public-teams" }, snapshot: { type: "string" }, format: { type: "string" } },
    strict: true,
  });
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const today = new Date().toISOString().slice(0, 10);
  const report = (snapshot_hash: string, format_id: string) => reportOf(readPublicTeams({ engine, format_id, root: values.root, snapshot_hash, today }));
  if (positionals.join() === "build" && values.intake !== undefined) {
    const intake = readIntake(JSON.parse(readFileSync(values.intake, "utf8")), today);
    const vocabulary = exportTeamVocabulary(engine, intake.format_id);
    const table = values["usage-table"] === undefined ? undefined : readUsageWeightTable(JSON.parse(readFileSync(values["usage-table"], "utf8")), vocabulary);
    const built = buildPublicTeams({ engine, intake, ...(table === undefined ? {} : { usage: { table, hash: usageTableHash(table), vocabulary } }) });
    writePublicTeams(values.root, built);
    // read back from the disk: what is reported is what a run will read
    console.log(JSON.stringify({ ...report(built.snapshot_hash, intake.format_id), left_out: built.left_out }, null, 2));
  } else if (positionals.join() === "report" && values.snapshot !== undefined && values.format !== undefined) {
    console.log(JSON.stringify(report(values.snapshot, values.format), null, 2));
  } else throw new UsageError("give `build --intake FILE` or `report --snapshot HASH --format ID`");
} catch (error) {
  // Only the fixed words of this command's own refusals are shown: another error, such as one of JSON, can quote the file.
  console.error(error instanceof PublicTeamRefusal ? error.message : `public-teams: ${error instanceof UsageError ? error.message : error instanceof SyntaxError ? "a file is not JSON" : "failed; the reason is withheld because it can name a team"}`);
  process.exitCode = 1;
}
