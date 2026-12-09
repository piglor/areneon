// The build record of the native module (`make ninjask` and the native-module artifact write `build.json` in the module's root directory, the one that
// holds `python/`, `data/` and `target/release/ninjask-probe`): built from the named fork commit, from a clean checkout. Shared by the campaign CLI
// (the native module) and the native probe backend's composition root (the probe binary), so a binary that is not the pinned, clean build never starts.
import { readFileSync } from "node:fs";
import { join } from "node:path";

/** What is wrong with the build record in `root` for the fork commit `fork`, as a rule sentence, or null when it is the clean build of that commit. */
export function buildRecordProblem(root: string, fork: string): string | null {
  let record: { fork_commit?: unknown; fork_clean?: unknown };
  try {
    record = JSON.parse(readFileSync(join(root, "build.json"), "utf8")) as typeof record;
  } catch {
    return "has no build record (build.json beside it): rebuild it with `make ninjask`";
  }
  if (record === null || record.fork_commit !== fork) return "was built from another commit than the pinned fork commit";
  if (record.fork_clean !== true) return "was built from a fork checkout with uncommitted changes";
  return null;
}
