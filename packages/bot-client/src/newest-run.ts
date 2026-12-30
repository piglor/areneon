// The training run a person most likely means when they name none: the one that finished a generation last.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

/** When the run last finished a generation of a network for `format`, or undefined if `dir` is no such run. */
function finishedAt(dir: string, format: string): number | undefined {
  try {
    if ((JSON.parse(readFileSync(join(dir, "run-config.json"), "utf8")) as { format_id?: unknown }).format_id !== format) return undefined;
    const last = readdirSync(join(dir, "generations")).filter((name) => /^g\d{6}$/.test(name)).sort().reverse();
    for (const name of last) {
      const manifest = statSync(join(dir, "generations", name, "manifest.json"), { throwIfNoEntry: false });
      if (manifest !== undefined) return manifest.mtimeMs;
    }
  } catch {
    // Not a run, or one that cannot be read: another one is looked for.
  }
  return undefined;
}

/** The run directly below `root` that finished a generation for `format` last. Undefined if there is none. */
export function newestRun(root: string, format: string): string | undefined {
  let names: string[];
  try {
    names = readdirSync(root).sort();
  } catch {
    return undefined;
  }
  const runs = names.map((name) => join(root, name)).map((dir) => ({ dir, at: finishedAt(dir, format) ?? -1 })).filter(({ at }) => at >= 0);
  return runs.sort((a, b) => b.at - a.at)[0]?.dir;
}
