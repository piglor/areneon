// Spike (never merged): collect every team to revalidate into one JSON Lines file {source, id, paste}.
//   node spike/md-revalidate/collect.ts OUT.jsonl SOURCE=DIR_OR_FILE...
// A directory is read for *.txt (id = file name) and every *.jsonl whose lines hold `paste` (id = canonical_team_hash).
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [out, ...specs] = process.argv.slice(2);
const lines: string[] = [];
const counts: Record<string, number> = {};
function add(source: string, id: string, paste: string): void {
  lines.push(JSON.stringify({ source, id, paste }));
  counts[source] = (counts[source] ?? 0) + 1;
}
function walk(source: string, path: string): void {
  if (statSync(path).isDirectory()) {
    for (const name of readdirSync(path).sort()) walk(source, join(path, name));
    return;
  }
  if (path.endsWith(".txt") && !path.endsWith("NOTICE.txt") && !path.includes("README")) {
    add(source, path.split("/").slice(-2).join("/"), readFileSync(path, "utf8"));
  } else if (path.endsWith(".jsonl")) {
    for (const line of readFileSync(path, "utf8").split("\n")) {
      if (line.trim() === "") continue;
      const rec = JSON.parse(line) as { paste?: string; canonical_team_hash?: string; data_class?: string };
      if (typeof rec.paste !== "string") continue;
      if (rec.data_class !== undefined && rec.data_class !== "synthetic") throw new Error("a record is not synthetic");
      add(source, rec.canonical_team_hash ?? "no-hash", rec.paste);
    }
  }
}
for (const spec of specs) {
  const i = spec.indexOf("=");
  walk(spec.slice(0, i), spec.slice(i + 1));
}
writeFileSync(out, `${lines.join("\n")}\n`);
console.log(JSON.stringify(counts));
