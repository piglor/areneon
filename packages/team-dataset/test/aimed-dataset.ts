// A team dataset of given teams in the committed layout, for a test that needs a run to draw from exactly those teams. It is the manifest of the
// committed fixture dataset with other records and quotas, written to a scratch directory and read back by `readDataset`, which checks every record.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { canonicalTeamHash, type Engine, importPaste, jcs, type PokemonSet, recordHash, teamHash, type TeamDatasetManifest, type TeamRecord } from "@areneon/showdown-bridge";
import { HASHES_FILE, hashIndex, MANIFEST_FILE, teamsFile } from "../src/dataset-reader.ts";
import { DATASETS_DIR, loadFixtureInputs } from "../src/fixtures.ts";
import { cellOf, labelTeam } from "../src/labeller.ts";

/** Writes the dataset to `dir`: `dev` is what a run trains on, and a dataset has at least one `validation` team, which it does not. */
export function writeAimedDataset(engine: Engine, format_id: string, dir: string, teams: { dev: readonly PokemonSet[][]; validation: readonly PokemonSet[][] }): void {
  const { labelSet } = loadFixtureInputs(engine, format_id);
  const { merged_cells: _merged, ...source } = JSON.parse(readFileSync(join(DATASETS_DIR(format_id), "fixtures-v1", MANIFEST_FILE), "utf8")) as TeamDatasetManifest;
  const dataset_id = "aimed-v1";
  const recordsOf = (split: "dev" | "validation"): TeamRecord[] =>
    teams[split].map((sets, index) => {
      const paste = engine.sim.Teams.export(sets as never);
      const read = importPaste(engine, paste);
      return {
        schema_version: 1,
        data_class: "synthetic",
        team_hash: teamHash(read),
        canonical_team_hash: canonicalTeamHash(read),
        paste,
        origin: { dataset_id, split, index, draw_counter: index },
        label_set_hash: recordHash(labelSet as never),
        labels: labelTeam(labelSet, read),
      } as TeamRecord;
    });
  const splits = { dev: recordsOf("dev"), validation: recordsOf("validation") };
  const manifest = {
    ...source,
    dataset_id,
    plan_id: dataset_id,
    splits: (["dev", "validation"] as const).map((split) => {
      const quotas = new Map<number, number>();
      for (const record of splits[split]) quotas.set(cellOf(labelSet, record.labels), (quotas.get(cellOf(labelSet, record.labels)) ?? 0) + 1);
      return { split, teams: splits[split].length, cells: [...quotas].sort(([a], [b]) => a - b).map(([stratum, quota]) => ({ stratum, quota, pilot_hits: quota })) };
    }),
  } as TeamDatasetManifest;
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, MANIFEST_FILE), JSON.stringify(manifest));
  for (const split of ["dev", "validation"] as const) writeFileSync(join(dir, teamsFile(split)), splits[split].map((record) => `${jcs(record as never)}\n`).join(""));
  writeFileSync(join(dir, HASHES_FILE), JSON.stringify(hashIndex(manifest, splits)));
}
