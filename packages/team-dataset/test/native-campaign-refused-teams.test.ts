// The verdict file one process writes for the others: read back exactly, and refused when anything it depends on is another.
import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type Json, sha256Jcs } from "@areneon/differential";
import { describe, expect, it } from "vitest";
import { readRefusedTeams, type RefusalBasis, RefusedTeamsError, writeRefusedTeams } from "../src/native-campaign-refused-teams.ts";

const BASIS: RefusalBasis = {
  showdown_commit: "1".repeat(40),
  fork_commit: "2".repeat(40),
  native_sha256: "3".repeat(64),
  server_sha256: "4".repeat(64),
  format_id: "a-format",
  dataset_hash: "5".repeat(64),
  pool_hash: "6".repeat(64),
};
const VERDICTS = [null, { kind: "item" as const, id: "mirrorherb", entity: "item:mirrorherb" }, null, { kind: "ability" as const, id: "illusion", entity: "ability:illusion" }];

function written(): { dir: string; file: string; found: Record<string, unknown> } {
  const dir = mkdtempSync(join(tmpdir(), "refused-"));
  const file = join(dir, "sub", "refused.json");
  writeRefusedTeams(file, BASIS, VERDICTS);
  return { dir, file, found: JSON.parse(readFileSync(file, "utf8")) as Record<string, unknown> };
}

/** The file with changes and a hash that fits them: what another writer, not a damaged disk, would leave. */
function rewritten(changes: Record<string, unknown>): string {
  const { file, found } = written();
  // what is undefined is absent, as JSON writes it
  const { sha256: _, ...body } = JSON.parse(JSON.stringify({ ...found, ...changes })) as Record<string, unknown>;
  writeFileSync(file, JSON.stringify({ ...body, sha256: sha256Jcs(body as unknown as Json) }));
  return file;
}

describe("the file of refused teams", () => {
  it("gives back the verdict on every team, and leaves no half-written file", () => {
    const { dir, file } = written();
    expect(readRefusedTeams(file, BASIS, 4)).toEqual(VERDICTS);
    expect(readdirSync(join(dir, "sub"))).toEqual(["refused.json"]);
  });

  it.each(Object.keys(BASIS) as (keyof RefusalBasis)[])("is refused when the %s is another", (name) => {
    const { file } = written();
    expect(() => readRefusedTeams(file, { ...BASIS, [name]: "other" }, 4)).toThrow(new RefusedTeamsError(`the file of refused teams was made with another ${name}`));
  });

  it("is refused when it is damaged, cut short or missing", () => {
    const { file } = written();
    const text = readFileSync(file, "utf8");
    writeFileSync(file, text.replace("mirrorherb", "leftovers"));
    expect(() => readRefusedTeams(file, BASIS, 4)).toThrow("damaged");
    writeFileSync(file, text.slice(0, 50));
    expect(() => readRefusedTeams(file, BASIS, 4)).toThrow("cannot be read");
    expect(() => readRefusedTeams(`${file}.none`, BASIS, 4)).toThrow("cannot be read");
  });

  it.each([
    ["another format", { format: "refused-teams/0" }, "not of the format"],
    ["another number of teams", { teams: 5 }, "another pool or basis"],
    ["something more in its basis", { basis: { ...BASIS, more: "x" } }, "another pool or basis"],
    ["no basis", { basis: undefined }, "made with another showdown_commit"],
    ["no list of refused teams", { refused: undefined }, "a team that the pool does not have"],
    ["a team beyond the pool", { refused: [{ team: 4, kind: "item", id: "x" }] }, "a team that the pool does not have"],
  ])("is refused with %s, although its hash fits", (_, changes, message) => {
    expect(() => readRefusedTeams(rewritten(changes), BASIS, 4)).toThrow(message);
  });
});
