import { readFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { describe, expect, it } from "vitest";
import { battleDocument, FIELD_STATE_SETS, REFUSED_STATUS_FILES, rowsReference } from "../scripts/native-rows-ref.ts";
import { GOLDEN_DIR } from "../src/golden.ts";
import { playRandomBattle, type RandomBattleFile, randomBattleFile } from "../src/random-corpus.ts";
import { engine } from "./damage-aware-support.ts";

// Seeded random-legal battles (scripts/capture-refused-status-battles.ts) with a foe whose status the probe refuses: a
// Regice that is burnt although it holds a Lum Berry, because Unnerve keeps the berry from being eaten, and a Raichu that
// sleeps in the Electric Terrain of its own Mega Evolution. The Rust gate of the damage rows reads the same games.
type Row = { kind: string; target: number };
type Rec = { index: number; value?: Record<string, { rows: Row[] }>; refusal?: { message: string } };

describe.each(REFUSED_STATUS_FILES)("a battle with a foe whose status the probe refuses: %s", (file) => {
  const committed = JSON.parse(readFileSync(join(GOLDEN_DIR, basename(dirname(file)), "battle.json"), "utf8")) as RandomBattleFile;

  it("re-plays to the same channels", async () => {
    const { id, seed, actor_seeds, teams } = committed;
    const record = await playRandomBattle(engine, { id, seed, actor_seeds, teams });
    expect(randomBattleFile({ id, seed, actor_seeds, teams }, record)).toEqual(committed);
    expect(record.forfeit).toBeUndefined();
  }, 60_000);

  it("stops the older damage rows, and the rows of the state on the field go on to the last request", async () => {
    const document = battleDocument(file);
    const older = (await rowsReference(file, "p1", document)).records as Rec[];
    const now = (await rowsReference(file, "p1", document, undefined, undefined, FIELD_STATE_SETS)).records as Rec[];
    const refused = older.at(-1) as Rec;
    expect(refused.refusal?.message).toBe("no legal assumed opponent set could be built");
    expect(now.length).toBeGreaterThan(older.length);
    expect(now.every((record) => record.refusal === undefined)).toBe(true);
    const rows = now.find(({ index }) => index === refused.index)?.value?.["probe-damage/4"]?.rows as Row[];
    expect(rows.some(({ kind }) => kind === "unsupported")).toBe(true);
    // The other foe keeps its numbers.
    expect(rows.some(({ kind }) => kind === "computed")).toBe(true);
  }, 120_000);
});
