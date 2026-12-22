// What the generation router screens an opponent_sheet run with: the belief's data of the run's format, and nothing for a run that reads no blocks.
import { GOLDEN_FORMAT, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { sheetEntities } from "@areneon/native-engine-bridge";
import { sheetRouteData } from "../src/native-sheet-route.ts";

const configWith = (options: unknown): TrainingRunConfig => ({ format_id: GOLDEN_FORMAT, model: { encoder: { options } } }) as unknown as TrainingRunConfig;

describe("sheetRouteData", () => {
  it("is absent for a run whose encoder does not name opponent_sheet", () => {
    expect(sheetRouteData(configWith(undefined))).toBeUndefined();
    expect(sheetRouteData(configWith({}))).toBeUndefined();
  });

  it("reads the belief's prior and the team vocabulary for a run that does", () => {
    const data = sheetRouteData(configWith({ opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: "5".repeat(64) } }));
    expect(data?.prior.species.length).toBeGreaterThan(10);
    expect(data?.vocabulary.roster.length).toBeGreaterThan(10);
    const set = { name: "", species: data?.vocabulary.roster[0]?.id ?? "", item: "", ability: "", moves: [] as string[], nature: "", gender: "", evs: {}, ivs: {}, level: 50 };
    expect(sheetEntities([set] as never, [set] as never, data as never).some((e) => e.startsWith("species:"))).toBe(true);
  });
});
