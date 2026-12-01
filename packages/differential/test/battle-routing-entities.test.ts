// The entities a game is routed on (ADR-031 erratum E31-1, owner request): the starting teams' entities and everything a team can
// turn into during the battle, from a table the pinned engine's data gives (no name written here).
import { describe, expect, it } from "vitest";
import { type FormTable, routingEntities, teamEntities } from "../src/battle.ts";

const forms: FormTable = {
  schema_version: 1,
  showdown_commit: "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b",
  format_id: "x",
  item_formes: { gengarite: { gengar: "gengarmega" }, kangaskhanite: { kangaskhan: "kangaskhanmega" } },
  changers: ["stancechange"],
  battle_formes: { aegislash: ["aegislashblade"] },
  abilities: { gengarmega: ["shadowtag"], kangaskhanmega: ["parentalbond"], aegislashblade: ["stancechange"] },
};
const set = (species: string, item: string, ability: string, moves: string[] = ["Protect"]) => ({ name: "", species, item, ability, moves });
const trace = (p1: ReturnType<typeof set>[], p2: ReturnType<typeof set>[] = [set("Pikachu", "", "Static")]) => ({ teams: { p1, p2 } }) as never;

describe("routing entities", () => {
  it("add the Mega forme and its abilities for a held stone that the holder's species uses", () => {
    const ids = routingEntities(trace([set("Gengar", "Gengarite", "Cursed Body")]), forms);
    expect(ids).toEqual(expect.arrayContaining(["species:gengar", "item:gengarite", "species:gengarmega", "ability:shadowtag"]));
    expect(teamEntities(trace([set("Gengar", "Gengarite", "Cursed Body")]))).not.toContain("ability:shadowtag");
  });
  it("add nothing without the stone, for a stone on another species, or for another stone's Mega", () => {
    for (const team of [[set("Gengar", "", "Cursed Body")], [set("Pikachu", "Gengarite", "Static")], [set("Gengar", "Kangaskhanite", "Cursed Body")]]) {
      const ids = routingEntities(trace(team), forms);
      expect(ids).not.toContain("species:gengarmega");
      expect(ids).not.toContain("ability:shadowtag");
    }
    expect(routingEntities(trace([set("Gengar", "Kangaskhanite", "Cursed Body")]), forms)).not.toContain("ability:parentalbond");
  });
  it("add a battle forme's species and abilities for a forme-changing starting ability", () => {
    const ids = routingEntities(trace([set("Aegislash", "", "Stance Change")]), forms);
    expect(ids).toEqual(expect.arrayContaining(["species:aegislashblade", "ability:stancechange"]));
    expect(routingEntities(trace([set("Aegislash", "", "Pressure")]), forms)).not.toContain("species:aegislashblade");
  });
  it("cover both seats, are sorted and unique, and keep every starting entity", () => {
    const t = trace([set("Gengar", "Gengarite", "Cursed Body")], [set("Kangaskhan", "Kangaskhanite", "Scrappy")]);
    const ids = routingEntities(t, forms);
    expect(ids).toEqual([...new Set(ids)].sort());
    expect(ids).toEqual(expect.arrayContaining(["ability:parentalbond", "ability:shadowtag", ...teamEntities(t)]));
  });
});
