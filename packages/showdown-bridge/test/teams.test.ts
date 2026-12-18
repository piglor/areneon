import { basename } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { TEAM_VERDICTS, type TeamVerdictLog, teamVerdicts } from "../src/golden.ts";
import {
  exportPaste,
  importPaste,
  loadEngine,
  resolveFormat,
  TeamImportError,
  validateTeam,
} from "../src/index.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { teamFixtures } from "../src/team-fixtures.ts";

const teamFx = teamFixtures(ACTIVE_FORMAT);

const engine = loadEngine();
const paste = (file: string): string => teamFx.paste(file);

describe("PokePaste import and export", () => {
  it("round-trip the legal fixture byte for byte", () => {
    const text = paste("legal-synthetic.txt");
    expect(exportPaste(engine, importPaste(engine, text))).toBe(text);
  });

  // Champions Stat Points travel in Showdown's `EVs:` line (cap 32 each).
  it("keep Champions Stat Points, nickname and gender", () => {
    const [venusaur, charizard] = importPaste(engine, paste("legal-synthetic.txt"));
    expect(venusaur?.evs).toEqual({ hp: 32, atk: 0, def: 2, spa: 32, spd: 0, spe: 0 });
    expect(charizard).toMatchObject({ name: "Ember", species: "Charizard", gender: "F" });
  });

  const rejected = (text: string): TeamImportError => {
    try {
      importPaste(engine, text);
    } catch (error) {
      if (error instanceof TeamImportError) return error;
      throw error;
    }
    throw new Error("import was accepted");
  };

  it("refuse a line the pinned engine would silently drop", () => {
    expect(rejected("Venusaur\nSPs: 32 HP\n").lines).toEqual(["SPs: 32 HP"]);
  });

  // Each Pokémon is checked against its own export, case-sensitively, so a
  // lost line cannot hide behind the same text in another set.
  it("refuse a lost line that another Pokémon's export happens to contain", () => {
    const sets = paste("legal-synthetic.txt").split(/\n\s*\n/);
    const lowered = [sets[0]?.replace("EVs: 32 HP / 2 Def / 32 SpA", "evs: 2 hp / 32 spa / 32 spe"), ...sets.slice(1)];
    expect(rejected(lowered.join("\n\n")).lines).toEqual(["evs: 2 hp / 32 spa / 32 spe"]);
    const overwritten = [sets[0]?.replace("Level: 50", "EVs: 2 HP / 32 SpA / 32 Spe\nLevel: 50"), ...sets.slice(1)];
    expect(rejected(overwritten.join("\n\n")).lines).toEqual(["EVs: 2 HP / 32 SpA / 32 Spe"]);
  });

  it("refuse a line the engine parsed but exports differently", () => {
    expect(rejected("Venusaur\nAbility: Overgrow\nLevel: 100\n- Protect\n").lines).toEqual(["Level: 100"]);
  });

  // Showdown also splits sets on `---`, so one blank-line block can hold two.
  it("refuse Pokémon separated by something other than a blank line", () => {
    const [first, second] = paste("legal-synthetic.txt").split(/\n\s*\n/);
    expect(rejected(`${first}\n---\n${second}\n`).message).toMatch(/1 block\(s\) but the pinned engine read 2 Pokémon/);
  });

  it("refuse text outside a Pokémon block, like a teambuilder header", () => {
    expect(rejected(`=== [gen9] Team ===\n\n${paste("legal-synthetic.txt")}`).message).toMatch(
      /7 block\(s\) but the pinned engine read 6 Pokémon/,
    );
  });

  it("refuse a paste with no Pokémon", () => {
    expect(() => importPaste(engine, "")).toThrow(/no Pokémon found/);
  });
});

describe("team fixtures", () => {
  const manifest = teamFx.manifest();

  it("live in the directory named after their format", () => {
    expect(basename(teamFx.dir)).toBe(manifest.format_id);
  });

  it("list exactly the paste files on disk, with provenance", () => {
    expect(Object.keys(manifest.fixtures).sort()).toEqual(teamFx.files());
    expect(manifest.provenance).toMatch(/^synthetic: /);
    expect(manifest.license).toBe("CC0-1.0");
  });

  it("get the verdict and reason the manifest expects from the pinned validator", () => {
    const format = resolveFormat(engine, manifest.format_id);
    for (const [file, fixture] of Object.entries(manifest.fixtures)) {
      expect(["legal", "illegal"], file).toContain(fixture.expect);
      const verdict = validateTeam(engine, format, importPaste(engine, paste(file)));
      expect(verdict.valid, file).toBe(fixture.expect === "legal");
      if (fixture.expect === "legal") {
        expect(verdict.problems, file).toEqual([]);
      } else {
        expect(fixture.reason, `${file}: an illegal fixture must name its reason`).toEqual(expect.stringMatching(/\S/));
        expect(verdict.problems[0], file).toContain(fixture.reason);
      }
    }
  });

  // A Showdown pin bump that changes a verdict or its wording fails here;
  // re-capture with scripts/capture-golden.ts and review the diff.
  it("match the committed validator log", () => {
    const committed = JSON.parse(paste(TEAM_VERDICTS)) as TeamVerdictLog;
    expect(committed).toEqual(teamVerdicts(engine));
  });
});

describe("validateTeam over many teams", () => {
  const manifest = teamFx.manifest();
  const format = resolveFormat(engine, manifest.format_id);

  it("builds the pinned validator once per format and gives each team the verdict a fresh validator gives", () => {
    const get = vi.spyOn(engine.sim.TeamValidator, "get");
    try {
      const files = Object.keys(manifest.fixtures);
      let built = 0;
      for (const round of [0, 1]) {
        for (const file of files) {
          const team = importPaste(engine, paste(file));
          const fresh = engine.sim.TeamValidator.get(format.formatId).validateTeam(structuredClone(team)) ?? [];
          get.mockClear();
          const verdict = validateTeam(engine, format, team);
          expect(verdict.problems, `${file} round ${round}`).toEqual(fresh);
          built += get.mock.calls.length;
        }
      }
      // At most one (none when an earlier call already holds it), not one per team.
      expect(built).toBeLessThanOrEqual(1);
    } finally {
      get.mockRestore();
    }
  });

  it("drops a validator whose judgement threw, so the next team meets a fresh one", () => {
    const team = importPaste(engine, paste(Object.keys(manifest.fixtures)[0] as string));
    const proto = Object.getPrototypeOf(engine.sim.TeamValidator.get(manifest.format_id)) as { validateTeam: (team: unknown) => unknown };
    const real = proto.validateTeam;
    const boom = vi.spyOn(proto, "validateTeam").mockImplementationOnce(() => {
      throw new Error("engine fault");
    });
    try {
      expect(() => validateTeam(engine, format, team)).toThrow("engine fault");
    } finally {
      boom.mockRestore();
    }
    expect(proto.validateTeam).toBe(real);
    const get = vi.spyOn(engine.sim.TeamValidator, "get");
    try {
      validateTeam(engine, format, importPaste(engine, paste(Object.keys(manifest.fixtures)[0] as string)));
      expect(get.mock.calls.length).toBe(1);
    } finally {
      get.mockRestore();
    }
  });

  it("still refuses an illegal team on the kept validator, every time, also after a legal one", () => {
    const entries = Object.entries(manifest.fixtures);
    const legal = entries.find(([, fixture]) => fixture.expect === "legal")?.[0] as string;
    const illegal = entries.filter(([, fixture]) => fixture.expect === "illegal").map(([file]) => file);
    expect(illegal.length).toBeGreaterThan(0);
    expect(validateTeam(engine, format, importPaste(engine, paste(legal))).valid).toBe(true);
    for (const file of [...illegal, ...illegal]) {
      const verdict = validateTeam(engine, format, importPaste(engine, paste(file)));
      expect(verdict.valid, file).toBe(false);
      expect(verdict.problems.length, file).toBeGreaterThan(0);
      expect(validateTeam(engine, format, importPaste(engine, paste(legal))).valid, `${file} then legal`).toBe(true);
    }
  });
});
