import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT, ACTIVE_REGULATION } from "../src/active-regulation.ts";
import {
  formatRulesHash,
  loadEngine,
  loadRulesSnapshot,
  resolveFormat,
  type RulesSnapshot,
  UnsupportedFormatError,
} from "../src/index.ts";

const engine = loadEngine();
const snapshot = loadRulesSnapshot(engine.commit);
function committedFormat(formatId: string): RulesSnapshot["formats"][string] {
  const format = snapshot.formats[formatId];
  if (!format) throw new Error(`rules/formats/${formatId}.json is missing`);
  return format;
}
const mc = committedFormat(ACTIVE_FORMAT);

/** The committed snapshot plus `formats`, e.g. a candidate record under test. */
const withFormats = (formats: RulesSnapshot["formats"]): RulesSnapshot => ({
  ...snapshot,
  formats: { ...snapshot.formats, ...formats },
});

describe("resolveFormat", () => {
  it("resolves the active regulation's Bo1 doubles to a version manifest", () => {
    const resolved = resolveFormat(engine, ACTIVE_FORMAT);
    expect(resolved.rules).toEqual({
      schema_version: 1,
      format_id: ACTIVE_FORMAT,
      regulation: ACTIVE_REGULATION,
      game_type: "doubles",
      forbidden_rules: ["forceopenteamsheets"],
    });
    expect(resolved.manifest).toEqual({
      showdown_commit: engine.commit,
      format_id: ACTIVE_FORMAT,
      regulation: ACTIVE_REGULATION,
      ruleset_hash: expect.stringMatching(/^[0-9a-f]{64}$/),
      format_rules_hash: formatRulesHash(resolved.rules),
    });
    expect(resolved.rules_snapshot_hash).toMatch(/^[0-9a-f]{64}$/);
  });

  // The engine-derived ruleset_hash is unchanged by ADR-007: same bytes as
  // the value committed with the #670 golden fixtures.
  it("keeps the engine-derived ruleset_hash byte-identical", () => {
    expect(resolveFormat(engine, ACTIVE_FORMAT).manifest.ruleset_hash).toBe(
      "4dd1f039bbcc6156e08c434972beae2370dc5fe8c9c6a263da7383c3247b68f3",
    );
  });

  it("hashes the ruleset deterministically and per format", () => {
    const again = resolveFormat(engine, ACTIVE_FORMAT).manifest.ruleset_hash;
    expect(again).toBe(resolveFormat(engine, ACTIVE_FORMAT).manifest.ruleset_hash);
    const mb = resolveFormat(
      engine,
      "gen9championsvgc2026regmb",
      withFormats({ gen9championsvgc2026regmb: { ...mc, regulation: "M-B" } }),
    );
    expect(mb.manifest.ruleset_hash).not.toBe(again);
  });

  it.each([
    ["singles", "gen9championsbssregmc"],
    ["another mod", "gen9vgc2025regi"],
    ["an unknown ID", "gen9nonsense"],
  ])("rejects %s, which has no rules record", (_label, formatId) => {
    expect(snapshot.formats[formatId]).toBeUndefined();
    expect(() => resolveFormat(engine, formatId)).toThrow(/not a supported Areneon format/);
  });

  describe("team_sheets (ADR-027 section 4)", () => {
    const bo3 = committedFormat(ACTIVE_OPEN_FORMAT);

    it("resolves the open-sheet format with team_sheets in its replay identity", () => {
      const resolved = resolveFormat(engine, ACTIVE_OPEN_FORMAT);
      expect(resolved.rules).toEqual({
        schema_version: 1,
        format_id: ACTIVE_OPEN_FORMAT,
        regulation: ACTIVE_REGULATION,
        game_type: "doubles",
        forbidden_rules: [],
        team_sheets: "open",
      });
      expect(resolved.manifest.format_rules_hash).toBe(formatRulesHash(resolved.rules));
      expect(resolved.manifest.format_rules_hash).toBe("50cf7eff2e8298ce88bcbefbfbedcce9724642c1fd6dc43766f7ecfc2b51340f");
      expect(resolved.manifest.ruleset_hash).not.toBe(resolveFormat(engine, ACTIVE_FORMAT).manifest.ruleset_hash);
    });

    it("keeps the closed target's record bytes and format_rules_hash", () => {
      expect(mc.team_sheets).toBeUndefined();
      const rules = resolveFormat(engine, ACTIVE_FORMAT).rules;
      expect("team_sheets" in rules).toBe(false);
      // Pinned from before the field existed (the hash committed Episodes carry).
      expect(formatRulesHash(rules)).toBe("2c9a14b3d52d46e786b1f30f3b7cc7d0cc5de2b717ff8bac15c29ad214201e7a");
      expect(formatRulesHash(resolveFormat(engine, ACTIVE_FORMAT, withFormats({ [ACTIVE_FORMAT]: { ...mc, team_sheets: "closed" } })).rules)).toBe(
        formatRulesHash(rules),
      );
    });

    it("fails closed when the record and the engine disagree", () => {
      expect(() =>
        resolveFormat(engine, ACTIVE_FORMAT, withFormats({ [ACTIVE_FORMAT]: { ...mc, forbidden_rules: [], team_sheets: "open" } })),
      ).toThrow(/declared open but the engine has no forceopenteamsheets/);
      expect(() =>
        resolveFormat(engine, ACTIVE_OPEN_FORMAT, withFormats({ [ACTIVE_OPEN_FORMAT]: { ...bo3, team_sheets: "closed" } })),
      ).toThrow(/declared closed but the engine has forceopenteamsheets/);
      expect(() =>
        resolveFormat(engine, ACTIVE_OPEN_FORMAT, withFormats({ [ACTIVE_OPEN_FORMAT]: (({ team_sheets: _t, ...rest }) => rest)(bo3) })),
      ).toThrow(UnsupportedFormatError);
    });
  });

  it("rejects a record the engine defines as singles", () => {
    expect(() =>
      resolveFormat(engine, "gen9championsbssregmc", withFormats({ gen9championsbssregmc: mc })),
    ).toThrow(/not a doubles format/);
  });

  it("rejects a record the engine does not define", () => {
    expect(() =>
      resolveFormat(engine, "gen9missing", withFormats({ gen9missing: mc })),
    ).toThrow(/not a doubles format/);
  });

  it("rejects a format with a forbidden rule, giving the record's reason", () => {
    const bo3 = withFormats({ [ACTIVE_OPEN_FORMAT]: mc });
    expect(() => resolveFormat(engine, ACTIVE_OPEN_FORMAT, bo3)).toThrow(
      UnsupportedFormatError,
    );
    expect(() => resolveFormat(engine, ACTIVE_OPEN_FORMAT, bo3)).toThrow(
      /has forceopenteamsheets: Forced Open Team Sheets/,
    );
  });

  it("rejects a snapshot built for another Showdown commit", () => {
    expect(() =>
      resolveFormat(engine, ACTIVE_FORMAT, { ...snapshot, showdown_commit: "0".repeat(40) }),
    ).toThrow(/built for Showdown 0{40}/);
  });

  it("binds behaviour-changing policy into format_rules_hash", () => {
    const base = resolveFormat(engine, ACTIVE_FORMAT).manifest.format_rules_hash;
    const extra = withFormats({
      [ACTIVE_FORMAT]: {
        ...mc,
        forbidden_rules: [...mc.forbidden_rules, { rule: "zzunusedrule", reason: "test" }],
      },
    });
    expect(resolveFormat(engine, ACTIVE_FORMAT, extra).manifest.format_rules_hash).not.toBe(base);
  });

  it("keeps reasons and seasons out of format_rules_hash", () => {
    const base = resolveFormat(engine, ACTIVE_FORMAT);
    const edited = withFormats({
      [ACTIVE_FORMAT]: {
        ...mc,
        season: { start: "2026-01-01T00:00Z", end: "2026-02-01T00:00Z" },
        forbidden_rules: mc.forbidden_rules.map((rule) => ({ ...rule, reason: "reworded" })),
      },
    });
    const again = resolveFormat(engine, ACTIVE_FORMAT, edited);
    expect(again.manifest.format_rules_hash).toBe(base.manifest.format_rules_hash);
    expect(again.rules_snapshot_hash).not.toBe(base.rules_snapshot_hash);
  });
});
