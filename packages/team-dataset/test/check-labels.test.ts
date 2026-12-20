import { cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readTeamGeneratorConfig, readTeamVocabulary, supersededRecords, type TeamLabelSet } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { checkTeamConfigs, labelProblems, TEAMS_CONFIG_DIR } from "../src/check-labels.ts";
import { CONFIG_DIR, config, engine, FORMAT, labelSet, syntheticUsageTable, table, VOCABULARY_FILE, vocabulary } from "./support.ts";

const scratch = mkdtempSync(join(tmpdir(), "check-labels-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));
// the golden vocabulary stands in for the 9-second export (team-vocabulary.test.ts holds it equal to a fresh one)
const golden = (_engine: unknown, _format: string, data: typeof table) => readTeamVocabulary(JSON.parse(readFileSync(VOCABULARY_FILE, "utf8")), data);

describe("check-team-labels (ADR-013 section 3)", () => {
  it("accepts the committed label sets and generator configs", () => {
    expect(TEAMS_CONFIG_DIR.endsWith("config/teams")).toBe(true);
    expect(checkTeamConfigs(engine, TEAMS_CONFIG_DIR, golden)).toEqual([]);
  });

  it("checks only the active regulation's directory, and reports one that is missing", () => {
    const root = join(scratch, "history");
    mkdirSync(join(root, "gen9championsvgc2020history"), { recursive: true });
    writeFileSync(join(root, "gen9championsvgc2020history", "labels.json"), "not json");
    expect(checkTeamConfigs(engine, root, golden)).toEqual([`${FORMAT}: the active regulation has no config directory`]);
    mkdirSync(join(root, FORMAT), { recursive: true });
    cpSync(join(CONFIG_DIR, "labels.json"), join(root, FORMAT, "labels.json"));
    cpSync(join(CONFIG_DIR, "generator.json"), join(root, FORMAT, "generator.json"));
    expect(checkTeamConfigs(engine, root, golden)).toEqual([]);
  });

  it("finds no problem in the committed label set against the vocabulary", () => {
    expect(labelProblems(labelSet, vocabulary)).toEqual([]);
  });

  it("finds a label value that can never hold, and a label space that is too big", () => {
    const dead: TeamLabelSet = {
      ...labelSet,
      labels: [
        { label_id: "ghost", values: [{ value: "yes", when: { kind: "has_move", moves: ["nosuchmove"] } }], default: "no" },
        { label_id: "other", values: [{ value: "yes", when: { kind: "all_of", of: [{ kind: "has_species", species: ["nosuchmon"] }, { kind: "has_item", items: ["nosuchitem"] }, { kind: "has_ability", abilities: ["nosuchability"] }] } }], default: "no" },
      ],
    };
    const problems = labelProblems(dead, vocabulary);
    expect(problems).toHaveLength(4);
    expect(problems[0]).toMatch(/label ghost, value yes: no id of its has_move is in the vocabulary/);
    expect(problems.join("\n")).toMatch(/has_species.*has_item.*has_ability/s);
    const wide: TeamLabelSet = { ...labelSet, labels: Array.from({ length: 17 }, (_, k) => ({ label_id: `l${k}`, values: [{ value: "y", when: { kind: "has_move" as const, moves: ["protect"] } }], default: "n" })) as unknown as TeamLabelSet["labels"] };
    expect(labelProblems(wide, vocabulary)[0]).toMatch(/more than 65536/);
  });

  it("reports a typo in an id, a missing file and a config the schema refuses, by file", () => {
    const root = join(scratch, "teams");
    const dir = join(root, FORMAT);
    mkdirSync(dir, { recursive: true });
    const labels = JSON.parse(readFileSync(join(CONFIG_DIR, "labels.json"), "utf8")) as TeamLabelSet;
    const typo = structuredClone(labels);
    ((typo.labels[3] as TeamLabelSet["labels"][number]).values[0] as { when: { moves: string[] } }).when.moves = ["fakeoutt"];
    writeFileSync(join(dir, "labels.json"), JSON.stringify(typo));
    writeFileSync(join(dir, "generator.json"), JSON.stringify({ schema_version: 1 }));
    const problems = checkTeamConfigs(engine, root, golden);
    expect(problems).toHaveLength(2);
    expect(problems[0]).toMatch(new RegExp(`${FORMAT}/labels.json: .*fakeoutt is not in the engine-data table`));
    expect(problems[1]).toMatch(new RegExp(`${FORMAT}/generator.json: invalid team generator config`));
    rmSync(join(dir, "generator.json"));
    expect(checkTeamConfigs(engine, root, golden)).toContain(`${FORMAT}/generator.json is missing`);
    cpSync(join(CONFIG_DIR, "labels.json"), join(dir, "labels.json"));
    expect(checkTeamConfigs(engine, root, golden)).toEqual([`${FORMAT}/generator.json is missing`]);
  });
});

describe("a role_sets component is checked against the committed role-set table", () => {
  const mixture = JSON.parse(readFileSync(join(CONFIG_DIR, "generator.mixture-r.a2eddd7d.json"), "utf8")) as { proposal: { components: { role_set_table_hash?: string }[] } };
  const rootWith = (name: string, changed: unknown): string => {
    const root = join(scratch, name);
    mkdirSync(join(root, FORMAT), { recursive: true });
    cpSync(join(CONFIG_DIR, "labels.json"), join(root, FORMAT, "labels.json"));
    cpSync(join(CONFIG_DIR, "generator.json"), join(root, FORMAT, "generator.json"));
    writeFileSync(join(root, FORMAT, "generator.mixture-r.a2eddd7d.json"), JSON.stringify(changed));
    return root;
  };

  it("names a hash that is not the committed table's", () => {
    const wrong = structuredClone(mixture);
    (wrong.proposal.components[0] as { role_set_table_hash: string }).role_set_table_hash = "0".repeat(64);
    expect(checkTeamConfigs(engine, rootWith("wrong-hash", wrong), golden).join()).toMatch(/generator.mixture-r.a2eddd7d.json: role_sets component: role_set_table_hash is not the committed table's/);
  });

  it("finds no table to name when the format has none", () => {
    // a format directory that has no golden role-set table beside its engine fixtures
    const root = rootWith("no-table", mixture);
    expect(checkTeamConfigs(engine, root, golden, join(scratch, "no-fixtures"))).toEqual([`${FORMAT}/generator.mixture-r.a2eddd7d.json: the role-set table ${FORMAT}/role-sets.json is missing`]);
  });
});

describe("a usage component is checked against the committed usage tables", () => {
  const usageTable = syntheticUsageTable();
  const base = JSON.parse(readFileSync(join(CONFIG_DIR, "generator.mixture-r.a2eddd7d.json"), "utf8")) as { proposal: { components: { kind: string; share_permille: number; usage_table_hash?: string; species_root?: number; set_root?: number; floor_permille?: number }[]; gates: Record<string, number> } };
  const mixture = structuredClone(base);
  mixture.proposal.components = [
    { ...(base.proposal.components[0] as object), share_permille: 200 } as never,
    { kind: "uniform", share_permille: 300 },
    { kind: "usage", share_permille: 500, usage_table_hash: usageTable.hash, species_root: 2, set_root: 3, floor_permille: 100 },
  ];
  mixture.proposal.gates.p1_min_usage_permille = 950;
  const rootWith = (name: string, changed: unknown, withTable: boolean): string => {
    const root = join(scratch, name);
    mkdirSync(join(root, FORMAT, "usage"), { recursive: true });
    cpSync(join(CONFIG_DIR, "labels.json"), join(root, FORMAT, "labels.json"));
    cpSync(join(CONFIG_DIR, "generator.json"), join(root, FORMAT, "generator.json"));
    if (withTable) writeFileSync(join(root, FORMAT, "usage", "synthetic.json"), JSON.stringify(usageTable.table));
    writeFileSync(join(root, FORMAT, "generator.mixture-u.a2eddd7d.json"), JSON.stringify(changed));
    return root;
  };
  const roleFixtures = join(scratch, "role-fixtures");
  mkdirSync(join(roleFixtures, FORMAT), { recursive: true });
  cpSync(join(TEAMS_CONFIG_DIR, "..", "..", "fixtures", "showdown", FORMAT, "role-sets.json"), join(roleFixtures, FORMAT, "role-sets.json"));
  const component = (config: typeof mixture) => config.proposal.components.find((c) => c.kind === "usage") as { usage_table_hash: string; species_root: number };

  it("accepts a table committed under usage/ with the hash the config names", () => {
    expect(checkTeamConfigs(engine, rootWith("u-ok", mixture, true), golden, roleFixtures)).toEqual([]);
  });

  it("names a hash no committed table has, no table at all, and a species_root that is not the table's", () => {
    const wrong = structuredClone(mixture);
    component(wrong).usage_table_hash = "0".repeat(64);
    expect(checkTeamConfigs(engine, rootWith("u-hash", wrong, true), golden, roleFixtures).join()).toMatch(/usage component: no table committed under usage\/ has the hash it names/);
    expect(checkTeamConfigs(engine, rootWith("u-none", mixture, false), golden, roleFixtures).join()).toMatch(/no table committed under usage\//);
    const root = structuredClone(mixture);
    component(root).species_root = 3;
    expect(checkTeamConfigs(engine, rootWith("u-root", root, true), golden, roleFixtures).join()).toMatch(/species_root is not the table's own \(2\)/);
  });
});

describe("the Mega Stones of the committed data (a pin bump that adds a stone fails here)", () => {
  const stones = [...new Set(vocabulary.roster.flatMap((r) => (r.required_item === undefined ? [] : [r.required_item])))].sort();

  it("are exactly the items the roster's Mega formes require, in the label and in the zero item weights", () => {
    const megaLabel = labelSet.labels.find((l) => l.label_id === "mega_stone") as TeamLabelSet["labels"][number];
    const when = (megaLabel.values[0] as { when: { kind: string; items: string[] } }).when;
    expect(when.kind).toBe("has_item");
    expect(when.items).toEqual(stones);
    expect(config.item_weights.filter((w) => w.weight === 0).map((w) => w.item)).toEqual(stones);
  });

  it("have weight 0 in every committed generator config of the format, so no stone is a free item", () => {
    const files = readdirSync(CONFIG_DIR).filter((f) => /^generator(\..+)?\.json$/.test(f) && !supersededRecords().has(join(CONFIG_DIR, f)));
    expect(files).toContain("generator.json");
    for (const file of files) {
      const read = readTeamGeneratorConfig(JSON.parse(readFileSync(join(CONFIG_DIR, file), "utf8")), table);
      expect([file, read.item_weights.filter((w) => w.weight === 0).map((w) => w.item)]).toEqual([file, stones]);
    }
  });
});
