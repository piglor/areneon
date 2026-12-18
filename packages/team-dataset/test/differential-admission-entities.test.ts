import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { admissionRouter, mechanicsEntities, readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, GOLDEN_FORMAT, loadEngine, queryFacts, readMechanicsQuery } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";

// #1614: a query's admission entities are exactly what its answer can depend on. The recorded damage-aware@v3 probe queries
// (fixtures/loop/<format>/damage-aware-v3/games.json) are the evidence: the entities the TypeScript rule names are the committed
// `admission-entities.json` (the Rust LedgerAdmission is held to the same file), and the committed ledger admits 1,717 of the
// 1,794 queries (1,274 of the 1,336 without a declared Mega Evolution, where it admitted 3 when every move of a set counted).
// A declared Mega Evolution names the Mega forme from the engine's `megaStone` data (#1687).

const ROOT = new URL("../../../", import.meta.url);
const read = (path: string) => readFileSync(new URL(path, ROOT), "utf8");
const games = JSON.parse(read(`fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/games.json`)) as { probe: Record<string, unknown> };
const expected = JSON.parse(read(`fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/admission-entities.json`)) as { queries: number; admitted_by_committed_ledger: number; entities: Record<string, string[] | null> };
const sha = (text: string) => createHash("sha256").update(text).digest("hex");

describe("the entities of the recorded damage-aware queries", () => {
  const engine = loadEngine();
  const facts = queryFacts(engine);
  // The committed ledger is the one of the live pin (#1636).
  const ledger = readAdmissionLines(read("config/backends/gen9championsvgc2026regmc.native-probe.admission.27c735b6-f1623a2d.jsonl"), { showdown_commit: engine.commit });
  const router = admissionRouter(ledger);

  it("are the committed ones, and the ledger admits what the committed count says", () => {
    let queries = 0;
    let admitted = 0;
    for (const key of Object.keys(games.probe)) {
      queries += 1;
      const query = JSON.parse(key) as Record<string, unknown>;
      const hash = sha(key);
      const named = expected.entities[hash];
      const entities = mechanicsEntities(facts.describe(readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query })));
      expect(entities, key).toEqual(named);
      if (router.route(entities) === null) admitted += 1;
    }
    expect(queries).toBe(expected.queries);
    expect(admitted).toBe(expected.admitted_by_committed_ledger);
    // the Mega forme is the species entity of a declared Mega Evolution (the ledger of the live fork is a smaller corpus than the one before, so it admits fewer of the recorded queries)
    expect(admitted).toBe(1318);
  });

  it("refused only for an unused move before: a recorded damage query whose used move and combatants are admitted now routes", () => {
    const old = (entities: string[], query: { attacker: { set: string }; defender: { set: string } }) => {
      // the former rule: every move of both sets was an entity
      const moves = [query.attacker.set, query.defender.set].flatMap((paste) => [...paste.matchAll(/^- (.+?)\s*$/gm)].map((m) => `move:${(m[1] as string).toLowerCase().replace(/[^a-z0-9]/g, "")}`));
      return [...new Set([...entities, ...moves])].sort();
    };
    let found = 0;
    for (const key of Object.keys(games.probe)) {
      if (key.includes('"mega":true')) continue;
      const query = JSON.parse(key) as { kind: string; attacker: { set: string }; defender: { set: string } };
      if (query.kind !== "damage") continue;
      const entities = mechanicsEntities(facts.describe(readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query })));
      const before = router.route(old(entities, query));
      if (router.route(entities) !== null || before === null) continue;
      // the former refusal named an unused move of a set (or a pair with one), never the used move or a combatant
      const named = "entity" in before ? [before.entity] : "pair" in before ? before.pair : [];
      expect(named.some((id) => id.startsWith("move:")), key).toBe(true);
      found += 1;
    }
    expect(found).toBeGreaterThan(100);
  });
});

describe("declared history keeps every set move as an entity (review of #562)", () => {
  const engine = loadEngine();
  const facts = queryFacts(engine);
  const damage = Object.keys(games.probe).map((k) => JSON.parse(k) as { kind: string; move: string; attacker: { set: string; history?: unknown }; defender: unknown; state: unknown }).find((q) => q.kind === "damage" && !JSON.stringify(q).includes('"mega":true')) as { kind: string; move: string; attacker: { set: string; history?: unknown }; defender: unknown; state: unknown };
  // the same query with its attacker's last unused move swapped for another one
  const swapped = (history: unknown, replacement: string, turn?: number) => {
    const q: typeof damage & { history?: { turn: number } } = structuredClone(damage);
    const lines = q.attacker.set.split("\n");
    const at = lines.map((l, i) => (l.startsWith("- ") && l.slice(2).toLowerCase().replace(/[^a-z0-9]/g, "") !== q.move ? i : -1)).filter((i) => i >= 0).pop() as number;
    lines[at] = `- ${replacement}`;
    q.attacker.set = lines.join("\n");
    if (history !== undefined) q.attacker.history = history;
    if (turn !== undefined) q.history = { turn };
    return mechanicsEntities(facts.describe(readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query: q })));
  };
  const known = <T>(value: T) => ({ kind: "known", value });
  it("does not tell two sets apart by an unused move without history", () => {
    expect(swapped(undefined, "Swords Dance")).toEqual(swapped(undefined, "Surf"));
  });
  it("tells them apart with moves_used declared (Last Resort reads every other slot)", () => {
    const h = { moves_used: known([damage.move]) };
    expect(swapped(h, "Swords Dance")).not.toEqual(swapped(h, "Surf"));
  });
  it("tells them apart with last_move and an Encore volatile (Encore reads the last move's slot)", () => {
    const h = { last_move: known(damage.move), volatiles: known([{ id: "encore", started_turn: 1, after_residual: false }]) };
    // a dated volatile needs the battle's turn
    expect(swapped(h, "Swords Dance", 3)).not.toEqual(swapped(h, "Surf", 3));
  });
});
