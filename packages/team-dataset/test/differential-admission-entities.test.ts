import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { admissionRouter, mechanicsEntities, readAdmissionLines } from "@areneon/differential";
import { ACTIVE_FORMAT, GOLDEN_FORMAT, loadEngine, nativeLedgerPath, queryFacts, readMechanicsQuery } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";

// #1614: a query's admission entities are exactly what its answer can depend on. The recorded damage-aware@v3 probe queries
// (fixtures/loop/<format>/damage-aware-v3/games.json) are the evidence: the entities the TypeScript rule names are the committed
// `admission-entities.json` (the Rust LedgerAdmission is held to the same file), and the ledger the file names (`counted.ledger`, one of the
// earlier pins, which never changes) admits the count beside it, on both sides. A new probe ledger leaves the file as it is.
// A declared Mega Evolution names the Mega forme from the engine's `megaStone` data (#1687).
// The file is rebuilt with one command, after a recapture of `games.json`:
//   ADMISSION_ENTITIES_WRITE=1 pnpm exec vitest run packages/team-dataset/test/differential-admission-entities.test.ts --coverage.enabled=false
// (the first test then writes the file instead of reading it; a plain run fails while the file is stale).

const ROOT = new URL("../../../", import.meta.url);
const read = (path: string) => readFileSync(new URL(path, ROOT), "utf8");
const games = JSON.parse(read(`fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/games.json`)) as { probe: Record<string, unknown> };
const expected = JSON.parse(read(`fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/admission-entities.json`)) as { queries: number; counted: { admitted: number; ledger: string }; entities: Record<string, string[] | null>; [other: string]: unknown };
const sha = (text: string) => createHash("sha256").update(text).digest("hex");

describe("the entities of the recorded damage-aware queries", () => {
  const engine = loadEngine();
  const facts = queryFacts(engine);
  // The committed ledger is the one of the live pin (#1636).
  const ledger = readAdmissionLines(read(nativeLedgerPath(ACTIVE_FORMAT, "probe-ledger")), { showdown_commit: engine.commit });
  const router = admissionRouter(ledger);
  const frozen = admissionRouter(readAdmissionLines(read(expected.counted.ledger), { showdown_commit: engine.commit }));

  it("are the committed ones, the counted ledger admits the count beside it, and the live one admits most of them", () => {
    const computed: Record<string, string[] | null> = {};
    let admitted = 0;
    let live = 0;
    for (const key of Object.keys(games.probe)) {
      const query = JSON.parse(key) as Record<string, unknown>;
      const entities = mechanicsEntities(facts.describe(readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query })));
      computed[sha(key)] = entities;
      if (frozen.route(entities) === null) admitted += 1;
      if (router.route(entities) === null) live += 1;
    }
    const queries = Object.keys(games.probe).length;
    if (process.env.ADMISSION_ENTITIES_WRITE === "1") {
      const sorted = Object.fromEntries(Object.entries(computed).sort(([a], [b]) => (a < b ? -1 : 1)));
      const { counted: _c, entities: _e, queries: _q, ...rest } = expected;
      const out = { counted: { admitted, ledger: expected.counted.ledger }, ...rest, entities: sorted, queries };
      writeFileSync(new URL(`fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/admission-entities.json`, ROOT), JSON.stringify(Object.fromEntries(Object.entries(out).sort(([a], [b]) => (a < b ? -1 : 1)))));
      return;
    }
    for (const [hash, entities] of Object.entries(computed)) expect(entities, `a query of the recorded games (hash ${hash}): the file is stale, rebuild it (see the top of this file)`).toEqual(expected.entities[hash]);
    expect(Object.keys(expected.entities).length).toBe(queries);
    expect(queries).toBe(expected.queries);
    expect(admitted).toBe(expected.counted.admitted);
    expect(live).toBeGreaterThan(queries / 2);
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
