import { basename } from "node:path";
import { readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { committedBattles } from "../src/battle-trace-corpus.ts";
import { recordBattleTrace } from "../src/battle-trace.ts";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../src/golden.ts";
import { loadScriptedCorpus, SCRIPTED_DIR, scriptedActor, ScriptEndedError } from "../src/scripted-corpus.ts";

const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const files = loadScriptedCorpus();

/** What the tests read of an engine entry. */
interface Entry {
  id: string;
  category: string;
  flags: { contact?: 1 };
  secondaries: { self?: object }[] | null;
  [field: string]: unknown;
}
type Table = { get(name: string): Entry };
const dex = engine.sim.Dex.mod(engine.sim.Dex.formats.get(GOLDEN_FORMAT).mod) as unknown as { moves: Table; abilities: Table; items: Table; species: Table };
const vocabulary = goldenTeamVocabulary();

describe("the scripted battles", () => {
  it("are synthetic, named by their files, and only given by name", () => {
    expect(files.length).toBeGreaterThan(0);
    expect(files.map((f) => `${f.id}.json`)).toEqual(readdirSync(SCRIPTED_DIR).map((f) => basename(f)).sort());
    expect(files.every((f) => f.data_class === "synthetic")).toBe(true);
    expect(committedBattles(["scripted"]).map((b) => b.spec.battle_id)).toEqual(files.map((f) => `scripted/${f.id}`));
    expect(committedBattles().some((b) => b.corpus === "scripted")).toBe(false);
  });

  it.each(files.map((f, i) => [f.id, f, i] as const))("%s plays its whole script and prints the interaction it was written for", async (_id, file, i) => {
    const { trace } = await recordBattleTrace(engine, (committedBattles(["scripted"])[i] as ReturnType<typeof committedBattles>[number]).spec);
    const played = trace.steps.flatMap((s) => s.actions).filter((a) => a.kind === "choice");
    for (const seat of ["p1", "p2"] as const) expect(played.filter((a) => a.seat === seat).map((a) => a.choice)).toEqual(file.choices[seat]);
    const lines = trace.steps.flatMap((s) => s.channels.p1);
    const at = lines.findIndex((_, k) => file.shows.every((line, j) => lines[k + j] === line));
    expect(at, "the lines are not in the battle one after the other").toBeGreaterThanOrEqual(0);
  });

  // What the first hit of a move changes, the second hit meets: a value an engine reads once instead of at every hit shows only here.
  describe("something that changes between two hits of one move", () => {
    const between = files.filter((f) => f.id.startsWith("between-hits-"));
    const HIT = /^\|(-damage\|p2a: [^|]+\|[^|]+$|-(activate|end)\|p2a: [^|]+\|(move: )?Substitute)/;
    const CHANGE = /^\|(-damage\|[^|]+\|[^|]+\|\[from\]|-end\||-(heal|status|curestatus|boost|unboost|setboost|start|activate|ability|enditem|fieldstart|sidestart)\|)/;

    it.each(between.map((f) => [f.id, f] as const))("%s: the change lies between two hits of the move", (_id, file) => {
      expect(file.shows[0]).toMatch(/^\|move\|p1a: /);
      const hits = file.shows.flatMap((l, i) => (HIT.test(l) ? [i] : []));
      const found = hits.slice(1).some((later, i) => {
        const first = hits[i] as number;
        return /^\|-end\|p2a: [^|]+\|Substitute/.test(file.shows[first] as string) || file.shows.slice(first + 1, later).some((l) => CHANGE.test(l));
      });
      expect(found).toBe(true);
    });

    it("there is a battle for the types, ability, item, status, stats, HP, field and Substitute", () => {
      const ids = new Set(between.map((f) => f.id.slice("between-hits-".length)));
      for (const id of ["mimicry", "mummy", "air-balloon", "status-target-par", "stamina", "sitrus-berry", "seed-sower", "substitute-broken"]) expect(ids).toContain(id);
    });
  });

  // A contact reaction can take the user's last HP in the middle of its move. What the engine runs for the user after that is where an
  // engine goes wrong, so every such effect of the pool has a battle; the list is read from the engine, so a new effect asks for one.
  describe("a user knocked out by the Pokemon it touches", () => {
    const PREFIX = "fainted-user-";
    const fainted = files.filter((f) => f.id.startsWith(PREFIX));

    it.each(fainted.map((f) => [f.id, f] as const))("%s: a reaction takes the user to 0 HP inside its own contact move", (_id, file) => {
      const down = file.shows.findIndex((l) => /^\|-damage\|[^|]+\|0 fnt\|\[from\] (item: Rocky Helmet|ability: (Rough Skin|Aftermath|Innards Out))\|/.test(l));
      expect(down).toBeGreaterThan(0);
      const user = (file.shows[down] as string).split("|")[2];
      const last = file.shows.slice(0, down).findLast((l) => l.startsWith("|move|"));
      expect(last?.split("|")[2]).toBe(user);
      expect(dex.moves.get(last?.split("|")[3] ?? "").flags.contact).toBe(1);
      expect(file.shows.at(-1)).toBe(`|faint|${user}`);
      // The effect the file is named after is there: the move itself, or the ability or the item of the user.
      const effect = file.id.slice(PREFIX.length).split("-")[0];
      const name = user?.slice(user.indexOf(": ") + 2);
      const seat = user?.startsWith("p2") === true ? "p2" : "p1";
      const set = file.teams[seat].find((m) => m.name === name);
      const stone = dex.items.get(set?.item ?? "");
      const forme = file.choices[seat].some((c) => c.split(", ")[0]?.endsWith(" mega")) ? Object.values(stone.megaStone ?? {})[0] : undefined;
      const ability = forme === undefined ? (set?.ability ?? "") : ((dex.species.get(forme as string).abilities as Record<string, string>)["0"] ?? "");
      expect([dex.moves.get(last?.split("|")[3] ?? "").id, dex.abilities.get(ability).id, stone.id]).toContain(effect);
    });

    it("every effect that runs for the user of a contact move that has hit has a battle", () => {
      const handles = (entity: Entry, events: RegExp): boolean => Object.entries(entity).some(([k, v]) => typeof v === "function" && events.test(k));
      const moves = [...new Set(vocabulary.roster.flatMap((s) => s.moves))].filter((id) => {
        const m = dex.moves.get(id);
        if (m.category === "Status" || m.flags.contact === undefined) return false;
        const own = [m.recoil, m.drain, m.selfSwitch, m.forceSwitch, m.self, m.selfBoost, m.hasCrashDamage].some(Boolean) || (m.secondaries ?? []).some((s) => s.self !== undefined);
        return own || handles(m, /^on(AfterHit|Hit|AfterMoveSecondarySelf|AfterMove)$/);
      });
      const after = /^on(AfterMoveSecondarySelf|SourceDamagingHit|SourceAfterFaint)$/;
      const abilities = [...new Set(vocabulary.roster.flatMap((s) => s.abilities))].filter((id) => handles(dex.abilities.get(id), after));
      const items = vocabulary.items.filter((id) => handles(dex.items.get(id), after));
      expect([moves.length, abilities.length, items.length].every((n) => n > 0)).toBe(true);
      const covered = new Set(fainted.map((f) => f.id.slice(PREFIX.length).split("-")[0]));
      expect([...moves, ...abilities, ...items].filter((id) => !covered.has(id))).toEqual([]);
    });
  });

  it("a waiting switch: after Emergency Exit the choice falls on a Pokemon the partner's switch does not bring in", () => {
    const { choices } = files.find((f) => f.id === "emergency-exit-waiting-switch-played") as (typeof files)[number];
    const [both, forced] = choices.p1.slice(-2) as [string, string];
    expect(both).toMatch(/^switch \d, switch \d$/);
    expect(forced).toMatch(/^pass, switch \d$/);
    // The second place moved in first; the first place's switch waits.
    expect(forced.split(", ")[1]).not.toBe(both.split(", ")[0]);
  });

  it("an actor gives its choices in order and refuses to go on past its script", () => {
    const actor = scriptedActor(["team 1234", "move 1"]);
    const ask = (): unknown => actor({ player: "p1" } as never, {} as never);
    expect([ask(), ask()]).toEqual(["team 1234", "move 1"]);
    expect(ask).toThrow(ScriptEndedError);
    expect(ask).toThrow("the script has 2 choices");
  });
});
