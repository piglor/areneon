// The held facts against the shared reader's own item and ability of each foe, after every line of the committed channels. The shared reader
// (`interpreter.cjs`) is frozen and misreads some lines, so the two differ; but only a line of a known kind may make them differ, and only
// in the way that kind says. A fault that every held-facts reader shares would show here as a difference no kind explains.
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createHeldFacts, HELD_FACTS_CORRECTED, type HeldFacts } from "../src/held-facts.ts";
import { ENGINE_DATA, fixtures, FORMAT_DIR, fullDex, loadInterpreter, readJson, ROOT } from "./support.ts";

type Item = readonly [item: string | null, known: boolean, lost: boolean];
interface Difference {
  field: "item" | "ability";
  /** What the shared reader says and what the held facts say. */
  reader: Item | string | null;
  held: Item | string | null;
}
interface Line {
  kind: string;
  args: string[];
  from: string;
  of: string;
  /** The line names this foe (first, by `[of]` or as another argument). */
  named: boolean;
  /** The `[of]` Pokemon is this foe. */
  ofIt: boolean;
  /** The ability a foe returns to with this line: it had a borrowed one until now and is off the field. */
  returnsTo: string | null;
  /** The ability of the foe's Mega form. */
  form: string | undefined;
}
const id = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, "");
const same = (a: unknown, b: unknown): boolean => JSON.stringify(a) === JSON.stringify(b);
const USED: Item = [null, true, true];

/** Each kind of line that may make the two differ, the shared case that holds its lines, and exactly what it changes. */
const KINDS: { name: string; example: string; explains: (line: Line, d: Difference) => boolean }[] = [
  {
    name: "a Mega Evolution shows the stone",
    example: "mega",
    explains: (line, d) => line.kind === "-mega" && line.named && d.field === "item" && same(d.held, [id(line.args[2]!), true, false]),
  },
  {
    name: "a Mega Evolution has the ability of its form",
    example: "mega",
    explains: (line, d) => line.kind === "-mega" && line.named && d.field === "ability" && d.held === line.form,
  },
  {
    name: "the effect line of a used up item",
    example: "own-berry-eaten",
    explains: (line, d) => line.named && line.of === "" && line.from.startsWith("item: ") && d.field === "item" && same(d.reader, [id(line.from.slice(6)), true, true]) && same(d.held, USED),
  },
  {
    name: "an item of the Pokemon [of] names",
    example: "rocky-helmet",
    explains: (line, d) => line.ofIt && line.from.startsWith("item: ") && d.field === "item" && same(d.held, [id(line.from.slice(6)), true, false]),
  },
  {
    name: "an item another line names",
    example: "poltergeist",
    explains: (line, d) => line.kind === "-activate" && line.named && d.field === "item" && same(d.held, [id(line.args[1] === "move: Poltergeist" ? line.args[2]! : line.args[1]!.replace(/^item: /, "")), true, false]),
  },
  {
    name: "an item swap before the line that says what was got",
    example: "trick-with-us",
    explains: (line, d) => line.kind === "-activate" && line.named && /^move: (Trick|Switcheroo)$/.test(line.args[1]!) && d.field === "item" && same(d.held, [null, false, false]),
  },
  {
    name: "an ability a line names",
    example: "ability-by-contact",
    explains: (line, d) => line.named && d.field === "ability" && d.reader === null && [line.from, ...line.args].some((one) => one.startsWith("ability: ") && id(one.slice(9)) === d.held),
  },
  {
    name: "Skill Swap",
    example: "skill-swap-by-the-foe",
    explains: (line, d) => line.kind === "-activate" && line.named && id(line.args[1]!).endsWith("skillswap") && d.field === "ability" && d.reader === null && d.held !== null && (line.args[2] === "" || line.args.slice(2).some((one) => id(one) === d.held)),
  },
  {
    name: "a borrowed ability ends on the bench",
    example: "borrowed-ends-on-the-bench",
    explains: (line, d) => (line.kind === "switch" || line.kind === "drag") && d.field === "ability" && d.held !== null && d.held === line.returnsTo,
  },
];

const rows = readJson(ENGINE_DATA).species as { id: string; name: string; abilities: string[] }[];
const mega_abilities = Object.fromEntries(rows.filter((one) => /-Mega(-|$)/.test(one.name)).map((one) => [one.id, one.abilities[0]!]));

function read(raw: string, name: string, foe: string): Omit<Line, "returnsTo" | "form"> {
  const [, kind = "", ...parts] = raw.split("|");
  const tag = (key: string): string => parts.find((part) => part.startsWith(`[${key}] `))?.slice(key.length + 3) ?? "";
  const names = (text: string): boolean => new RegExp(`^${foe}[a-c]?: `).test(text) && text.slice(text.indexOf(": ") + 2) === name;
  const args = parts.filter((part) => !part.startsWith("["));
  return { kind, args, from: tag("from"), of: tag("of"), named: [...args, tag("of")].some(names), ofIt: names(tag("of")) };
}

interface Channel {
  id: string;
  player: string;
  lines: readonly string[];
}

/** Every difference that begins or changes at a line, by the kind that explains it; the ones none explains are listed. */
function compare(channels: readonly Channel[], change: (fact: HeldFacts) => HeldFacts = (fact) => fact): { counts: Record<string, number>; unexplained: string[] } {
  const [api, dex] = [loadInterpreter(), fullDex()];
  const counts: Record<string, number> = {};
  const unexplained: string[] = [];
  for (const { id: channel, player, lines } of channels) {
    const { frames } = api.interpretChannel(player, [...lines], dex);
    const tracker = createHeldFacts(player, { mega_abilities });
    const before = new Map<string, string>();
    const borrowed = new Set<number>();
    for (const [k, raw] of lines.entries()) {
      tracker.feed(raw);
      const { roster, slots } = frames[k + 1]!.state.opponent as { roster: any[]; slots: Record<string, number | null> };
      const facts = tracker.snapshot().map(change);
      for (const [index, mon] of roster.entries()) {
        const letter = Object.keys(slots).find((one) => slots[one] === index);
        const fact = facts.find((one) => letter !== undefined && one.position === letter) ?? facts.find((one) => !one.phantom && one.name === mon.name);
        const item: Item = fact === undefined ? [null, false, false] : [fact.item, fact.item_known, fact.item_lost];
        const differences: Difference[] = [
          { field: "item", reader: [mon.item, mon.item_known, mon.item_lost], held: item },
          { field: "ability", reader: mon.ability, held: fact?.ability ?? null },
        ];
        for (const difference of differences) {
          const key = `${index} ${difference.field}`;
          const now = same(difference.reader, difference.held) ? "" : JSON.stringify([difference.reader, difference.held]);
          const known = before.get(key) ?? "";
          before.set(key, now);
          if (now === "" || now === known) continue;
          const line: Line = { ...read(raw, mon.name, player === "p1" ? "p2" : "p1"), returnsTo: letter === undefined && borrowed.has(index) ? (mega_abilities[mon.species] ?? fact?.own_ability ?? null) : null, form: mega_abilities[mon.species] };
          const kind = KINDS.find((one) => one.explains(line, difference));
          if (kind === undefined) unexplained.push(`${channel} line ${k + 1} ${mon.name}: ${raw}: ${now}`);
          else counts[kind.name] = (counts[kind.name] ?? 0) + 1;
        }
        if (fact?.ability_borrowed === true) borrowed.add(index);
        else borrowed.delete(index);
      }
    }
  }
  return { counts, unexplained };
}

describe("the held facts against the shared reader's item and ability", () => {
  const transform = readJson(join(FORMAT_DIR, "transform", "battle.json"));
  const channels: Channel[] = [...fixtures(), ...["p1", "p2"].map((player) => ({ id: `transform/${player}`, player, lines: transform.channels[player].lines as string[] }))];

  it("differ only where a line of a known kind makes them differ", () => {
    const { counts, unexplained } = compare(channels);
    expect(unexplained).toEqual([]);
    // How often each kind made a difference. A new number is a new reading of these lines: look at it before you write it down.
    expect(counts).toEqual({
      "a Mega Evolution shows the stone": 44,
      "a Mega Evolution has the ability of its form": 45,
      "the effect line of a used up item": 10,
      "an item of the Pokemon [of] names": 2,
      "an item another line names": 4,
      "an item swap before the line that says what was got": 4,
      "an ability a line names": 38,
      "Skill Swap": 3,
      "a borrowed ability ends on the bench": 12,
    });
  }, 120_000); // every committed channel, by both readers

  it("each kind is one of the shared cases", () => {
    const cases = new Set((readJson(join(ROOT, "fixtures", "held-facts", "cases.json")).cases as { id: string }[]).map((one) => one.id));
    for (const kind of KINDS) expect(cases.has(kind.example), kind.name).toBe(true);
  });

  it("names a planted fault: an item that is never lost, an ability that is another one", () => {
    const some = channels.slice(0, 20);
    expect(compare(some, (fact) => (fact.item_lost ? { ...fact, item_lost: false } : fact)).unexplained.length).toBeGreaterThan(0);
    expect(compare(some, (fact) => (fact.ability === null ? fact : { ...fact, ability: "stall" })).unexplained.length).toBeGreaterThan(0);
  }, 120_000);
});

describe("the corrected held facts against the shared reader once a disguise has ended", () => {
  interface Case {
    id: string;
    steps: { lines: string[] }[];
  }
  /** What the two say of the Pokemon of that name at the end of a shared case: the reader's rows are the name's own, then the added ones. */
  const end = (id: string, name: string) => {
    const lines = (readJson(join(ROOT, "fixtures", "held-facts", "cases.json")).cases as Case[]).find((one) => one.id === id)!.steps.flatMap((step) => step.lines);
    const shown = [...new Map(lines.map((line) => line.split("|")).filter(([, kind, who]) => (kind === "switch" || kind === "replace") && who!.startsWith("p2")).map(([, , who, details]) => [who!.slice(5), details!.split(",")[0]!])).values()];
    const channel = ["|gametype|doubles", ...shown.map((species) => `|poke|p2|${species}, L50|`), ...lines];
    const { roster } = loadInterpreter().interpretChannel("p1", channel, fullDex()).frames.at(-1)!.state.opponent as { roster: any[] };
    const tracker = createHeldFacts("p1", { mega_abilities }, HELD_FACTS_CORRECTED);
    for (const line of lines) tracker.feed(line);
    return { reader: roster.filter((mon) => mon.name === name), held: tracker.snapshot().filter((one) => one.name === name) };
  };

  it("the reader leaves out a move of the Illusion user that the Pokemon it was shown as had used before", () => {
    const { reader, held } = end("illusion-uses-a-move-of-the-one-shown", "Zoroark");
    expect(reader.map((mon) => mon.moves_revealed)).toEqual([["nightdaze"]]);
    expect(held.map((one) => one.own_moves)).toEqual([["nightdaze", "crunch"]]);
  });

  it("the reader keeps the real one as an added entry, and its name with what was known before the disguise", () => {
    const { reader, held } = end("illusion-beside-the-one-shown", "Snorlax");
    expect(reader.map((mon) => [mon.phantom === true, mon.item, mon.item_lost])).toEqual([
      [false, "leftovers", false],
      [true, null, true],
    ]);
    expect(held.map((one) => [one.phantom, one.item, one.item_lost])).toEqual([[false, null, true]]);
  });
});
