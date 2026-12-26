// The opponent's half as the belief reads it: four fields say what the set holds, everything else stays the reader's.
import { describe, expect, it } from "vitest";
import { createSetFacts, HELD_FACTS_FORMAT, interpretChannel, type PublicMon, type PublicSide, setFactsSide } from "../src/index.ts";

const HEADER = ["|gametype|doubles", "|player|p1|A|", "|player|p2|B|", "|clearpoke", "|poke|p2|Snorlax, L50, M|", "|poke|p2|Milotic, L50, F|", "|poke|p2|Zoroark, L50, M|"];
const IN = "|switch|p2a: Snorlax|Snorlax, L50, M|100/100";
const readerHalf = (lines: string[]): PublicSide => (interpretChannel("p1", lines).frames.at(-1) as { state: { opponent: PublicSide } }).state.opponent;
const half = (...lines: string[]): PublicSide => setFactsSide("p1", [...HEADER, ...lines], readerHalf([...HEADER, ...lines]));
const mon = (side: PublicSide, species: string): PublicMon => side.roster.find((one) => one.base_species === species) as PublicMon;

describe("the opponent's half with what is known of the sets", () => {
  it("says so, changes only the fields it names and leaves its input as it was", () => {
    const lines = [...HEADER, IN, "|-damage|p2a: Snorlax|60/100", "|-enditem|p2a: Snorlax|Sitrus Berry|[eat]"];
    const read = readerHalf(lines);
    const before = structuredClone(read);
    const side = setFactsSide("p1", lines, read);
    expect(read).toEqual(before);
    expect(side.set_facts).toBe(HELD_FACTS_FORMAT);
    const { roster, set_facts: _said, ...rest } = side;
    const { roster: theirs, ...same } = read;
    expect(rest).toEqual(same);
    const changed = new Set(roster.flatMap((one, k) => Object.keys(one).filter((key) => JSON.stringify(one[key as keyof PublicMon]) !== JSON.stringify((theirs[k] as PublicMon)[key as keyof PublicMon]))));
    expect([...changed].sort()).toEqual(["item", "item_lost"]);
    expect(mon(side, "snorlax")).toMatchObject({ item: "sitrusberry", item_known: true, item_lost: false, item_received: false });
  });

  it("knows nothing of a Pokemon that was only previewed", () => {
    expect(mon(half(IN), "milotic")).toMatchObject({ item: null, item_known: false, ability: null, ability_received: false, moves_revealed: [] });
  });

  it("a Mega Evolved one has its form's ability once shown, and none while another is in force", () => {
    const mega = [IN, "|-ability|p2a: Snorlax|Thick Fat", "|detailschange|p2a: Snorlax|Snorlax-Mega, L50, M", "|-mega|p2a: Snorlax|Snorlax|Snorlaxite"];
    expect(mon(half(...mega), "snorlax")).toMatchObject({ ability: null, item: "snorlaxite", ability_received: false });
    expect(mon(half(...mega, "|-ability|p2a: Snorlax|Huge Power"), "snorlax").ability).toBe("hugepower");
    expect(mon(half(...mega, "|-activate|p1a: Persian|ability: Mummy|p2a: Snorlax|[ability] Huge Power"), "snorlax")).toMatchObject({ ability: null, ability_received: true });
  });

  it("gives a disguised twin its own facts, not those of the Pokemon it looks like", () => {
    const side = half(IN, "|move|p2a: Snorlax|Rest|p2a: Snorlax", "|switch|p2b: Snorlax|Snorlax, L50, M|100/100", "|move|p2b: Snorlax|Snarl|p1a: Persian");
    expect(side.roster.filter((one) => one.name === "Snorlax").map((one) => [one.phantom === true, one.moves_revealed])).toEqual([[false, ["rest"]], [true, ["snarl"]]]);
  });

  it("read line by line gives the same as the whole channel", () => {
    const lines = [...HEADER, IN, "|move|p2a: Snorlax|Rest|p2a: Snorlax", "|-item|p2a: Snorlax|Leftovers|[from] move: Trick"];
    const reader = createSetFacts("p1");
    for (const line of lines) reader.feed(line);
    expect(reader.side(readerHalf(lines))).toEqual(setFactsSide("p1", lines, readerHalf(lines)));
  });
});
