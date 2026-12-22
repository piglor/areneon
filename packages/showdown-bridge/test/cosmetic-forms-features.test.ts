// A cosmetic forme (Florges-Blue) as the opposing Pokemon and as an own Pokemon, with and without a nickname, through the
// `probe-damage` builder: the rows equal the base species' (Florges) and nothing but the shown forme is read from the channel.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import { type CandidateFeatures, candidateFeatures, type FeatureConfigs } from "../src/candidate-features.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { resolveFormat } from "../src/index.ts";
import { playerChannel } from "../src/player-channel.ts";
import { randomLegalActor } from "../src/random-legal.ts";
import { runBattle } from "../src/runner.ts";
import { importPaste, validateTeam } from "../src/teams.ts";
import { type Captured, capture, config, corpus, engine, mechanics, snapshot, stubProbe, vocabulary } from "./damage-aware-support.ts";

let c: Captured;
beforeAll(async () => {
  const captured = await capture(corpus[0] as never);
  c = captured.find((x) => x.request.phase === "move" && (x.request.legal?.choices.length ?? 0) >= 2) as Captured;
}, 120_000);

const configs = (): FeatureConfigs => ({ vocabulary, config, mechanics, snapshot, data_class: "synthetic", probe: stubProbe() });
const candidates = () => {
  const legal = c.request.legal as NonNullable<typeof c.request.legal>;
  return [...legal.choices, ...legal.pending].map((choice) => ({ choice, pending: legal.pending.includes(choice) }));
};
const build = (lines: string[], team: unknown): CandidateFeatures =>
  candidateFeatures(engine, configs(), playerChannel({ schema_version: 1, data_class: "synthetic", player: c.context.player, lines }), team as never, candidates());

const me = (): string => c.context.player;
const foe = (): string => (me() === "p1" ? "p2" : "p1");
const foeFirst = (): string => ((c.context.channel.find((l) => l.startsWith(`|switch|${foe()}`)) as string).split("|")[3] as string).split(",")[0] as string;
/** The channel with the opposing Pokemon `foeFirst` shown as `form` (its ident is the base species name, as the engine prints it). */
const foeAs = (form: string): string[] => {
  const species = foeFirst();
  return c.context.channel.map((l) => (l.startsWith("|request|") || !l.includes(foe()) ? l : l.split(`${species},`).join("@@FORM@@,").split(species).join("Florges").split("@@FORM@@").join(form)));
};

describe("an opposing cosmetic forme", () => {
  it("is the base species' rows: Florges-Blue builds like Florges", () => {
    const base = build(foeAs("Florges"), c.context.team);
    const form = build(foeAs("Florges-Blue"), c.context.team);
    expect(form.rows.length).toBeGreaterThan(0);
    expect(JSON.stringify(form)).toBe(JSON.stringify(base));
  });

  it("is read from the shown name only: another forme of the same species gives the same rows", () => {
    expect(JSON.stringify(build(foeAs("Florges-Yellow"), c.context.team))).toBe(JSON.stringify(build(foeAs("Florges-Blue"), c.context.team)));
  });
});

describe("an own cosmetic forme", () => {
  const ownAs = (nick: string): { team: unknown; lines: string[] } => {
    const brought = c.context.team as unknown as { species: string }[];
    const species = (brought[0] as { species: string }).species;
    const team = brought.map((s, i) => (i === 0 ? { ...s, species: "Florges-Blue", name: nick } : s));
    const lines = c.context.channel.map((l) => {
      if (l.startsWith("|request|")) {
        const request = JSON.parse(l.slice("|request|".length));
        for (const p of request.side?.pokemon ?? []) {
          if (!p.details.startsWith(`${species},`)) continue;
          p.details = p.details.replace(species, "Florges-Blue");
          p.ident = `${p.ident.split(": ")[0]}: ${nick === "" ? "Florges" : nick}`;
        }
        return `|request|${JSON.stringify(request)}`;
      }
      if (l.startsWith(`|switch|${me()}`) && (l.split("|")[3] as string).startsWith(`${species},`)) {
        const parts = l.split("|");
        parts[3] = (parts[3] as string).replace(species, "Florges-Blue");
        parts[2] = `${(parts[2] as string).split(": ")[0]}: ${nick === "" ? "Florges" : nick}`;
        return parts.join("|");
      }
      return l;
    });
    return { team, lines };
  };

  it.each(["", "Bluey"])("builds rows with nickname %j", (nick) => {
    const own = ownAs(nick);
    expect(build(own.lines, own.team).rows.length).toBeGreaterThan(0);
  });
});

describe("a team as the training pool makes it (imported, then validated)", () => {
  const FORM_SET = ["Florges-Blue @ Sitrus Berry  ", "Ability: Flower Veil  ", "Level: 50  ", "EVs: 32 HP / 32 SpA / 2 SpD  ", "Modest Nature  ", "- Moonblast", "- Protect", "- Dazzling Gleam", "- Calm Mind  "].join("\n");

  it("carries the base species' name for an unnicknamed forme, and plays", async () => {
    const dev = readFileSync(join(import.meta.dirname, "..", "..", "..", "fixtures", "teams", GOLDEN_FORMAT, "datasets", "fixtures-v1", "teams-dev.jsonl"), "utf8");
    const blocks = (JSON.parse(dev.split("\n")[0] as string).paste as string).split("\n\n").filter((b) => b.trim() !== "");
    const team = importPaste(engine, `${[FORM_SET, ...blocks.slice(1)].join("\n\n")}\n`);
    expect(validateTeam(engine, resolveFormat(engine, GOLDEN_FORMAT), team).valid).toBe(true);
    // the validator fills the empty name with the base species' name: what the engine then prints in every ident
    expect(team.slice(0, 2).map((s) => [s.name, s.species])).toEqual([["Florges", "Florges-Blue"], ["Gourgeist", "Gourgeist-Small"]]);
    const seen: string[] = [];
    const play = randomLegalActor(7);
    const result = await runBattle({
      engine,
      formatId: GOLDEN_FORMAT,
      seed: (corpus[0] as { seed: string }).seed,
      teams: { p1: team, p2: team },
      actors: { p1: (r, ctx) => (seen.splice(0, seen.length, ...(ctx?.channel ?? [])), play(r, ctx)), p2: randomLegalActor(8) },
      maxTurns: 2,
    });
    expect(result).toBeDefined();
    expect(seen.some((l) => l.startsWith("|poke|p1|Florges-Blue, "))).toBe(true);
  }, 60_000);
});
