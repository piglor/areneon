import { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { ACTIVE_FORMAT, loadEngine, loadRulesSnapshot } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type BotTeam, changeTeamOnRequest, chooseBotTeam, madeUpTeams, mainCheckout, readBotTeam, teamInput, type TeamMenuOptions } from "../src/team-menu.ts";
import { TEAM_FIXTURES, tempDir } from "./local-battle.ts";

const engine = loadEngine();
const base = { engine, snapshot: loadRulesSnapshot(engine.commit), format: ACTIVE_FORMAT };
const madeUp = madeUpTeams(engine, ACTIVE_FORMAT);
const PASTE = TEAM_FIXTURES.paste("legal-opponent.txt");

describe("chooseBotTeam", () => {
  let place: ReturnType<typeof tempDir>;
  let folder: string;
  beforeEach(() => {
    place = tempDir("menu");
    folder = join(place.dir, "private-data", "bot-teams");
  });
  afterEach(() => place.remove());

  /** Answers the menu with `typed`; the input ends after it unless `open`. */
  const ask = async (typed: string, extra: Partial<TeamMenuOptions> = {}, now?: BotTeam) => {
    const keys = new PassThrough();
    const said: string[] = [];
    keys.end(typed);
    const chosen = await chooseBotTeam({ ...base, madeUp, input: teamInput(keys), print: (line) => said.push(line), folder, ...extra }, now);
    return { chosen, said, lead: chosen?.team[0]?.species };
  };

  it("lists the made-up teams and takes the first one for Enter", async () => {
    const { chosen, said, lead } = await ask("\n");
    expect(said).toEqual([
      "",
      "Which team should the bot play with?",
      "  1  made up: Venusaur, Charizard, Blastoise, Pikachu, Snorlax, Gengar",
      "  2  made up: Tyranitar, Garchomp, Gardevoir, Arcanine, Metagross, Gyarados",
      "  p  paste a team",
      "  r  a random made-up team",
      "Type a number or a letter and press Enter. Enter alone: team 1.",
    ]);
    expect(lead).toBe("Venusaur");
    expect(chosen?.label).toBe("made up: Venusaur, Charizard, Blastoise, Pikachu, Snorlax, Gengar");
    expect((await ask("2\n")).lead).toBe("Tyranitar");
  });

  it("keeps the team it has for Enter, and gives nothing when the input ends", async () => {
    const now = { team: [], label: "the one before" };
    const kept = await ask("\n", {}, now);
    expect(kept.chosen).toBe(now);
    expect(kept.said.at(-1)).toContain("Enter alone: keep the one before.");
    for (const typed of ["", "p\n", "p\nTyranitar"]) expect((await ask(typed)).chosen).toBeUndefined();
  });

  it("asks again after an answer it does not know", async () => {
    const { said, lead } = await ask("7\nhello\n0\n2\n");
    expect(said.filter((line) => line.startsWith("There is no choice"))).toEqual(['There is no choice "7".', 'There is no choice "hello".', 'There is no choice "0".']);
    expect(lead).toBe("Tyranitar");
  });

  it("draws a random made-up team that the format allows", async () => {
    const { chosen } = await ask("R\n");
    expect(chosen?.label).toBe("a random made-up team");
    expect(chosen?.team).toHaveLength(6);
  });

  it("lists the person's own files by name only, and reads the chosen one", async () => {
    mkdirSync(folder, { recursive: true });
    writeFileSync(join(folder, "rain.txt"), PASTE);
    writeFileSync(join(folder, "notes.md"), "x");
    mkdirSync(join(folder, "folder.txt"));
    symlinkSync(join(folder, "rain.txt"), join(folder, "link.txt"));
    const { chosen, said, lead } = await ask("3\n");
    expect(said.filter((line) => line.includes("your file"))).toEqual(["  3  your file rain.txt"]);
    expect(lead).toBe("Tyranitar");
    expect(chosen?.label).toBe("your file rain.txt");
    chmodSync(join(folder, "rain.txt"), 0o000);
    expect((await ask("3\n1\n")).said).toContain("That file cannot be read.");
    // Without the folder, as in an agent's session, nothing of it is seen.
    expect((await ask("3\n1\n", { folder: undefined as never })).said.join()).not.toContain("rain");
  });

  it("gives the engine's reason for a team that is not allowed, and asks again", async () => {
    const { said, lead } = await ask(`p\n${TEAM_FIXTURES.paste("illegal-five-pokemon.txt")}\ndone\n2\n`);
    expect(said).toContain("The bot cannot play with this team:");
    expect(said.some((line) => /^ {2}- You must bring at least 6/.test(line))).toBe(true);
    expect(lead).toBe("Tyranitar");
    const refused = await ask("1\n2\n", { refuse: (team) => (team[0]?.species === "Venusaur" ? "not that one" : undefined) });
    expect(refused.said).toContain("  - not that one");
    expect(refused.lead).toBe("Tyranitar");
  });

  it("takes a pasted team, and writes nothing down unless told to", async () => {
    const keys = new PassThrough();
    const said: string[] = [];
    const answer = chooseBotTeam({ ...base, madeUp, input: teamInput(keys), print: (line) => said.push(line), folder });
    keys.write("p\n");
    // The empty lines between the Pokémon do not end it; the one after the last does, once nothing follows.
    keys.write(`${PASTE.trim()}\n\n`);
    await vi.waitFor(() => expect(said.at(-1)).toContain("To keep it for next time"));
    keys.write("\n");
    expect(await answer).toMatchObject({ label: "the team you pasted" });
    expect(existsSync(folder)).toBe(false);
    expect(said.join("\n")).not.toContain("Garchomp @");
  });

  it("keeps a pasted team under a name, for its owner alone, and never writes over another", async () => {
    const back = await ask("p\nback\n1\n");
    expect(back.lead).toBe("Venusaur");
    const type = async (...names: string[]) => {
      const keys = new PassThrough();
      const said: string[] = [];
      const answer = chooseBotTeam({ ...base, madeUp, input: teamInput(keys), print: (line) => said.push(line), folder });
      keys.write(`p\n${PASTE}\ndone\n`);
      await vi.waitFor(() => expect(said.at(-1)).toContain("To keep it for next time"));
      keys.end(names.map((name) => `${name}\n`).join(""));
      return { chosen: await answer, said };
    };
    const first = await type("../out", "Sand 1");
    expect(first.said.some((line) => line.startsWith("Use letters, digits"))).toBe(true);
    expect(first.chosen?.label).toBe("your file Sand 1.txt");
    expect(readdirSync(folder)).toEqual(["Sand 1.txt"]);
    expect(statSync(folder).mode & 0o777).toBe(0o700);
    expect(statSync(join(folder, "Sand 1.txt")).mode & 0o777).toBe(0o600);
    const again = await type("Sand 1", "");
    expect(again.said.at(-1)).toContain("There is a team of this name already");
    expect(again.chosen?.label).toBe("the team you pasted");
    chmodSync(folder, 0o500);
    expect((await type("Other")).said.at(-1)).toContain("could not be kept");
    chmodSync(folder, 0o700);
    expect(readFileSync(join(folder, "Sand 1.txt"), "utf8")).toBe(`${PASTE.trim()}\n`);
  });
});

describe("readBotTeam", () => {
  const read = (text: string) => readBotTeam(base, text);

  it("reads the forms a copied team comes in", () => {
    for (const text of [
      PASTE.replace(/ +\n/g, "\n"),
      PASTE.replace(/\n/g, "\r\n"),
      PASTE.replace(/\n/g, "\n\n"),
      `=== [${ACTIVE_FORMAT}] Sand ===\n\n${PASTE}`,
      PASTE.replace(/^EVs:/gm, "SPs:"),
      PASTE.replace(/^Level: 50 *\n/gm, ""),
    ])
      expect(read(text)).toEqual(read(PASTE));
    expect(read(PASTE)).toHaveProperty("team");
  });

  it("names what it cannot read", () => {
    expect(read("")).toEqual({ problems: ["This is not a team in the form that Showdown exports."] });
    expect(read("hello\nworld")).toEqual({ problems: ["This is not a team in the form that Showdown exports.", "Not understood: world"] });
    const broken = { ...engine, sim: { ...engine.sim, Teams: { import: () => { throw new RangeError("broken"); } } } } as unknown as typeof engine;
    expect(() => readBotTeam({ ...base, engine: broken }, PASTE)).toThrow(RangeError);
  });
});

describe("changeTeamOnRequest", () => {
  it("opens the menu for t, says the team for anything else, and stops with the input", async () => {
    const keys = new PassThrough();
    const said: string[] = [];
    const state = { now: { team: [], label: "first" } as BotTeam };
    keys.end("\nwhat\nT\n2\nt\n");
    await changeTeamOnRequest({ ...base, madeUp, input: teamInput(keys), print: (line) => said.push(line) }, state);
    expect(said[0]).toBe("The bot's team: first. To change it, type t and press Enter.");
    expect(state.now.team[0]?.species).toBe("Tyranitar");
    expect(said.filter((line) => line.endsWith("It counts from the next battle you start."))).toHaveLength(1);
  });
});

describe("mainCheckout", () => {
  it("finds the main checkout from a worktree", () => {
    const { dir, remove } = tempDir("checkout");
    try {
      const [main, tree, odd] = [join(dir, "main"), join(dir, "tree"), join(dir, "odd")];
      mkdirSync(join(main, ".git", "worktrees", "tree"), { recursive: true });
      mkdirSync(tree);
      mkdirSync(odd);
      writeFileSync(join(tree, ".git"), `gitdir: ${join(main, ".git", "worktrees", "tree")}\n`);
      writeFileSync(join(odd, ".git"), "something else\n");
      expect(mainCheckout(tree)).toBe(main);
      expect(mainCheckout(main)).toBe(main);
      expect(mainCheckout(odd)).toBe(odd);
      expect(mainCheckout(dir)).toBe(dir);
    } finally {
      remove();
    }
  });
});
