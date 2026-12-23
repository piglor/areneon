// The scripted battles: each written to reach one rare interaction that random play practically never shows, with every choice of both
// players in the file. A battle is cut at its own `max_turns`, so a file holds exactly the choices its turns ask for. `shows` is the
// interaction as the public lines the pinned engine prints for it: a battle that no longer prints them no longer tests what it was written for.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { PokemonSet } from "./engine.ts";
import { GOLDEN_DIR } from "./golden.ts";
import { type Actor, declareReadsLegal, type Player } from "./runner.ts";

export const SCRIPTED_DIR = join(GOLDEN_DIR, "scripted");

export interface ScriptedBattleFile {
  schema_version: 1;
  data_class: "synthetic";
  provenance: string;
  id: string;
  /** What the battle reaches, in one sentence. */
  what: string;
  seed: string;
  max_turns: number;
  teams: Record<Player, PokemonSet[]>;
  /** Each player's choices in the order the engine asks for them. */
  choices: Record<Player, string[]>;
  /** Public lines that follow each other in the battle. */
  shows: string[];
}

/** The battle asks for a choice its script does not have. */
export class ScriptEndedError extends Error {
  override name = "ScriptEndedError";
}

/** The committed scripted battles, by file name. */
export function loadScriptedCorpus(dir: string = SCRIPTED_DIR): ScriptedBattleFile[] {
  return readdirSync(dir)
    .filter((name) => name.endsWith(".json"))
    .sort()
    .map((name) => JSON.parse(readFileSync(join(dir, name), "utf8")) as ScriptedBattleFile);
}

/** An actor that gives the script's choices one after the other, whatever it is asked. */
export function scriptedActor(choices: readonly string[]): Actor {
  let next = 0;
  return declareReadsLegal((request) => {
    const choice = choices[next];
    if (choice === undefined) throw new ScriptEndedError(`${request.player}: the script has ${choices.length} choices and the battle asks for another`);
    next += 1;
    return choice;
  }, false);
}
