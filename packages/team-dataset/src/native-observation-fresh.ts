// The fresh seeded battles of the native observation sweeps (ADR-033 section 3, #1591).
//
// A fresh battle is `runBattle` on the pinned Showdown with one of the `random-legal` / `uniform-all` / `pending-first` mixes in
// turn, on two teams of the committed fixtures' dev pool, with every seed derived from the head commit: so the battles differ
// per pull request and per night and any of them can be drawn again. A battle is one `Recipe` (seed, teams, mix, actor seeds):
// the recipe alone replays it, which is what the regression corpus (`fixtures/native-observation/regressions/<seed>.json`)
// commits. `playRecipe` is the only way a battle is played, so a replayed regression is the battle that failed.
//
// The battle file written for the harness has the shape of the committed corpora (`channels.<seat>.lines`, `teams`), so the
// references and the Rust driver read it like any other. Nothing here is a game rule: the engine judges every choice.
import { type Engine, type GenerationTeamPool, leagueGameStreams, type Player, type PokemonSet, runBattle } from "@areneon/showdown-bridge";
import { sweepActors, type SweepMix } from "./reducer-sweep.ts";

/** The mixes of a sweep, in turn. */
export const FRESH_MIXES = ["random-legal", "uniform-all", "pending-first"] as const satisfies readonly SweepMix[];
export type FreshMix = (typeof FRESH_MIXES)[number];

/** The turn limit of a fresh battle (the training run config's own). */
export const FRESH_MAX_TURNS = 100;

export class FreshUsageError extends Error {
  override name = "FreshUsageError";
}

/** Everything that replays one battle. */
export interface Recipe {
  schema_version: 1;
  seed: string;
  mix: FreshMix;
  /** The run key and index it was drawn at; informative (a replay never needs them). */
  run_key: string;
  index: number;
  teams: Record<Player, PokemonSet[]>;
  actor_seeds: Record<Player, number>;
  max_turns: number;
}

/** What playing a recipe gave: the harness's battle file, or the failure of the battle itself (a finding). */
export type Played = { kind: "played"; file: Record<string, unknown> } | { kind: "failed"; failure: { kind: string; message: string } };

/** The run key of a head commit: 40 lower-case hex digits, refused otherwise so a typo cannot make a sweep of nothing special. */
export function runKeyOf(commit: string): string {
  if (!/^[0-9a-f]{40}$/.test(commit)) throw new FreshUsageError("--commit is 40 lower-case hex digits");
  return `native-observation/${commit}`;
}

/** The hex digits of a recipe's seed, which name its files. */
export const seedHex = (recipe: Pick<Recipe, "seed">): string => {
  const match = /^sodium,([0-9a-f]{32})$/.exec(recipe.seed);
  if (match === null) throw new FreshUsageError("a seed is sodium, and 32 lower-case hex digits");
  return match[1] as string;
};

/** Battle `index` of a sweep: the mix by turn, the seed, teams and actor seeds from (run key, mix, index) alone. */
export function freshRecipe(pool: GenerationTeamPool, runKey: string, index: number): Recipe {
  const mix = FRESH_MIXES[index % FRESH_MIXES.length] as FreshMix;
  const streams = leagueGameStreams(`${runKey}/${mix}`, 1, index);
  return {
    schema_version: 1,
    seed: streams.seed,
    mix,
    run_key: runKey,
    index,
    teams: {
      p1: pool.teams[streams.team_draws.p1 % pool.teams.length] as PokemonSet[],
      p2: pool.teams[streams.team_draws.p2 % pool.teams.length] as PokemonSet[],
    },
    actor_seeds: { p1: streams.baseline_seed, p2: (streams.baseline_seed ^ 0x9e3779b9) >>> 0 },
    max_turns: FRESH_MAX_TURNS,
  };
}

/** The recipes of a sweep of `battles` fresh battles. */
export function freshRecipes(pool: GenerationTeamPool, commit: string, battles: number): Recipe[] {
  const key = runKeyOf(commit);
  return Array.from({ length: battles }, (_, index) => freshRecipe(pool, key, index));
}

/** Play a recipe. A battle that does not finish is `failed`, not thrown: the failure is the finding. */
export async function playRecipe(engine: Engine, formatId: string, recipe: Recipe): Promise<Played> {
  const chosen = sweepActors(recipe.mix, recipe.actor_seeds);
  try {
    const record = await runBattle({
      engine,
      formatId,
      seed: recipe.seed,
      teams: recipe.teams,
      actors: { p1: chosen.p1.actor, p2: chosen.p2.actor },
      maxTurns: recipe.max_turns,
    });
    const id = seedHex(recipe);
    const channel = (player: Player) => ({ schema_version: 1, data_class: "synthetic", player, lines: record.channels[player] });
    return {
      kind: "played",
      file: {
        schema_version: 1,
        data_class: "synthetic",
        provenance: `synthetic: ${recipe.mix} on the dev teams of the committed fixtures, seeded from the head commit (ADR-033 section 3)`,
        id,
        seed: recipe.seed,
        actor_seeds: recipe.actor_seeds,
        teams: recipe.teams,
        winner: record.winner,
        turns: record.turns,
        channels: { p1: channel("p1"), p2: channel("p2") },
      },
    };
  } catch (error) {
    return { kind: "failed", failure: { kind: (error as Error).name, message: (error as Error).message.slice(0, 400) } };
  }
}

const whole = (flag: string, text: string | undefined, least: number): number => {
  if (text === undefined || !/^\d+$/.test(text) || Number(text) < least || !Number.isSafeInteger(Number(text))) throw new FreshUsageError(`${flag} is a whole number of at least ${least}`);
  return Number(text);
};

export interface FreshArgs {
  commit: string;
  battles: number;
  out: string;
  regressions: string;
}

const FLAGS = ["--commit", "--battles", "--out", "--regressions"];

/** Strict `--flag value` parsing: an unknown flag, a missing, repeated or empty value, or a count that is not a whole number is refused. */
export function parseFreshArgs(argv: readonly string[]): FreshArgs {
  const values = new Map<string, string>();
  for (let i = 0; i < argv.length; i += 2) {
    const flag = argv[i] as string;
    if (!FLAGS.includes(flag)) throw new FreshUsageError(`unknown argument ${flag}`);
    const value = argv[i + 1];
    if (value === undefined || value === "" || value.startsWith("--")) throw new FreshUsageError(`${flag} needs a value`);
    if (values.has(flag)) throw new FreshUsageError(`${flag} is given twice`);
    values.set(flag, value);
  }
  const need = (flag: string): string => {
    const value = values.get(flag);
    if (value === undefined) throw new FreshUsageError(`${flag} is required`);
    return value;
  };
  const commit = need("--commit");
  runKeyOf(commit);
  return { commit, battles: whole("--battles", need("--battles"), 1), out: need("--out"), regressions: need("--regressions") };
}
