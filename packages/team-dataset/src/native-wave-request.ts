// The wave request, the one JSON line a wave host process reads (ADR-032 section 7, M-C MC-7). A real host (the Python process around the Rust wave loop)
// cannot rebuild a run's teams, seats or sampling from the run config safely, so the request carries them, and nothing else:
//
//  - `teams`: only the pool indices the entries use, each with its pool hash, its packed form (what the engine is given) and its set JSON;
//  - per entry: the seat code of each seat (0 policy, 1 actor-rule, 2 random-legal, 3 the native `damage-aware@v3`; anything else is refused; a request that seats 3 is served only by a host given the seat's admitted record, which the host checks and the request does not carry) and the
//    `baseline_seed` that seeds a scripted seat's stream;
//    and, for an open-sheet game of a run with `sheet_regimes`, `regime: "open"` (the host plays the entry on the open format's export and records its channels as open);
//    an entry without the field is closed, byte for byte what it was before the field existed;
//  - `sampling`: how the policy seats choose (mode, temperature in ppm, truncation threshold in ppm, 0 for none), from the run config;
//  - `inference_env_path`: where the host writes `inference-env.json` (ADR-032 section 4) inside the generation;
//  - `max_turns` (optional): the turn at which the engine stops a game and writes no result line (the record has no winner), the run config's `generation.max_turns`. Absent, the host plays
//    `WAVE_DEFAULT_MAX_TURNS` (100) and the request is byte for byte what it was before the field existed.
//
// Player perspective only: the request is what the host PLAYS (both seats' teams are the host's to play, as they are the engine's input); it holds no
// observation, no log, no verdict and no hidden information of any seat, and the host builds each seat's model input from that seat's own channel alone.
// The request is versioned (`request_format`); an unknown value, an unknown field, a non-integer number or a team the entries do not use is refused. Integers
// only. Operational: nothing here is hashed, and `threads` (the `--native-threads` override included) moves no identity.
import type { Engine, GamePlan, PokemonSet } from "@areneon/showdown-bridge";

export const WAVE_REQUEST_FORMAT = "wave-request/1";

/** What a host plays when the request names no `max_turns`: the limit of every request written before the field existed. */
export const WAVE_DEFAULT_MAX_TURNS = 100;

/** Seat codes of a plan entry. */
export const SEAT_POLICY = 0;
export const SEAT_ACTOR_RULE = 1;
export const SEAT_RANDOM_LEGAL = 2;
export const SEAT_DAMAGE_AWARE = 3;

/** The one damage-aware baseline the native seat plays (its record is `config/baselines/damage-aware.v3.json`). */
export const DAMAGE_AWARE_POLICY_ID = "damage-aware@v3";

export class WaveRequestError extends Error {
  override name = "WaveRequestError";
}

export interface WaveSampling {
  mode: "sample" | "argmax";
  /** 1 to 1,000,000 (1,000,000 is temperature 1). */
  temperature_ppm: number;
  /** 0 (no truncation) to 999,999: choices below this probability share are dropped. */
  truncation_min_ppm: number;
}

export interface WaveTeam {
  /** The pool index the entries name. */
  index: number;
  hash: string;
  packed: string;
  sets: PokemonSet[];
}

export interface WaveEntry {
  game: number;
  seed: string;
  teams: { p1: number; p2: number };
  seats: { p1: number; p2: number };
  baseline_seed: number;
  /** `"open"`: the game is played in the open-sheet format (`|showteam|` lines in both channels); absent: the closed format. */
  regime?: "open";
}

/** What an attempt asks of the wave host: the natively routed plan entries, in plan order, and what the attempt is. */
export interface WaveRequest {
  request_format: typeof WAVE_REQUEST_FORMAT;
  generation: number;
  attempt: number;
  ledger_hash: string;
  policy_id: string;
  /** Rust engine threads the thread budget (or `--native-threads`) leaves the wave. */
  threads: number;
  sampling: WaveSampling;
  inference_env_path: string;
  /** The turn at which the engine stops a game with no result line (no winner); absent means `WAVE_DEFAULT_MAX_TURNS`. */
  max_turns?: number;
  /** Sorted by index, unique, exactly the indices the entries use. */
  teams: WaveTeam[];
  entries: WaveEntry[];
}

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isCount = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 0;
const isText = (value: unknown): value is string => typeof value === "string" && value !== "";
const closed = (what: string, value: Record<string, unknown>, keys: readonly string[]): void => {
  for (const key of Object.keys(value)) if (!keys.includes(key)) throw new WaveRequestError(`${what} has an unknown field`);
};
const SEATS = ["p1", "p2"] as const;

const SEAT_RULE = "a seat code is 0 (policy), 1 (actor-rule), 2 (random-legal) or 3 (damage-aware)";

const seatCode = (value: unknown): number => {
  if (value !== SEAT_POLICY && value !== SEAT_ACTOR_RULE && value !== SEAT_RANDOM_LEGAL && value !== SEAT_DAMAGE_AWARE) throw new WaveRequestError(SEAT_RULE);
  return value;
};

const samplingOf = (value: unknown): WaveSampling => {
  if (!isObject(value)) throw new WaveRequestError("the request's sampling is an object");
  closed("sampling", value, ["mode", "temperature_ppm", "truncation_min_ppm"]);
  const { mode, temperature_ppm: temperature, truncation_min_ppm: truncation } = value;
  const ok = (mode === "sample" || mode === "argmax") && Number.isSafeInteger(temperature) && (temperature as number) >= 1 && (temperature as number) <= 1_000_000 && Number.isSafeInteger(truncation) && (truncation as number) >= 0 && (truncation as number) <= 999_999;
  if (!ok) throw new WaveRequestError("the request's sampling is a mode, a temperature_ppm of 1 to 1000000 and a truncation_min_ppm of 0 to 999999");
  if (mode === "argmax" && (temperature !== 1_000_000 || truncation !== 0)) throw new WaveRequestError("the request's sampling in argmax mode has no temperature or truncation");
  return { mode, temperature_ppm: temperature as number, truncation_min_ppm: truncation as number };
};

/** The checked form of a wave request, or a `WaveRequestError` naming the rule. */
export function parseWaveRequest(value: unknown): WaveRequest {
  if (!isObject(value)) throw new WaveRequestError("a wave request is an object");
  if (value.request_format !== WAVE_REQUEST_FORMAT) throw new WaveRequestError(`the request_format of a wave request is ${WAVE_REQUEST_FORMAT}`);
  closed("a wave request", value, ["request_format", "generation", "attempt", "ledger_hash", "policy_id", "threads", "sampling", "inference_env_path", "max_turns", "teams", "entries"]);
  if (!isCount(value.generation) || !isCount(value.attempt)) throw new WaveRequestError("the generation and the attempt of a wave request are whole numbers");
  if (!isText(value.ledger_hash) || !isText(value.policy_id)) throw new WaveRequestError("the ledger_hash and the policy_id of a wave request are text");
  if (!isCount(value.threads) || value.threads < 1) throw new WaveRequestError("the threads of a wave request are a whole number of at least 1");
  if (!isText(value.inference_env_path)) throw new WaveRequestError("the inference_env_path of a wave request is a path");
  if (value.max_turns !== undefined && (!isCount(value.max_turns) || value.max_turns < 1 || value.max_turns > 0xffffffff)) throw new WaveRequestError("the max_turns of a wave request is a 32-bit whole number of at least 1");
  const sampling = samplingOf(value.sampling);
  if (!Array.isArray(value.teams) || !Array.isArray(value.entries)) throw new WaveRequestError("a wave request carries the teams its entries use, and its entries");
  if (value.teams.length === 0 && value.entries.length > 0) throw new WaveRequestError("a wave request carries the teams its entries use");
  const teams: WaveTeam[] = value.teams.map((raw: unknown) => {
    if (!isObject(raw)) throw new WaveRequestError("a team of a wave request is an object");
    closed("a team", raw, ["index", "hash", "packed", "sets"]);
    if (!isCount(raw.index) || !isText(raw.hash) || !isText(raw.packed) || !Array.isArray(raw.sets) || raw.sets.length === 0 || !raw.sets.every(isObject)) throw new WaveRequestError("a team of a wave request has an index, a hash, its packed form and its sets");
    return { index: raw.index, hash: raw.hash, packed: raw.packed, sets: raw.sets as unknown as PokemonSet[] };
  });
  for (let i = 1; i < teams.length; i++) if ((teams[i] as WaveTeam).index <= (teams[i - 1] as WaveTeam).index) throw new WaveRequestError("the teams of a wave request are sorted by index and unique");
  const held = new Set(teams.map((team) => team.index));
  const used = new Set<number>();
  const entries: WaveEntry[] = value.entries.map((raw: unknown) => {
    if (!isObject(raw)) throw new WaveRequestError("an entry of a wave request is an object");
    closed("an entry", raw, raw.regime === undefined ? ["game", "seed", "teams", "seats", "baseline_seed"] : ["game", "seed", "teams", "seats", "baseline_seed", "regime"]);
    if (raw.regime !== undefined && raw.regime !== "open") throw new WaveRequestError("an entry's regime is open (a closed entry names none)");
    if (!isCount(raw.game) || !isText(raw.seed) || !isCount(raw.baseline_seed) || raw.baseline_seed > 0xffffffff) throw new WaveRequestError("an entry of a wave request has a game, a seed and a 32-bit baseline_seed");
    if (!isObject(raw.teams) || !isObject(raw.seats)) throw new WaveRequestError("an entry of a wave request names its teams and its seats");
    closed("an entry's teams", raw.teams, SEATS);
    closed("an entry's seats", raw.seats, SEATS);
    const named = { p1: raw.teams.p1, p2: raw.teams.p2 };
    for (const seat of SEATS) {
      const index = named[seat];
      if (!isCount(index) || !held.has(index)) throw new WaveRequestError("an entry names a team the request does not carry");
      used.add(index);
    }
    return { game: raw.game, seed: raw.seed, teams: named as WaveEntry["teams"], seats: { p1: seatCode(raw.seats.p1), p2: seatCode(raw.seats.p2) }, baseline_seed: raw.baseline_seed, ...(raw.regime === undefined ? {} : { regime: "open" as const }) };
  });
  for (const index of held) if (!used.has(index)) throw new WaveRequestError("a wave request carries a team no entry uses");
  return { request_format: WAVE_REQUEST_FORMAT, generation: value.generation, attempt: value.attempt, ledger_hash: value.ledger_hash, policy_id: value.policy_id, threads: value.threads, sampling, inference_env_path: value.inference_env_path, ...(value.max_turns === undefined ? {} : { max_turns: value.max_turns }), teams, entries };
}

/** The seat codes of a plan entry: self-play is both seats the policy; a baseline game gives the policy seat 0 and the other seat the baseline's code. */
export function seatCodes(entry: GamePlan): { p1: number; p2: number } {
  if (entry.opponent === "self") return { p1: SEAT_POLICY, p2: SEAT_POLICY };
  const { actor, policy_id: policyId } = entry.opponent;
  const code = actor === "actor-rule" ? SEAT_ACTOR_RULE : actor === "random-legal" ? SEAT_RANDOM_LEGAL : actor === "damage-aware" && policyId === DAMAGE_AWARE_POLICY_ID ? SEAT_DAMAGE_AWARE : null;
  if (code === null) throw new WaveRequestError(`${SEAT_RULE}: this baseline is not a wave seat`);
  if (entry.policy_seat === "both") throw new WaveRequestError("a baseline game gives the policy one seat");
  return entry.policy_seat === "p1" ? { p1: SEAT_POLICY, p2: code } : { p1: code, p2: SEAT_POLICY };
}

export interface BuildWaveRequestInput {
  engine: Engine;
  /** The run's pool, in pool order: indices into it are the plan's. */
  teams: readonly (readonly PokemonSet[])[];
  team_hashes: readonly string[];
  plan: readonly GamePlan[];
  ctx: { generation: number; attempt: number; ledger_hash: string };
  policy_id: string;
  threads: number;
  sampling: WaveSampling;
  inference_env_path: string;
  /** The run config's `generation.max_turns`; left out, the request names none and the host plays its default. */
  max_turns?: number;
  /** A run with `sheet_regimes`: the open-sheet format's id. A plan entry of that format is an open entry (`regime: "open"`); any other entry is closed. */
  open_format?: string;
}

/** The request for an attempt's natively routed plan entries; checked by `parseWaveRequest` before it is handed out. */
export function buildWaveRequest(input: BuildWaveRequestInput): WaveRequest {
  const indices = [...new Set(input.plan.flatMap((entry) => [entry.teams.p1, entry.teams.p2]))].sort((a, b) => a - b);
  const teams = indices.map((index) => {
    const sets = input.teams[index];
    const hash = input.team_hashes[index];
    if (sets === undefined || hash === undefined) throw new WaveRequestError("a plan entry names a team outside the pool");
    return { index, hash, packed: input.engine.sim.Teams.pack(sets as PokemonSet[]), sets: structuredClone(sets) as PokemonSet[] };
  });
  const entries = input.plan.map((entry) => {
    const open = input.open_format !== undefined && entry.format_id === input.open_format;
    if (open && entry.opponent !== "self") throw new WaveRequestError("a baseline game is played in the closed format only");
    return { game: entry.game, seed: entry.seed, teams: { p1: entry.teams.p1, p2: entry.teams.p2 }, seats: seatCodes(entry), baseline_seed: entry.baseline_seed, ...(open ? { regime: "open" as const } : {}) };
  });
  return parseWaveRequest({ request_format: WAVE_REQUEST_FORMAT, generation: input.ctx.generation, attempt: input.ctx.attempt, ledger_hash: input.ctx.ledger_hash, policy_id: input.policy_id, threads: input.threads, sampling: input.sampling, inference_env_path: input.inference_env_path, ...(input.max_turns === undefined ? {} : { max_turns: input.max_turns }), teams, entries });
}

/**
 * The request cut into `shards` requests for the workers of the ADR-034 path: the entries dealt round-robin by their position in the request (so a worker's share is
 * a spread of the plan, not a block of it), each shard keeping plan order and carrying exactly the teams its entries use. The engine threads are shared out
 * (at least 1 each). Every shard is a request `parseWaveRequest` accepts, so a worker reads it as it reads a whole one. A game's answer does not depend on which worker plays it.
 * `shards` is at least 1 and at most the number of entries (a request without entries is one empty shard).
 */
export function splitWaveRequest(request: WaveRequest, shards: number): WaveRequest[] {
  if (!Number.isSafeInteger(shards) || shards < 1 || (request.entries.length > 0 && shards > request.entries.length) || (request.entries.length === 0 && shards !== 1)) throw new WaveRequestError("a wave request is cut into 1 to as many shards as it has entries");
  const threads = Math.max(1, Math.floor(request.threads / shards));
  return Array.from({ length: shards }, (_, shard) => {
    const entries = request.entries.filter((_entry, position) => position % shards === shard);
    const used = new Set(entries.flatMap((entry) => [entry.teams.p1, entry.teams.p2]));
    return parseWaveRequest({ ...request, threads, teams: request.teams.filter((team) => used.has(team.index)), entries });
  });
}
