// A small run whose native games are played by a stand-in engine (the pinned Showdown), for the tests of shares: the config, the pool, the policy worker and the
// input of a share.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { BattleBackend } from "@areneon/differential/battle";
import { newStanding, type Standing } from "@areneon/native-engine-bridge";
import { activeFormatSample, actorRule, featureSetup, GOLDEN_FORMAT, loadEngine, type PokemonSet, type PolicyClient, readTrainingRunConfig, type ShareOrder, showdownBattleBackend, trainingTeamPool } from "@areneon/showdown-bridge";
import { BACKEND, classes, entitiesOf, ledgerOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { nativeHost, type NativeBackend } from "../src/native-host.ts";
import { type NativeShareInput, ownNativeOrder } from "../src/native-share.ts";
import { WaveHostError } from "../src/native-wave-host.ts";
import { keepRefusedGame, RerouteError } from "../src/refused-games.ts";

export const engine = loadEngine();
export const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
export const raw = activeFormatSample(JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: Record<string, unknown> };
const backends = JSON.parse(readFileSync(root("fixtures/contracts/v1/training-run-config/valid/native-backend-full.json"), "utf8")).generation.backends;
export const config = readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends } });
export const POLICY = `policy:${"c".repeat(64)}`;
export const ROUTED = `policy:${"d".repeat(64)}`;
export const TEAM = entitiesOf(traceNamed("x"));
export const DIGEST = "0".repeat(64);
export const pair = { of_generation: 0, battle: "1".repeat(64), preview: "2".repeat(64) };
export const code_commit = "3".repeat(40);
export const digest = () => Promise.resolve(DIGEST);
export const pool = trainingTeamPool(engine, config.generation.excluded_abilities);
export const ledger = ledgerOf([{ count: 60, entities: TEAM }]);

/** Games in which the engine offers a wrong list, and where their records go; `kept` is told their files. */
export interface WrongList {
  games: readonly number[];
  dir: string;
  kept?: (file: string) => void;
}

export const client = (): PolicyClient & { beginGame: () => Promise<void> } => ({
  beginGame: () => Promise.resolve(),
  ask(_battle, query) {
    const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
    const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
    return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice: actorRule({ choices: open, pending }), source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_time" } as never);
  },
});

/** The pinned Showdown as the native engine. Every decision is recorded with a digest (`wrong`: the games recorded with another one); `differs` drops the first draws of every game, or of the games it lists; `crash`: the host dies before its first game; `bare` records no decision; `limited`: a replay with forced draws reaches the reference's limit; `wrong_list`: a play with one of these games keeps their records in `dir` and ends with a `RerouteError`; `unfeatured`: so does a play with one of these games, whose feature rows it cannot build. */
export const standIn = (change: { differs?: boolean | readonly number[]; crash?: boolean; wrong?: readonly number[]; skip?: readonly number[]; bare?: boolean; limited?: boolean; wrong_list?: WrongList; unfeatured?: readonly number[] } = {}): NativeBackend & { asked: { games: number[]; skips_of: number | undefined }[] } => {
  const real = showdownBattleBackend(engine) as unknown as BattleBackend;
  const differs = (id: string): boolean => (typeof change.differs === "object" ? change.differs.some((game) => id === `game-${game}`) : change.differs === true);
  const natural: BattleBackend = { ...real, start: (batch) => real.start(batch).map((r, at) => (r.ok && differs(batch[at]?.battle_id as string) ? { ...r, result: { ...r.result, output: { ...r.result.output, draws: [] } } } : r)) as never };
  const host = nativeHost({ engine, command: { bin: "x", prefix: [], dex: "x" }, backend_commit: BACKEND.backend_commit, format_id: GOLDEN_FORMAT, teams: pool.teams, max_turns: config.generation.max_turns, natural: () => natural, forcedBackend: () => real });
  const asked: { games: number[]; skips_of: number | undefined }[] = [];
  return {
    ...host,
    ...(change.limited === true ? { forced: () => Promise.resolve("reference_limit" as const) } : {}),
    asked,
    async *play(entries, tools, ctx) {
      asked.push({ games: entries.map((entry) => entry.game), skips_of: ctx.skips_of });
      if (change.crash === true) throw new WaveHostError("the wave host exited with code 139");
      const wrong = change.wrong_list;
      const listed = entries.filter(({ game }) => wrong?.games.includes(game) === true);
      for (const { game, seed, teams } of listed) {
        const place = { dir: (wrong as WrongList).dir, engine, run: { run_key: config.seeds.run_key, generation: ctx.generation, backend_commit: BACKEND.backend_commit, networks: { preview: pair.preview, battle: pair.battle }, max_turns: config.generation.max_turns, module_sha256: () => null }, known_synthetic: pool.known_synthetic, log: () => undefined, ...(wrong?.kept === undefined ? {} : { kept: wrong.kept }) };
        await keepRefusedGame(place, { attempt: ctx.attempt, format_id: GOLDEN_FORMAT, seed, seats: { p1: POLICY, p2: POLICY }, teams: { p1: pool.teams[teams.p1] as PokemonSet[], p2: pool.teams[teams.p2] as PokemonSet[] } }, { game, cause: "candidate_list", at: [{ player: "p1", turn: 0, request_seq: 1, native: ["x"] }], choices: [] });
      }
      const bare = entries.filter(({ game }) => change.unfeatured?.includes(game) === true).map(({ game }) => game);
      if (listed.length + bare.length > 0) throw new RerouteError(new Set([...listed.map(({ game }) => game), ...bare]), 0, new Map(bare.map((game) => [game, "a table is missing"])));
      const left = new Set(change.skip);
      for (const { game } of entries.filter((entry) => left.has(entry.game))) yield { plan_index: game, skipped: "reader_capacity" };
      for await (const played of host.play(entries.filter((entry) => !left.has(entry.game)), tools, ctx)) {
        if (!("decisions" in played) || change.bare === true) yield played;
        else {
          const tensor_sha256 = change.wrong?.includes(played.plan_index) === true ? "f".repeat(64) : DIGEST;
          yield { ...played, decisions: played.choices.map((c) => ({ player: c.player, request_seq: c.request_seq, tensor_sha256 })) as never };
        }
      }
    },
  };
};
/** Games 0, 2 and 4 of the six are played natively. */
export const even = (plan: readonly { game: number }[], s: Standing) => new Set(s.mode === "native" ? plan.filter((e) => e.game % 2 === 0).map((e) => e.game) : []);
export const common = (backend: NativeBackend) => ({
  options: { engine, config, generation: 1, policy_id: POLICY, client: client(), pool },
  routed_policy_id: ROUTED,
  standing: newStanding(ledger),
  backend,
  forms: { forms: [] } as never,
  classes,
  writers: 2,
  route: even,
  entities: () => TEAM,
});
export type Change = Partial<Omit<NativeShareInput, "order">> & { order?: Partial<ShareOrder> };
/** The input for one share of a full audit, with an order that agrees with what the machine computes. */
export async function shareInput(dir: string, shares: number, share: number, backend: NativeBackend = standIn(), change: Change = {}): Promise<NativeShareInput> {
  const base = { ...common(backend), ...(change.options === undefined ? {} : { options: change.options }), attempt: 1, pair, code_commit };
  const { play, ...own } = await ownNativeOrder(base);
  const order = { schema_version: 1, data_class: "synthetic", ...own, shares, play: { kind: "native", backend_commit: play.backend_commit, admission_hash: play.admission_hash, audit: { kind: "full" }, shadow_games: [...play.native_games] }, ...change.order } as ShareOrder;
  return { ...base, share, dir, audit: { digest }, ...change, order };
}
/** The tiny config with the candidate feature set, its feature configs and a worker that states the set. */
export function featured() {
  const withSet = (hash: string) => readTrainingRunConfig({ ...raw, generation: { ...raw.generation, backends }, model: { ...(raw as unknown as { model: { encoder: object } }).model, encoder: { ...(raw as unknown as { model: { encoder: object } }).model.encoder, options: { candidate_features: { feature_set: "probe-damage/1", feature_set_hash: hash } } } } });
  let hash = "";
  try {
    featureSetup(engine, withSet("0".repeat(64)));
  } catch (error) {
    hash = /computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string;
  }
  const config = withSet(hash);
  const features = (featureSetup(engine, config) as NonNullable<ReturnType<typeof featureSetup>>).configs;
  return { config, features, worker: Object.assign(client(), { featureSet: { feature_set: "probe-damage/1", feature_set_hash: hash } }) };
}
