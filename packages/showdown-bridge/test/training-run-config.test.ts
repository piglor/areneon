import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { battleBackendOf, runConfigHash, readTrainingRunConfig, TrainingRunConfigError } from "../src/index.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const sample = (name: string): Record<string, unknown> =>
  JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/valid/${name}.json`), "utf8")) as Record<string, unknown>;

describe("the TrainingRunConfig reader (ADR-010 §5)", () => {
  it("reads the valid samples and hands back a copy", () => {
    const raw = sample("tiny");
    const config = readTrainingRunConfig(raw);
    expect(config).toEqual(raw);
    expect(config).not.toBe(raw);
    expect(readTrainingRunConfig(sample("no-baselines")).generation.baseline_games).toEqual([]);
  });

  it("reads the committed run configs and the sample that names a team dataset", () => {
    const named = readTrainingRunConfig(sample("team-dataset"));
    expect(named.team_dataset?.path).toBe(".tmp/datasets/train-v1");
    const dir = join(SAMPLES_DIR, "../../config/training");
    for (const file of readdirSync(dir)) {
      const config = readTrainingRunConfig(JSON.parse(readFileSync(join(dir, file), "utf8")));
      expect(config.learner.device).toBe("cuda");
      expect(config.generation.baseline_games.map((b) => b.actor).sort()).toEqual(["actor-rule", "random-legal"]);
      expect(config.team_dataset).toBeDefined();
    }
  });

  it("lets a run name the corrected damage rows, and those of the opponent's sheet only beside the opponent_sheet option", () => {
    expect(readTrainingRunConfig(sample("candidate-features-4")).model.encoder.options?.candidate_features?.feature_set).toBe("probe-damage/4");
    const sheet = sample("candidate-features-sheet") as { model: { encoder: { options: Record<string, unknown> } } };
    expect(readTrainingRunConfig(sheet).model.encoder.options?.candidate_features?.feature_set).toBe("probe-damage-sheet/1");
    delete sheet.model.encoder.options.opponent_sheet;
    expect(() => readTrainingRunConfig(sheet)).toThrow("candidate_features probe-damage-sheet/1 needs the opponent_sheet encoder option");
  });

  it("reads a probe beside the battle backend, which stays the backend a run plays on, and refuses it anywhere else", () => {
    const config = readTrainingRunConfig(sample("native-backend-probe"));
    expect(config.generation.backends?.map((backend) => backend.kind)).toEqual(["battle-native", "probe-native"]);
    expect(battleBackendOf(config)).toEqual(config.generation.backends?.[0]);
    expect(battleBackendOf(readTrainingRunConfig(sample("tiny")))).toBeUndefined();
    const refused = (name: string): unknown => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/reader-invalid/${name}.json`), "utf8"));
    expect(() => readTrainingRunConfig(refused("native-backend-probe-without-features"))).toThrow("needs the candidate_features encoder option");
    for (const name of ["native-backend-probe-alone", "native-backend-probe-first", "native-backend-two-battles"]) expect(() => readTrainingRunConfig(refused(name)), name).toThrow("the battle-native entry comes first");
  });

  it("reads the search distillation blocks and refuses a lone block or a run that cannot carry them (ADR-026 erratum E2)", async () => {
    const config = readTrainingRunConfig(sample("search-distill"));
    expect(config.ppo.search_distill).toEqual({ coef_micro: 1000000, c_scale_micro: 4000000, min_spread_ppm: 20000, aggregate_generations: 4 });
    expect(config.generation.search_labels?.start_generation).toBe(3);
    expect(readTrainingRunConfig(sample("tiny"))).not.toHaveProperty("ppo.search_distill");
    expect(await runConfigHash(config)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("value-warmup"))));
    const withFeatures = (feature_set: string) => ({
      ...config,
      model: { ...config.model, encoder: { ...config.model.encoder, options: { candidate_features: { feature_set, feature_set_hash: "c".repeat(64) } } } },
    });
    for (const allowed of ["probe-damage/1", "probe-damage/4", "probe-damage-belief/1"]) expect(readTrainingRunConfig(withFeatures(allowed)).ppo.search_distill).toBeDefined();
    for (const refused of ["probe-damage/2", "probe-damage/3", "probe-outcome/1"]) expect(() => readTrainingRunConfig(withFeatures(refused))).toThrow("its value reads candidate rows");
  });

  it("reads ppo.shaping, hashes it apart from none and refuses it with search distillation (ADR-010 erratum A11.1)", async () => {
    const shaped = readTrainingRunConfig(sample("potential"));
    expect(shaped.ppo.shaping).toEqual({ coef_micro: 1000000 });
    expect(readTrainingRunConfig(sample("tiny"))).not.toHaveProperty("ppo.shaping");
    expect(await runConfigHash(shaped)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    const refused = JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/reader-invalid/potential-search-distill.json"), "utf8"));
    expect(() => readTrainingRunConfig(refused)).toThrow("ppo.shaping cannot be combined with ppo.search_distill");
    for (const name of ["zero", "fractional", "extra-field"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/potential-${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
  });

  it("reads ppo.aux_moves with its head, hashes it apart from none and refuses either alone (ADR-010 erratum A12.2)", async () => {
    const aux = readTrainingRunConfig(sample("aux-moves"));
    expect(aux.ppo.aux_moves).toEqual({ coef_micro: 50000 });
    expect(aux.model.options).toEqual({ aux_move_head: true });
    expect(readTrainingRunConfig(sample("aux-moves-warm-start")).ppo.value_warmup).toEqual({ generations: 2 });
    expect(await runConfigHash(aux)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    const read = (dir: string, name: string) => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/${dir}/${name}.json`), "utf8"));
    expect(() => readTrainingRunConfig(read("reader-invalid", "aux-moves-no-head"))).toThrow("ppo.aux_moves needs model.options.aux_move_head");
    expect(() => readTrainingRunConfig(read("reader-invalid", "aux-move-head-no-term"))).toThrow("head nothing trains");
    for (const name of ["aux-moves-zero", "aux-moves-extra-field", "aux-move-head-false"]) {
      expect(() => readTrainingRunConfig(read("invalid", name))).toThrow(TrainingRunConfigError);
    }
  });

  it("reads ppo.uniform_kl with both schedules, hashes it apart from none and refuses the profile's violations (ADR-010 erratum A14.1)", async () => {
    const constant = readTrainingRunConfig(sample("uniform-kl-constant"));
    expect(constant.ppo.uniform_kl).toEqual({ coef_micro: 10000, schedule: { kind: "constant" } });
    expect(readTrainingRunConfig(sample("uniform-kl-linear")).ppo.uniform_kl).toEqual({
      coef_micro: 10000,
      schedule: { kind: "linear", final_micro: 0, generations: 20 },
    });
    expect(await runConfigHash(constant)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    expect(readTrainingRunConfig(sample("tiny")).ppo).not.toHaveProperty("uniform_kl");
    for (const name of ["zero", "above-cap", "float", "no-schedule", "extra-field"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/uniform-kl-${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
  });

  it("reads ppo.mirrored_passes, hashes it apart from none and refuses what the learner does not mirror", async () => {
    const mirrored = readTrainingRunConfig(sample("mirrored-passes"));
    expect(mirrored.ppo.mirrored_passes).toEqual({ old_probability: "picture" });
    expect(readTrainingRunConfig(sample("tiny")).ppo).not.toHaveProperty("mirrored_passes");
    expect(await runConfigHash(mirrored)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    const read = (dir: string, name: string) => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/${dir}/mirrored-passes-${name}.json`), "utf8"));
    for (const [name, what] of [
      ["warm-start", "warm_start"],
      ["shared-trunk", "shared_trunk"],
      ["threat-rows", "candidate feature set probe-damage/2"],
      ["illusion", "needs Illusion in generation.excluded_abilities"],
      ["three-picks", "max_picks 4"],
      ["played-target-kl", "target_kl_micro when old_probability is played"],
    ] as const) {
      expect(() => readTrainingRunConfig(read("reader-invalid", name))).toThrow(what);
    }
    for (const name of ["empty", "unknown"]) expect(() => readTrainingRunConfig(read("invalid", name))).toThrow(TrainingRunConfigError);
  });

  it("reads ppo.aux_opponent with its heads, hashes it apart from none and refuses either alone (ADR-010 erratum A14.2)", async () => {
    const opp = readTrainingRunConfig(sample("aux-opponent"));
    expect(opp.ppo.aux_opponent).toEqual({ action_micro: 50000, item_micro: 25000, ability_micro: 25000 });
    expect(opp.model.options).toEqual({ aux_opponent_heads: true });
    expect(readTrainingRunConfig(sample("aux-opponent-action-only")).ppo.aux_opponent).toEqual({ action_micro: 50000 });
    const both = readTrainingRunConfig(sample("aux-opponent-with-aux-moves-warm-start"));
    expect(both.model.options).toEqual({ aux_move_head: true, aux_opponent_heads: true });
    expect(await runConfigHash(opp)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    const read = (dir: string, name: string) => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/${dir}/${name}.json`), "utf8"));
    expect(() => readTrainingRunConfig(read("reader-invalid", "aux-opponent-no-heads"))).toThrow("ppo.aux_opponent needs model.options.aux_opponent_heads");
    expect(() => readTrainingRunConfig(read("reader-invalid", "aux-opponent-heads-no-term"))).toThrow("heads nothing trains");
    expect(() => readTrainingRunConfig(read("reader-invalid", "aux-opponent-empty"))).toThrow("at least one of");
    for (const name of ["aux-opponent-zero", "aux-opponent-extra-field", "aux-opponent-heads-false"]) {
      expect(() => readTrainingRunConfig(read("invalid", name))).toThrow(TrainingRunConfigError);
    }
  });

  it("reads a warm start, hashes it apart from none and refuses the same checkpoint for both roles (ADR-010 erratum A2)", async () => {
    const warm = readTrainingRunConfig(sample("warm-start"));
    expect(warm.warm_start).toEqual({ preview: "a".repeat(64), battle: "b".repeat(64) });
    expect(readTrainingRunConfig(sample("tiny"))).not.toHaveProperty("warm_start");
    expect(await runConfigHash(warm)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    const same = { ...sample("tiny"), warm_start: { preview: "a".repeat(64), battle: "a".repeat(64) } };
    expect(() => readTrainingRunConfig(same)).toThrow(TrainingRunConfigError);
    for (const name of ["short-id", "upper-case", "missing-battle", "extra-field"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/warm-start-${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
  });

  it("reads a start from an earlier run's generation, hashes its two forms apart and refuses a second start", async () => {
    const carried = readTrainingRunConfig(sample("start-from"));
    expect(carried.start_from).toMatchObject({ run_key: "earlier-run", generation: 100, optimiser: "carried" });
    expect(readTrainingRunConfig(sample("tiny"))).not.toHaveProperty("start_from");
    const fresh = readTrainingRunConfig(sample("start-from-fresh-optimiser"));
    expect(new Set(await Promise.all([carried, fresh, readTrainingRunConfig(sample("tiny"))].map(runConfigHash))).size).toBe(3);
    const read = (kind: string, name: string): unknown => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/${kind}/start-from-${name}.json`), "utf8"));
    expect(() => readTrainingRunConfig(read("reader-invalid", "same-id"))).toThrow("start_from: names one checkpoint for both roles");
    expect(() => readTrainingRunConfig(read("reader-invalid", "warm-start"))).toThrow("start_from: cannot be combined with warm_start");
    expect(() => readTrainingRunConfig(read("reader-invalid", "population"))).toThrow("start_from: cannot be combined with a population");
    for (const name of ["generation-zero", "unknown-optimiser", "no-ancestry", "extra-field"]) {
      expect(() => readTrainingRunConfig(read("invalid", name)), name).toThrow("invalid TrainingRunConfig");
    }
  });

  it("reads a Battle-only warm start with its warm-up and anchor, and keeps the both-role record as it was (#1165)", async () => {
    const only = readTrainingRunConfig(sample("warm-start-battle-only"));
    expect(only.warm_start).toEqual({ battle: "b".repeat(64) });
    const both = readTrainingRunConfig(sample("warm-start"));
    expect(await runConfigHash(only)).not.toBe(await runConfigHash(both));
    const companions = readTrainingRunConfig(sample("battle-only-warmup-anchor"));
    expect(companions.ppo.value_warmup).toEqual({ generations: 2 });
    expect(companions.ppo.anchor).toBeDefined();
    const preview = { ...sample("tiny"), warm_start: { preview: "a".repeat(64) } };
    expect(() => readTrainingRunConfig(preview)).toThrow(TrainingRunConfigError);
  });

  it("reads a value warm-up only with a warm start and hashes it apart (ADR-019 section 4)", async () => {
    const warm = readTrainingRunConfig(sample("value-warmup"));
    expect(warm.ppo.value_warmup).toEqual({ generations: 2 });
    expect(readTrainingRunConfig(sample("warm-start")).ppo).not.toHaveProperty("value_warmup");
    expect(await runConfigHash(warm)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("warm-start"))));
    const tiny = sample("tiny") as { ppo: Record<string, unknown> };
    expect(() => readTrainingRunConfig({ ...tiny, ppo: { ...tiny.ppo, value_warmup: { generations: 2 } } })).toThrow(/needs warm_start/);
    for (const name of ["zero", "extra-field", "fractional"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/value-warmup-${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
  });

  it("reads a KL anchor only with a warm start and hashes it apart (ADR-019 section 4)", async () => {
    const constant = readTrainingRunConfig(sample("anchor-constant"));
    expect(constant.ppo.anchor).toEqual({ kl_micro: 100000, schedule: { kind: "constant" } });
    const linear = readTrainingRunConfig(sample("anchor-linear"));
    expect(linear.ppo.anchor?.schedule).toEqual({ kind: "linear", final_micro: 0, generations: 10 });
    expect(readTrainingRunConfig(sample("warm-start")).ppo).not.toHaveProperty("anchor");
    expect(await runConfigHash(constant)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("warm-start"))));
    const tiny = sample("tiny") as { ppo: Record<string, unknown> };
    expect(() => readTrainingRunConfig({ ...tiny, ppo: { ...tiny.ppo, anchor: { kl_micro: 1, schedule: { kind: "constant" } } } })).toThrow(/needs warm_start/);
    for (const name of ["negative-kl", "no-schedule", "linear-zero-generations", "extra-field", "threatened-zero-kl", "threatened-no-schedule", "threatened-extra-field"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/anchor-${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
  });

  it("reads the teacher imitation mix only with a warm start and takes a population (ADR-010 erratum A11.3)", async () => {
    const constant = readTrainingRunConfig(sample("imitation-constant"));
    expect(constant.ppo.imitation).toMatchObject({ coef_micro: 100000, share_ppm: 250000, schedule: { kind: "constant" } });
    const linear = readTrainingRunConfig(sample("imitation-linear"));
    expect(linear.ppo.imitation?.schedule).toEqual({ kind: "linear", final_micro: 0, generations: 10 });
    expect(readTrainingRunConfig(sample("warm-start-battle-only")).ppo).not.toHaveProperty("imitation");
    expect(await runConfigHash(constant)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("warm-start-battle-only"))));
    const populated = readTrainingRunConfig(sample("imitation-population"));
    expect(populated.population).toBeDefined();
    expect(populated.ppo.imitation).toMatchObject({ coef_micro: 100000, share_ppm: 250000 });
    const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/reader-invalid/imitation-no-warm-start.json"), "utf8"));
    expect(() => readTrainingRunConfig(raw)).toThrow(/needs warm_start/);
    for (const name of ["zero-share", "short-hash", "extra-field"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/imitation-${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
  });

  it("reads a threat-targeted anchor with its own rules (ADR-010 erratum A11.2)", async () => {
    const both = readTrainingRunConfig(sample("anchor-threatened"));
    expect(both.ppo.anchor).toEqual({ kl_micro: 100000, schedule: { kind: "constant" }, threatened: { kl_micro: 1000000, schedule: { kind: "constant" } } });
    const only = readTrainingRunConfig(sample("anchor-threatened-only"));
    expect(only.ppo.anchor?.kl_micro).toBe(0);
    expect(await runConfigHash(both)).not.toBe(await runConfigHash(only));
    const reject = (name: string, message: RegExp): void => {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/reader-invalid/${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw), name).toThrow(message);
    };
    reject("anchor-zero-kl", /needs ppo.anchor.threatened/);
    reject("anchor-threatened-no-features", /probe-damage\/2 or probe-outcome\/1/);
    reject("anchor-threatened-features-1", /probe-damage\/2 or probe-outcome\/1/);
  });

  it("reads damage-aware as a scripted baseline and refuses a fourth entry (ADR-018 section 7)", () => {
    const config = readTrainingRunConfig(sample("damage-aware"));
    expect(config.generation.baseline_games.map((b) => b.actor)).toEqual(["random-legal", "actor-rule", "damage-aware"]);
    const tiny = sample("tiny") as { generation: { baseline_games: unknown[] } };
    const four = ["a", "b", "c", "d"].map((n) => ({ actor: "actor-rule", policy_id: `actor-rule@${n}`, games: 1 }));
    expect(() => readTrainingRunConfig({ ...tiny, generation: { ...tiny.generation, baseline_games: four } })).toThrow(TrainingRunConfigError);
  });

  it("reads empty model options, hashes them apart from absent ones and refuses any named option (ADR-010 erratum A4 item 2)", async () => {
    const empty = readTrainingRunConfig(sample("empty-options"));
    expect(empty.model.options).toEqual({});
    expect(empty.model.encoder.options).toEqual({});
    expect(await runConfigHash(empty)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    expect(readTrainingRunConfig(sample("tiny")).model).not.toHaveProperty("options");
    for (const name of ["unknown-model-option", "unknown-encoder-option"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
  });

  it("reads the candidate_features object, hashes it apart and refuses the other shapes (ADR-022 tier A)", async () => {
    const featured = readTrainingRunConfig(sample("candidate-features"));
    expect(featured.model.encoder.options).toEqual({ candidate_features: { feature_set: "probe-damage/1", feature_set_hash: "c".repeat(64) } });
    expect(await runConfigHash(featured)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    const second = readTrainingRunConfig(sample("candidate-features-2"));
    expect(second.model.encoder.options).toEqual({ candidate_features: { feature_set: "probe-damage/2", feature_set_hash: "c".repeat(64) } });
    expect(await runConfigHash(second)).not.toBe(await runConfigHash(featured));
    for (const name of ["candidate-features-true", "candidate-features-short-hash", "candidate-features-unknown-set"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
  });

  it("reads generation.play, hashes it apart and refuses the other shapes and the explicit default (ADR-023 section 1)", async () => {
    expect(readTrainingRunConfig(sample("tiny")).generation).not.toHaveProperty("play");
    const tempered = readTrainingRunConfig(sample("play-temperature"));
    expect(tempered.generation.play).toEqual({ temperature_ppm: 500000 });
    expect(await runConfigHash(tempered)).not.toBe(await runConfigHash(readTrainingRunConfig(sample("tiny"))));
    for (const name of ["play-temperature-zero", "play-temperature-fractional", "play-extra-field", "play-empty"]) {
      const raw = JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/invalid/${name}.json`), "utf8"));
      expect(() => readTrainingRunConfig(raw)).toThrow(TrainingRunConfigError);
    }
    const generation = sample("tiny").generation as Record<string, unknown>;
    expect(() => readTrainingRunConfig({ ...sample("tiny"), generation: { ...generation, play: { temperature_ppm: 1000000 } } })).toThrow("is the default");
  });

  it("reads the optional KL target and refuses zero (ADR-010 erratum A1)", () => {
    expect(readTrainingRunConfig(sample("tiny")).ppo.target_kl_micro).toBeUndefined();
    expect(readTrainingRunConfig(sample("target-kl")).ppo.target_kl_micro).toBe(20000);
    const tiny = sample("tiny") as { ppo: Record<string, unknown> };
    expect(() => readTrainingRunConfig({ ...tiny, ppo: { ...tiny.ppo, target_kl_micro: 0 } })).toThrow(TrainingRunConfigError);
  });

  it("reads the optional learning-rate schedule and refuses a malformed one (ADR-010 erratum A1)", () => {
    expect(readTrainingRunConfig(sample("tiny")).ppo.learning_rate_schedule).toBeUndefined();
    expect(readTrainingRunConfig(sample("constant-schedule")).ppo.learning_rate_schedule).toEqual({ kind: "constant" });
    expect(readTrainingRunConfig(sample("linear-schedule")).ppo.learning_rate_schedule).toEqual({
      kind: "linear",
      final_micro: 100,
      generations: 4,
    });
    const tiny = sample("tiny") as { ppo: Record<string, unknown> };
    for (const bad of [{ kind: "linear", final_micro: 100, generations: 0 }, { kind: "linear", final_micro: 100 }, { kind: "cosine" }, { kind: "constant", generations: 1 }]) {
      expect(() => readTrainingRunConfig({ ...tiny, ppo: { ...tiny.ppo, learning_rate_schedule: bad } })).toThrow(TrainingRunConfigError);
    }
  });

  it("reads the optional entropy schedule, a final of 0 included, and refuses a malformed one (ADR-023 section 3)", () => {
    expect(readTrainingRunConfig(sample("tiny")).ppo.entropy_schedule).toBeUndefined();
    expect(readTrainingRunConfig(sample("entropy-constant")).ppo.entropy_schedule).toEqual({ kind: "constant" });
    expect(readTrainingRunConfig(sample("entropy-linear")).ppo.entropy_schedule).toEqual({ kind: "linear", final_micro: 0, generations: 4 });
    const tiny = sample("tiny") as { ppo: Record<string, unknown> };
    for (const bad of [{ kind: "linear", final_micro: 0, generations: 0 }, { kind: "linear", final_micro: -1, generations: 2 }, { kind: "linear", final_micro: 0 }, { kind: "cosine" }, { kind: "constant", generations: 1 }]) {
      expect(() => readTrainingRunConfig({ ...tiny, ppo: { ...tiny.ppo, entropy_schedule: bad } })).toThrow(TrainingRunConfigError);
    }
  });

  it("refuses a record the schema refuses, naming nothing it was not given", () => {
    expect(() => readTrainingRunConfig({ ...sample("tiny"), notes: "x" })).toThrow(TrainingRunConfigError);
    expect(() => readTrainingRunConfig(null)).toThrow(/invalid TrainingRunConfig/);
  });

  it("hashes the JCS bytes: key order does not matter, a changed setting does", async () => {
    const config = readTrainingRunConfig(sample("tiny"));
    const reordered = readTrainingRunConfig(Object.fromEntries(Object.entries(config).reverse()));
    expect(await runConfigHash(reordered)).toBe(await runConfigHash(config));
    expect(await runConfigHash(config)).toMatch(/^[0-9a-f]{64}$/);
    const changed = readTrainingRunConfig({ ...config, ppo: { ...config.ppo, epochs: config.ppo.epochs + 1 } });
    expect(await runConfigHash(changed)).not.toBe(await runConfigHash(config));
  });

  it("keeps a config without population as it was and reads the population samples (ADR-021)", async () => {
    const tiny = readTrainingRunConfig(sample("tiny"));
    expect(tiny).not.toHaveProperty("population");
    expect(await runConfigHash(tiny)).toBe("853e9e39b7ed10ee57224d43d247e309da5819d713951cbbade42d0556aade16");
    for (const name of ["population", "population-single", "population-member-ppo-exploiters"]) {
      const config = readTrainingRunConfig(sample(name));
      expect(config.population?.shares.ladder_ppm).toBeGreaterThanOrEqual(0);
      expect(await runConfigHash(config)).not.toBe(await runConfigHash(tiny));
    }
    expect(readTrainingRunConfig(sample("population-member-ppo-exploiters")).population?.member_ppo).toHaveLength(2);
  });

  it("takes a Battle-only warm start with a population and refuses a two-role one (ADR-021 slice 5: members need distinct pairs)", () => {
    expect(readTrainingRunConfig(sample("population-warm-start-battle-only")).warm_start).toEqual({ battle: "b".repeat(64) });
    const both = { ...sample("population"), warm_start: { preview: "a".repeat(64), battle: "b".repeat(64) } };
    expect(() => readTrainingRunConfig(both)).toThrow("would give every member the same pair");
  });

  it("refuses the population samples the schema refuses", () => {
    const dir = join(SAMPLES_DIR, "v1/training-run-config/invalid");
    const files = readdirSync(dir).filter((f) => f.startsWith("population-"));
    expect(files).toHaveLength(8);
    for (const file of files) {
      expect(() => readTrainingRunConfig(JSON.parse(readFileSync(join(dir, file), "utf8")))).toThrow(TrainingRunConfigError);
    }
  });
});

// The private label is in no committed sample, so the rules of the owner's teams are tested here, and alike in tests/ml/learner/test_config.py.
describe("the owner's teams in a run config", () => {
  const sample = (name: string): Record<string, unknown> => JSON.parse(readFileSync(join(SAMPLES_DIR, `v1/training-run-config/valid/${name}.json`), "utf8")) as Record<string, unknown>;
  const owner = (change: object = {}) => ({ data_class: "private", snapshot_hash: "a".repeat(64), pool_commitment: "b".repeat(64), share_permille: 150, ...change });
  const read = (change: object, name = "public-teams") => () => readTrainingRunConfig({ ...sample(name), lineage_id: "private-one", private_pool: owner(), ...change });

  it("are taken beside the public ones, in a private- lineage only", () => {
    expect(read({})().private_pool).toEqual(owner());
    expect(read({ lineage_id: "one" })).toThrow("the lineage_id of such a run starts with private-");
  });

  it("are refused with another data class, above the whole of the seats, and where the other plans draw", () => {
    expect(read({ private_pool: owner({ data_class: "synthetic" }) })).toThrow();
    expect(read({ private_pool: owner({ share_permille: 700 }) })).not.toThrow();
    expect(read({ private_pool: owner({ share_permille: 701 }) })).toThrow("the shares together are above 1000");
    expect(read({}, "tiny")).toThrow("private_pool: needs a team_dataset");
    expect(read({ team_dataset: sample("public-teams").team_dataset }, "population")).toThrow("private_pool: cannot be combined with a population");
    expect(read({}, "search-distill")).toThrow("private_pool: cannot be combined with generation.search_labels");
  });
});
