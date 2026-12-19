// The M-C window's gates: the plan reader, every precondition (pass and refuse), and the verdict (go, no-go, void, incomplete).
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { ACTIVE_FORMAT, jcs, type Json } from "@areneon/showdown-bridge";
import type { ThroughputRecord } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { auditModeOf, auditStrideOf, checkPreconditions, evaluateWindow, type Facts, planHashOf, readWindowPlan, renderVerdict, WindowPlanError } from "../../src/throughput/mc-window.ts";

const root = new URL("../../../../", import.meta.url);
const PLAN_TEXT = readFileSync(new URL("config/throughput/mc-window.json", root), "utf8");
const PLAN = readWindowPlan(PLAN_TEXT);

describe("the committed window plan", () => {
  it("is the ADR-031 floor and target, 3 repeats of at least 2,000 games, and every M-C slice", () => {
    expect(PLAN).toMatchObject({ floor_permille: 10_000, target_permille: 20_000, repeats: 3, min_games: 2000, max_game_processes: 6, min_free_ram_gib: 3, game_processes: [4, 6] });
    expect(PLAN.audit_mode).toBe("sampled:13");
    expect(PLAN.slices.map((s) => s.id)).toEqual(expect.arrayContaining(["MC-1", "MC-9", "MC-10", "MC-11", "MC-12", "MC-GATES", "MC-DA"]));
  });
  it("is closed: a missing or extra field, a bad number, a floor above the target, another format are refused", () => {
    const edit = (change: (plan: Record<string, unknown>) => void): string => {
      const plan = JSON.parse(PLAN_TEXT) as Record<string, unknown>;
      change(plan);
      return JSON.stringify(plan);
    };
    expect(() => readWindowPlan("{")).toThrow(WindowPlanError);
    expect(() => readWindowPlan("[]")).toThrow(/an object/);
    expect(() => readWindowPlan(edit((p) => { p.extra = 1; }))).toThrow(/exactly its fields/);
    expect(() => readWindowPlan(edit((p) => { delete p.repeats; }))).toThrow(/exactly its fields/);
    expect(() => readWindowPlan(edit((p) => { p.format = "mc-window/1"; }))).toThrow(/unknown format/);
    expect(() => readWindowPlan(edit((p) => { p.repeats = 1.5; }))).toThrow(/whole numbers/);
    expect(() => readWindowPlan(edit((p) => { p.native_threads = [1, 1]; }))).toThrow(/whole numbers/);
    expect(() => readWindowPlan(edit((p) => { p.slices = [{ id: "MC-1" }]; }))).toThrow(/whole numbers/);
    expect(() => readWindowPlan(edit((p) => { p.floor_permille = 30_000; }))).toThrow(/floor is above/);
    for (const bad of ["off", "sampled:0", 5, ""]) expect(() => readWindowPlan(edit((p) => { p.audit_mode = bad; }))).toThrow(WindowPlanError);
    expect(readWindowPlan(edit((p) => { p.audit_mode = "full"; })).audit_mode).toBe("full");
  });
  it("has a new plan hash for any change of the plan, the audit mode included", () => {
    const hash = planHashOf(PLAN);
    expect(hash).toMatch(/^[0-9a-f]{64}$/);
    expect(planHashOf(readWindowPlan(PLAN_TEXT))).toBe(hash);
    expect(planHashOf({ ...PLAN, audit_mode: "full" })).not.toBe(hash);
    expect(planHashOf({ ...PLAN, audit_mode: "sampled:25" })).not.toBe(hash);
    expect(planHashOf({ ...PLAN, repeats: 4 })).not.toBe(hash);
  });
  it("carries the native workers (0: the in-process host), a whole number from 0 to 999, in the plan and its hash", () => {
    const edit = (value: unknown): string => JSON.stringify({ ...JSON.parse(PLAN_TEXT) as Record<string, unknown>, native_workers: value });
    expect(PLAN.native_workers).toBe(0);
    expect(readWindowPlan(edit(12)).native_workers).toBe(12);
    expect(readWindowPlan(edit(999)).native_workers).toBe(999);
    for (const bad of [-1, 1000, 1.5, "4", null]) expect(() => readWindowPlan(edit(bad)), String(bad)).toThrow(/native_workers/);
    expect(() => readWindowPlan(JSON.stringify(Object.fromEntries(Object.entries(JSON.parse(PLAN_TEXT) as object).filter(([key]) => key !== "native_workers"))))).toThrow(/exactly its fields/);
    expect(planHashOf({ ...PLAN, native_workers: 12 })).not.toBe(planHashOf(PLAN));
    expect(planHashOf({ ...PLAN, native_workers: 12 })).not.toBe(planHashOf({ ...PLAN, native_workers: 13 }));
  });
  it("maps an audit mode to the stride the records carry", () => {
    expect([auditStrideOf("full"), auditStrideOf("sampled:13")]).toEqual([0, 13]);
  });
});

describe("auditModeOf", () => {
  it("defaults to full, takes sampled:<stride>, refuses off and anything else", () => {
    expect(auditModeOf(undefined)).toBe("full");
    expect(auditModeOf("")).toBe("full");
    expect(auditModeOf("full")).toBe("full");
    expect(auditModeOf("sampled:13")).toBe("sampled:13");
    for (const bad of ["off", "sampled:0", "sampled:", "sampled:x", "FULL"]) expect(() => auditModeOf(bad)).toThrow(/never off/);
  });
});

// A coherent world: a small full-tier battle ledger, the real probe ledger, a seat record over it, all at one pair of pins.
const PROBE = readFileSync(new URL(`config/backends/${ACTIVE_FORMAT}.native-probe.admission.27c735b6-f1623a2d.jsonl`, root), "utf8");
const probeHeader = (JSON.parse(PROBE.split("\n")[0] as string) as { header: { backend: { backend_commit: string }; showdown_commit: string } }).header;
const NINJASK = probeHeader.backend.backend_commit;
const SHOWDOWN = probeHeader.showdown_commit;
const PIN = SHOWDOWN;
const CORPORA = [{ id: "fresh-x", kind: "fresh", battles: 200_000 }];
const ENTITY = { admitted: true, exercised: 1, id: "move:p" };
const headerOfLedger = (over: Record<string, unknown> = {}, backend: string = NINJASK) => ({ backend: { backend_commit: backend, backend_format: 1, kind: "battle-native" }, corpora: CORPORA, showdown_commit: PIN, tier: "full", ...over });
/** A ledger as lines: a header (the pins, the tier, the corpora; no hash) and one entity line. */
const lines = (over: Record<string, unknown> = {}, backend: string = NINJASK): string => `${JSON.stringify({ header: headerOfLedger(over, backend) })}\n${JSON.stringify({ entity: ENTITY })}\n`;
/** The hash of a ledger as the ledger tool defines it: SHA-256 of the JCS of the header with its entities, pairs and revocations. */
const hashOf = (over: Record<string, unknown> = {}, backend: string = NINJASK): string => createHash("sha256").update(jcs({ ...headerOfLedger(over, backend), entities: [ENTITY], pairs: [], revoked: [] } as unknown as Json)).digest("hex");
/** A routing form's lines: the ledger's header and the hash it names. */
const form = (over: Record<string, unknown> = {}, backend: string = NINJASK, hash: string = hashOf()): string => lines({ admission_hash: hash, ...over }, backend);
const LEDGER_TEXT = lines();
const FORM_TEXT = form();
const SEAT = { backend_commit: "a".repeat(40), verify: { code: 0, detail: "decisions 200000 (floor 200000), differences 0, admitted true" } };
const BACKEND = { kind: "battle-native", backend_format: 1, backend_commit: NINJASK, admission_hash: hashOf(), routing_format: 2, tier: "full" };
const CONFIG = { generation: { games: 2048, backends: [BACKEND], baseline_games: [{ actor: "damage-aware", policy_id: "damage-aware@v3", games: 64 }] }, model: { encoder: { options: {} } } };
const WORKER_FACTS: Facts["wave_workers"] = { worker_ready: true, build: { fork_commit: NINJASK, worker: "bin/areneon-wave-worker" }, service_command: ["py", "-m", "areneon_ml.native_play.service", "--worker-bin", "/w"], service_worker_is_ours: true };
const facts = (over: Partial<Facts> = {}): Facts => ({
  git: { branch: "main", clean: true, head: "f".repeat(40), subjects: PLAN.slices.map((s) => `feat: slice ${s.id} (#${s.pr})`), showdown_gitlink: PIN, ninjask_gitlink: NINJASK, seat_backend_is_ancestor: true },
  pinned: { showdown: PIN, ninjask: NINJASK },
  module_build: { fork_commit: NINJASK, fork_clean: true }, wave_extension: true,
  wave_workers: WORKER_FACTS, battle_form: FORM_TEXT, battle_ledger: LEDGER_TEXT, probe_ledger: PROBE, seat: SEAT,
  guard: { code: 0, detail: "idle: every condition holds" }, l1_pid: 4242, l1_alive: false, game_processes: 0, mem_available_kib: 20 * 1024 * 1024, other_runs: [],
  run_config: CONFIG, audit_mode: PLAN.audit_mode, ...over,
});
const failed = (over: Partial<Facts>): string[] => checkPreconditions(PLAN, facts(over)).filter((c) => !c.ok).map((c) => c.name);

describe("checkPreconditions", () => {
  it("passes a coherent window, every check once, in the runbook's order", () => {
    const checks = checkPreconditions(PLAN, facts());
    expect(checks.filter((c) => !c.ok)).toEqual([]);
    expect(checks.map((c) => c.name)).toEqual(["branch", "clean tree", "slices", "pins", "module build", "wave extension", "wave workers", "wave service", "battle ledger", "probe ledger", "damage-aware admission", "idle guard", "l1 stopped", "game processes", "free RAM", "no other work", "run config", "audit mode"]);
  });
  it("needs no worker and no service for a plan on the in-process host, and says so", () => {
    const checks = checkPreconditions(PLAN, facts({ wave_workers: { worker_ready: false, build: null, service_command: null, service_worker_is_ours: false } }));
    expect(checks.filter((c) => !c.ok)).toEqual([]);
    expect(checks.filter((c) => c.name.startsWith("wave "))).toEqual(expect.arrayContaining([expect.objectContaining({ name: "wave workers", detail: expect.stringContaining("in-process") })]));
  });
  describe("with native workers in the plan", () => {
    const WITH = { ...PLAN, native_workers: 8 };
    const w = (over: Partial<Facts["wave_workers"]>): Facts => facts({ wave_workers: { ...WORKER_FACTS, ...over } });
    const bad = (over: Partial<Facts["wave_workers"]>, extra: Partial<Facts> = {}): { name: string; detail: string }[] => checkPreconditions(WITH, { ...w(over), ...extra }).filter((c) => !c.ok);
    it("passes a worker of the module's artifact and a service command that runs the service with that worker", () => {
      const checks = checkPreconditions(WITH, w({}));
      expect(checks.filter((c) => !c.ok)).toEqual([]);
      expect(checks.find((c) => c.name === "wave workers")?.detail).toContain("8 per run");
    });
    it("refuses a missing or unbuilt worker, a build record without it, and a worker of another fork commit than the module's and the pin", () => {
      expect(bad({ worker_ready: false }).map((c) => c.name)).toEqual(["wave workers"]);
      expect(bad({ worker_ready: false })[0]?.detail).toContain("fetch-native-module.sh");
      expect(bad({ build: null }).map((c) => c.name)).toEqual(["wave workers"]);
      expect(bad({ build: { fork_commit: NINJASK, worker: "bin/other" } }).map((c) => c.name)).toEqual(["wave workers"]);
      expect(bad({ build: { fork_commit: "9".repeat(40), worker: "bin/areneon-wave-worker" } })[0]?.detail).toContain("99999999");
      expect(bad({}, { module_build: null }).map((c) => c.name)).toEqual(["module build", "wave workers"]);
    });
    it("refuses an unset or unusable service command, another program, and a worker it does not name", () => {
      expect(bad({ service_command: null }).map((c) => c.name)).toEqual(["wave service"]);
      expect(bad({ service_command: [] }).map((c) => c.name)).toEqual(["wave service"]);
      expect(bad({ service_command: ["py", "-m", "areneon_ml.native_play.wave_host"] })[0]?.detail).toContain("areneon_ml.native_play.service");
      expect(bad({ service_worker_is_ours: false })[0]?.detail).toContain("--worker-bin");
    });
  });
  it("refuses a checkout off main, dirty, or without a slice", () => {
    expect(failed({ git: { ...facts().git, branch: "feature" } })).toEqual(["branch"]);
    expect(failed({ git: { ...facts().git, branch: null } })).toEqual(["branch"]);
    expect(failed({ git: { ...facts().git, clean: false } })).toEqual(["clean tree"]);
    const without = facts().git.subjects.filter((s) => !s.includes("(#665)"));
    const checks = checkPreconditions(PLAN, facts({ git: { ...facts().git, subjects: without } }));
    expect(checks.find((c) => c.name === "slices")).toMatchObject({ ok: false, detail: expect.stringContaining("MC-DA (#665)") });
  });
  it("refuses pins that differ between the submodules, the constants, the module and the ledgers", () => {
    expect(failed({ git: { ...facts().git, ninjask_gitlink: "9".repeat(40) } })).toEqual(["pins"]);
    expect(failed({ git: { ...facts().git, showdown_gitlink: "9".repeat(40) } })).toEqual(["pins"]);
    expect(failed({ wave_extension: false })).toEqual(["wave extension"]);
    expect(failed({ module_build: null })).toEqual(["module build"]);
    expect(failed({ module_build: { fork_commit: "9".repeat(40), fork_clean: true } })).toEqual(["module build"]);
    expect(failed({ module_build: { fork_commit: NINJASK, fork_clean: false } })).toEqual(["module build"]);
    // every artifact names the old pin while the checkout moved to a new one: the ledgers' checks refuse
    expect(failed({ pinned: { showdown: PIN, ninjask: "9".repeat(40) }, git: { ...facts().git, ninjask_gitlink: "9".repeat(40) }, module_build: null })).toEqual(expect.arrayContaining(["battle ledger", "probe ledger"]));
    expect(failed({ pinned: { showdown: "8".repeat(40), ninjask: NINJASK }, git: { ...facts().git, showdown_gitlink: "8".repeat(40) } })).toEqual(expect.arrayContaining(["battle ledger", "probe ledger"]));
  });
  it("refuses a missing, provisional, foreign, mismatched or unbound battle ledger", () => {
    expect(failed({ battle_form: null })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: null })).toEqual(["battle ledger"]);
    expect(failed({ battle_form: form({ tier: "provisional" }, NINJASK, hashOf({ tier: "provisional" })), battle_ledger: lines({ tier: "provisional" }) })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: lines({ tier: "provisional" }) })).toEqual(["battle ledger"]);
    expect(checkPreconditions(PLAN, facts({ battle_form: form({}, "c".repeat(40)) })).find((c) => c.name === "battle ledger")?.detail).toMatch(/not of the pinned/);
    expect(failed({ battle_ledger: lines({}, "c".repeat(40)) })).toEqual(["battle ledger"]);
    expect(failed({ battle_form: form({ showdown_commit: "8".repeat(40) }) })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: lines({ corpora: [{ id: "other" }] }) })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: lines({ corpora: [{ ...CORPORA[0], battles: 1 }] }) })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: lines({ corpora: [...CORPORA, { id: "more" }] }) })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: lines({ corpora: "none" }) })).toEqual(["battle ledger"]);
    // the full ledger's corpora carry more than the form's identity of them (hashes, tallies): the form's fields must match, the rest is the ledger's
    const rich = [{ ...CORPORA[0], content_hash: "c".repeat(64), items: 3 }];
    const richBackend = { ...BACKEND, admission_hash: hashOf({ corpora: rich }) };
    expect(failed({ battle_form: form({}, NINJASK, hashOf({ corpora: rich })), battle_ledger: lines({ corpora: rich }), run_config: { ...CONFIG, generation: { ...CONFIG.generation, backends: [richBackend] } } })).toEqual([]);
    expect(failed({ battle_form: "not json\n" })).toEqual(["battle ledger"]);
    expect(failed({ battle_form: "[]" })).toEqual(["battle ledger"]);
    // no corpora on either side, no hash, a hash that is not the ledger's, a ledger body that is altered or garbled
    expect(failed({ battle_form: form({ corpora: undefined }), battle_ledger: lines({ corpora: undefined }) })).toEqual(["battle ledger"]);
    expect(failed({ battle_form: form({ admission_hash: undefined }) })).toEqual(["battle ledger"]);
    expect(checkPreconditions(PLAN, facts({ battle_form: form({}, NINJASK, "0".repeat(64)) })).find((c) => c.name === "battle ledger")?.detail).toMatch(/admission hash is not/);
    expect(failed({ battle_ledger: LEDGER_TEXT.replace('"admitted":true', '"admitted":false') })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: `${LEDGER_TEXT}{"other":1}\n` })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: `${LEDGER_TEXT}{"pair":{"a":"x"}}\n{"revoked":{"id":"y"}}\n` })).toEqual(["battle ledger"]);
    expect(failed({ battle_ledger: `${LEDGER_TEXT}garbled\n` })).toEqual(["battle ledger"]);
  });
  it("refuses a missing or foreign probe ledger", () => {
    expect(failed({ probe_ledger: null })).toEqual(["probe ledger"]);
    expect(failed({ probe_ledger: lines({}, "9".repeat(40)) })).toEqual(["probe ledger"]);
  });
  it("refuses a damage-aware admission that is missing, refused by the admission tool, or outside this history", () => {
    expect(failed({ seat: { backend_commit: null, verify: null } })).toEqual(["damage-aware admission"]);
    const refused = checkPreconditions(PLAN, facts({ seat: { backend_commit: SEAT.backend_commit, verify: { code: 1, detail: "decisions 200, admitted false" } } })).find((c) => c.name === "damage-aware admission");
    expect(refused).toMatchObject({ ok: false, detail: expect.stringContaining("decisions 200, admitted false") });
    expect(failed({ git: { ...facts().git, seat_backend_is_ancestor: false } })).toEqual(["damage-aware admission"]);
    expect(failed({ git: { ...facts().git, seat_backend_is_ancestor: null } })).toEqual(["damage-aware admission"]);
  });
  it("refuses a busy GPU or machine, a live l1, too many game processes, too little RAM, other work", () => {
    expect(checkPreconditions(PLAN, facts({ guard: { code: 3, detail: "not idle: 1 process(es) hold the GPU inside WSL" } })).find((c) => c.name === "idle guard")?.detail).toMatch(/exited 3.*GPU/);
    expect(failed({ l1_pid: null, l1_alive: null })).toEqual(["l1 stopped"]);
    expect(failed({ l1_alive: true })).toEqual(["l1 stopped"]);
    expect(failed({ game_processes: 7 })).toEqual(["game processes"]);
    expect(failed({ game_processes: 6 })).toEqual([]);
    expect(failed({ mem_available_kib: 3 * 1024 * 1024 - 1 })).toEqual(["free RAM"]);
    expect(failed({ mem_available_kib: 3 * 1024 * 1024 })).toEqual([]);
    expect(failed({ other_runs: ["python -m areneon_ml.loop run"] })).toEqual(["no other work"]);
  });
  it("refuses a config that is too small, not a config, or turns features on (the baseline is features-off)", () => {
    expect(failed({ run_config: { generation: { games: 1999, baseline_games: CONFIG.generation.baseline_games } } })).toEqual(["run config"]);
    expect(failed({ run_config: null })).toEqual(["run config"]);
    const noDa = checkPreconditions(PLAN, facts({ run_config: { generation: { games: 2048, baseline_games: [{ actor: "random-legal", policy_id: "random-legal@v1", games: 64 }] } } })).find((c) => c.name === "run config");
    expect(noDa).toMatchObject({ ok: false, detail: expect.stringContaining("lack damage-aware@v3") });
    const on = checkPreconditions(PLAN, facts({ run_config: { generation: CONFIG.generation, model: { encoder: { options: { candidate_features: { feature_set: "probe-outcome/1" } } } } } })).find((c) => c.name === "run config");
    expect(on).toMatchObject({ ok: false, detail: expect.stringContaining("features-off") });
    expect(failed({ run_config: { generation: CONFIG.generation, model: { encoder: { options: { opponent_sheet: {} } } } } })).toEqual(["run config"]);
  });
  it("holds the config's native backend to the full ledger given: one battle-native entry, full tier, routing format 2, the ledger's backend and admission hash", () => {
    const withBackends = (backends: unknown): Partial<Facts> => ({ run_config: { ...CONFIG, generation: { ...CONFIG.generation, backends } } });
    const detail = (over: Partial<Facts>): string | undefined => checkPreconditions(PLAN, facts(over)).find((c) => c.name === "run config")?.detail;
    expect(failed({})).toEqual([]);
    expect(failed({ run_config: { ...CONFIG, generation: { games: 2048, baseline_games: CONFIG.generation.baseline_games } } })).toEqual(["run config"]);
    expect(detail({ run_config: { ...CONFIG, generation: { games: 2048, baseline_games: CONFIG.generation.baseline_games } } })).toMatch(/declares no native battle backend/);
    expect(failed(withBackends([]))).toEqual(["run config"]);
    expect(failed(withBackends([BACKEND, BACKEND]))).toEqual(["run config"]);
    expect(detail(withBackends([BACKEND, BACKEND]))).toMatch(/exactly one/);
    for (const entry of [{ ...BACKEND, kind: "other" }, { ...BACKEND, tier: "provisional" }, { ...BACKEND, routing_format: 1 }, { ...BACKEND, backend_format: 2 }, { ...BACKEND, backend_commit: "c".repeat(40) }, { ...BACKEND, admission_hash: "0".repeat(64) }, "x"]) {
      expect(failed(withBackends([entry]))).toEqual(["run config"]);
    }
    expect(detail(withBackends([{ ...BACKEND, admission_hash: "0".repeat(64) }]))).toMatch(/admission_hash is not the full ledger's/);
    expect(detail(withBackends([{ ...BACKEND, admission_hash: "0".repeat(64) }]))).not.toContain("0".repeat(64));
    // a ledger the "battle ledger" check refuses is that one fault: the config is not failed a second time for it
    expect(failed({ ...withBackends([BACKEND]), battle_ledger: null })).toEqual(["battle ledger"]);
    expect(failed({ ...withBackends([BACKEND]), battle_ledger: lines({ tier: "provisional" }) })).toEqual(["battle ledger"]);
    // a ledger that passes, held to an entry that is not its own, fails the config alone
    expect(failed({ ...withBackends([{ ...BACKEND, admission_hash: "0".repeat(64) }]), battle_ledger: LEDGER_TEXT })).toEqual(["run config"]);
  });
  it("requires the shell's audit mode to be the plan's: sampled plan, sampled shell passes; full, another stride, unset or off refuse", () => {
    expect(checkPreconditions(PLAN, facts()).find((c) => c.name === "audit mode")).toMatchObject({ ok: true, detail: expect.stringContaining("sampled:13") });
    for (const mode of ["full", "sampled:50", undefined, "", "off"]) expect(failed({ audit_mode: mode })).toEqual(["audit mode"]);
    expect(checkPreconditions(PLAN, facts({ audit_mode: undefined })).find((c) => c.name === "audit mode")?.detail).toMatch(/unset means full.*sampled:13/);
  });
  it("takes a full plan with a full shell (an admission or correctness run), and refuses a sampled shell against it", () => {
    const full = { ...PLAN, audit_mode: "full" };
    expect(checkPreconditions(full, facts({ audit_mode: undefined })).filter((c) => !c.ok)).toEqual([]);
    expect(checkPreconditions(full, facts({ audit_mode: "sampled:13" })).filter((c) => !c.ok).map((c) => c.name)).toEqual(["audit mode"]);
  });
  it("lists every failure, not just the first", () => {
    expect(failed({ l1_alive: true, game_processes: 9, mem_available_kib: 0 })).toEqual(["l1 stopped", "game processes", "free RAM"]);
  });
});

const SAMPLE = JSON.parse(readFileSync(new URL("fixtures/contracts/v1/throughput-record/valid/showdown-idle-4-processes.json", root), "utf8")) as ThroughputRecord;
const SHADOW_PARAMS = ["seat_shadow_differences", "seat_shadow_missing_reports", "seat_shadow_reference_errors", "shadow_count_mismatches", "shadow_differences", "shadow_reference_errors", "shadow_unsampled"] as const;
interface RunOver { workers?: number; valid?: boolean; mode?: "idle" | "non-idle"; games?: number; decisions?: number; commit?: string; gpuRate?: number | null; voidReasons?: string[]; arm?: string; pool?: string; shadow?: Partial<Record<(typeof SHADOW_PARAMS)[number], number>>; noShadow?: boolean; stride?: number; checked?: number; eligible?: number; auditMs?: number; noAudit?: boolean }
const run = (arm: "showdown" | "native-wave", point: number, rate: number, n: number, over: RunOver = {}): ThroughputRecord => ({
  ...SAMPLE,
  run_id: `${arm}-${point}-r${n}`,
  valid: over.valid ?? true,
  void_reasons: (over.voidReasons ?? []) as ThroughputRecord["void_reasons"],
  code: { ...SAMPLE.code, commit: over.commit ?? SAMPLE.code.commit },
  conditions: { ...SAMPLE.conditions, mode: over.mode ?? "idle" },
  report: {
    ...SAMPLE.report,
    arm: { ...SAMPLE.report.arm, id: over.arm ?? arm, parameters: [...(arm === "showdown" || over.noAudit ? [] : [{ name: "audit_checked", value: over.checked ?? Math.ceil((over.eligible ?? over.decisions ?? 79_000) / 13) }, { name: "audit_eligible", value: over.eligible ?? over.decisions ?? 79_000 }, ...(over.auditMs === undefined ? [] : [{ name: "audit_ms", value: over.auditMs }]), { name: "audit_stride", value: over.stride ?? 13 }]), { name: arm === "showdown" ? "game_processes" : "native_threads", value: point }, ...(over.workers === undefined ? [] : [{ name: "native_workers", value: over.workers }]), ...(arm === "showdown" || over.noShadow ? [] : SHADOW_PARAMS.map((name) => ({ name, value: over.shadow?.[name] ?? 0 })))] },
    plan: { ...SAMPLE.report.plan, pool_hash: over.pool ?? SAMPLE.report.plan.pool_hash },
    counts: { ...SAMPLE.report.counts, games: over.games ?? 2048, decisions: over.decisions ?? 79_000 },
  },
  rates: { ...SAMPLE.rates, decisions_per_core_hour: rate, decisions_per_gpu_hour: over.gpuRate === undefined ? null : over.gpuRate },
});
/** The whole window: baseline at 4 and 6 processes, native at each thread count, three repeats each. */
const window = (nativeRate: (threads: number) => number, baseline: (gp: number) => number = () => 20_000): ThroughputRecord[] => [
  ...PLAN.game_processes.flatMap((gp) => [1, 2, 3].map((n) => run("showdown", gp, baseline(gp) + n, n))),
  ...PLAN.native_threads.flatMap((t) => [1, 2, 3].map((n) => run("native-wave", t, nativeRate(t) + n, n, { gpuRate: 7_000_000 + n }))),
];

type WindowVerdictLike = ReturnType<typeof evaluateWindow>;
describe("evaluateWindow", () => {
  it("is a go at or above the floor, against the faster baseline, and reports the target", () => {
    const verdict = evaluateWindow(PLAN, window((t) => t * 50_000, (gp) => (gp === 6 ? 20_000 : 19_000)));
    // the best point is 8 threads at a median of 400,002 over the 6-process baseline median of 20,002
    expect(verdict).toMatchObject({ status: "go", reasons: [], ratio_permille: 19_998, floor_permille: 10_000 });
    expect(verdict.best_native).toMatchObject({ value: 8, runs: 3, rate_median: 400_002, gpu_rate_median: 7_000_002 });
    expect(verdict.reference).toMatchObject({ value: 6, rate_median: 20_002 });
    expect(verdict.ratio_by_baseline_permille).toEqual([{ game_processes: 4, ratio_permille: 21_050 }, { game_processes: 6, ratio_permille: 19_998 }]);
    const text = renderVerdict(verdict, PLAN);
    expect(text).toContain("**GO**");
    expect(text).toContain("19.998x");
    expect(text).not.toContain("target met");
    expect(renderVerdict(evaluateWindow(PLAN, window(() => 500_000)), PLAN)).toContain("(target met)");
  });
  it("records the plan's worker count in the verdict and the journal text", () => {
    expect(evaluateWindow(PLAN, window(() => 500_000))).toMatchObject({ status: "go", native_workers: 0 });
    expect(renderVerdict(evaluateWindow(PLAN, window(() => 500_000)), PLAN)).toContain("Native workers per run: 0 (the in-process wave host).");
    const plan = { ...PLAN, native_workers: 12 };
    const records = [...window(() => 0).filter((r) => r.report.arm.id === "showdown"), ...PLAN.native_threads.flatMap((t) => [1, 2, 3].map((n) => run("native-wave", t, 400_000 + n, n, { workers: 12 })))];
    const verdict = evaluateWindow(plan, records);
    expect(verdict).toMatchObject({ status: "go", native_workers: 12 });
    expect(renderVerdict(verdict, plan)).toContain("Native workers per run: 12 (the inference service and 12 Rust game workers");
    const voided = evaluateWindow(plan, records.map((r, i) => (i === 6 ? run("native-wave", 1, 400_000 + 1, 1, { workers: 8 }) : r)));
    expect(voided.status).toBe("void");
    expect(voided.reasons).toEqual([expect.stringContaining("played with 8 native workers, but the window plan's native_workers is 12")]);
  });
  it("voids a native run with no worker count against a plan with workers, and one with workers against a plan without", () => {
    const plan = { ...PLAN, native_workers: 4 };
    expect(evaluateWindow(plan, window(() => 500_000)).reasons[0]).toContain("played with 0 native workers, but the window plan's native_workers is 4");
    const withWorkers = [...window(() => 0).filter((r) => r.report.arm.id === "showdown"), ...PLAN.native_threads.flatMap((t) => [1, 2, 3].map((n) => run("native-wave", t, 400_000 + n, n, { workers: 4 })))];
    expect(evaluateWindow(PLAN, withWorkers).status).toBe("void");
  });
  it("is exactly a go at the floor and a no-go one below it", () => {
    const at = evaluateWindow(PLAN, [...window(() => 0).filter((r) => r.report.arm.id === "showdown"), ...PLAN.native_threads.flatMap((t) => [1, 2, 3].map((n) => run("native-wave", t, 200_020, n)))]);
    expect(at).toMatchObject({ status: "go", ratio_permille: 10_000 });
    const below = evaluateWindow(PLAN, [...window(() => 0).filter((r) => r.report.arm.id === "showdown"), ...PLAN.native_threads.flatMap((t) => [1, 2, 3].map((n) => run("native-wave", t, 200_018, n)))]);
    expect(below).toMatchObject({ status: "no-go", ratio_permille: 9999 });
    expect(renderVerdict(below, PLAN)).toContain("**NO-GO**");
  });
  it("is void, with a reason per run, when any run is void, non-idle, undersized, stray, or not comparable", () => {
    const base = window((t) => t * 50_000);
    const swap = (index: number, record: ThroughputRecord): ThroughputRecord[] => base.map((r, i) => (i === index ? record : r));
    const voided = evaluateWindow(PLAN, swap(0, run("showdown", 4, 20_000, 1, { valid: false, voidReasons: ["memory_run"] })));
    expect(voided.status).toBe("void");
    expect(voided.reasons).toEqual(["showdown-4-r1: void (memory_run)"]);
    expect(renderVerdict(voided, PLAN)).toContain("**WINDOW VOID**");
    expect(evaluateWindow(PLAN, swap(0, run("showdown", 4, 20_000, 1, { mode: "non-idle" }))).reasons[0]).toMatch(/non-idle mode, never a gate figure/);
    expect(evaluateWindow(PLAN, swap(0, run("showdown", 4, 20_000, 1, { games: 100 }))).reasons[0]).toMatch(/100 games.*below the protocol's 2000/);
    expect(evaluateWindow(PLAN, swap(0, run("showdown", 4, 20_000, 1, { decisions: 10 }))).reasons[0]).toMatch(/below the protocol/);
    expect(evaluateWindow(PLAN, [...base, run("native-wave", 1, 1, 9, { arm: "native-loop" })]).reasons).toEqual(["native-wave-1-r9: arm native-loop is not part of the M-C window"]);
    expect(evaluateWindow(PLAN, [...base, base[0] as ThroughputRecord]).reasons).toEqual(["showdown-4-r1: the run id appears twice (a copied record)"]);
    expect(evaluateWindow(PLAN, swap(0, run("showdown", 4, 20_000, 1, { commit: "c".repeat(40) }))).reasons).toEqual(["the runs differ in commit: not comparable"]);
    expect(evaluateWindow(PLAN, swap(0, run("showdown", 4, 20_000, 1, { pool: "d".repeat(64) }))).reasons).toEqual(["the runs differ in pool_hash: not comparable"]);
  });
  it("is void when a native run's shadow check, its damage-aware seat's shadow or its reference saw a difference or an error, one reason each (a clean report passes)", () => {
    const base = window((t) => t * 50_000);
    const swap = (index: number, record: ThroughputRecord): ThroughputRecord[] => base.map((r, i) => (i === index ? record : r));
    const at = base.findIndex((r) => r.run_id === "native-wave-2-r1");
    expect(evaluateWindow(PLAN, base).status).toBe("go");
    for (const name of SHADOW_PARAMS) {
      const verdict = evaluateWindow(PLAN, swap(at, run("native-wave", 2, 100_000, 1, { shadow: { [name]: 2 } })));
      expect(verdict.status).toBe("void");
      expect(verdict.reasons).toEqual([`native-wave-2-r1: ${name} is 2, not 0`]);
    }
    expect(renderVerdict(evaluateWindow(PLAN, swap(at, run("native-wave", 2, 100_000, 1, { shadow: { shadow_differences: 1 } }))), PLAN)).toContain("**WINDOW VOID**");
  });
  it("is void for a native run that reports no shadow counts (it cannot be told clean), and takes none from the Showdown baseline", () => {
    const base = window((t) => t * 50_000);
    const at = base.findIndex((r) => r.run_id === "native-wave-2-r1");
    const verdict = evaluateWindow(PLAN, base.map((r, i) => (i === at ? run("native-wave", 2, 100_000, 1, { noShadow: true }) : r)));
    expect(verdict.status).toBe("void");
    expect(verdict.reasons).toEqual([`native-wave-2-r1: the ArmReport has no ${SHADOW_PARAMS.join(", ")}`]);
  });
  it("is void when a native run audited in another mode than the plan's (a full run against a sampled plan, and the reverse), with one reason per run", () => {
    const base = window((t) => t * 50_000);
    const at = base.findIndex((r) => r.run_id === "native-wave-2-r1");
    const swap = (record: ThroughputRecord, records: ThroughputRecord[] = base, plan = PLAN): WindowVerdictLike => evaluateWindow(plan, records.map((r, i) => (i === at ? record : r)));
    const full = swap(run("native-wave", 2, 100_000, 1, { stride: 0, checked: 79_000 }));
    expect(full.status).toBe("void");
    expect(full.reasons).toEqual(["native-wave-2-r1: audited in full mode, but the window plan's audit mode is sampled:13"]);
    expect(renderVerdict(full, PLAN)).toContain("**WINDOW VOID**");
    expect(swap(run("native-wave", 2, 100_000, 1, { stride: 25 })).reasons).toEqual(["native-wave-2-r1: audited in sampled:25 mode, but the window plan's audit mode is sampled:13"]);
    // a whole window audited in full is a go for a full plan only
    const fullWindow = window((t) => t * 50_000).map((r) => (r.report.arm.id === "native-wave" ? run("native-wave", Number(r.report.arm.parameters.find((p) => p.name === "native_threads")?.value), 100_000 + Number(r.run_id.slice(-1)), Number(r.run_id.slice(-1)), { stride: 0, checked: 79_000 }) : r));
    expect(evaluateWindow(PLAN, fullWindow).status).toBe("void");
    expect(evaluateWindow({ ...PLAN, audit_mode: "full" }, fullWindow).status).not.toBe("void");
  });
  it("is void for a native run with no audit parameters or with no audited decision", () => {
    const base = window((t) => t * 50_000);
    const at = base.findIndex((r) => r.run_id === "native-wave-2-r1");
    const swap = (record: ThroughputRecord): WindowVerdictLike => evaluateWindow(PLAN, base.map((r, i) => (i === at ? record : r)));
    expect(swap(run("native-wave", 2, 100_000, 1, { noAudit: true })).reasons).toEqual(["native-wave-2-r1: the ArmReport has no audit_checked, audit_eligible, audit_stride: the audit mode of the run is unknown"]);
    expect(swap(run("native-wave", 2, 100_000, 1, { checked: 0 })).reasons).toEqual(["native-wave-2-r1: no decision was audited"]);
  });
  it("is void for a sampled run that audited below max(5% of its decisions, 1,024): at the floor passes, one below voids, and the minimum count binds a small run", () => {
    const base = window((t) => t * 50_000);
    const at = base.findIndex((r) => r.run_id === "native-wave-2-r1");
    const swap = (record: ThroughputRecord, plan = PLAN): WindowVerdictLike => evaluateWindow(plan, base.map((r, i) => (i === at ? record : r)));
    // 79,000 decisions: 5% is 3,950
    expect(swap(run("native-wave", 2, 100_000, 1, { checked: 3950 })).status).toBe("go");
    expect(swap(run("native-wave", 2, 100_000, 1, { checked: 3949 })).reasons).toEqual([expect.stringMatching(/^native-wave-2-r1: 3949 decisions audited, below the sampled audit's floor of 3950 \(ADR-032 section 5.4/)]);
    // games routed to Showdown are not audited: 79,000 decisions of which 30,000 are the native games' (eligible). 3,950 is 5% of all of them but 13% of the eligible ones.
    expect(swap(run("native-wave", 2, 100_000, 1, { eligible: 30_000, checked: 3950 })).status).toBe("go");
    // 1,500 is exactly 5% of the 30,000 eligible; 1,499 is below it
    expect(swap(run("native-wave", 2, 100_000, 1, { eligible: 30_000, checked: 1500 })).status).toBe("go");
    expect(swap(run("native-wave", 2, 100_000, 1, { eligible: 30_000, checked: 1499 })).reasons).toEqual([expect.stringContaining("1499 decisions audited, below the sampled audit's floor of 1500")]);
    // (a whole-run denominator would have refused 1,500, since 5% of 79,000 is 3,950: the floor is over what the audit could check)
    // 10,000 decisions: 5% is 500, so the 1,024 minimum binds (a plan with a smaller protocol size)
    const small = { ...PLAN, min_decisions: 1 };
    expect(swap(run("native-wave", 2, 100_000, 1, { decisions: 10_000, checked: 1023 }), small).reasons).toEqual([expect.stringContaining("below the sampled audit's floor of 1024")]);
    expect(swap(run("native-wave", 2, 100_000, 1, { decisions: 10_000, checked: 1024 }), small).status).toBe("go");
    // a full audit is every decision: no such floor
    const fullPlan = { ...PLAN, audit_mode: "full" };
    const fullWindow = window((t) => t * 50_000).map((r) => (r.report.arm.id === "native-wave" ? run("native-wave", Number(r.run_id.split("-")[2]), 400_000 + Number(r.run_id.slice(-1)), Number(r.run_id.slice(-1)), { stride: 0, checked: 5 }) : r));
    expect(evaluateWindow(fullPlan, fullWindow).status).toBe("go");
  });
  it("reports the audit mode, the audited count, the plan hash and, where carried, the audit's own time apart from the gate", () => {
    const verdict = evaluateWindow(PLAN, window((t) => t * 50_000));
    expect(verdict).toMatchObject({ status: "go", audit_mode: "sampled:13", audited_decisions: 6077 * 15, audit_ms: null });
    const text = renderVerdict(verdict, PLAN);
    expect(text).toContain("Audit mode: sampled:13; 91,155 decisions audited");
    expect(text).toContain(planHashOf(PLAN));
    expect(text).not.toContain("audit time");
    const full = { ...PLAN, audit_mode: "full" };
    const t3 = 400_000;
    const timed = window((t) => t * 50_000).map((r) => (r.report.arm.id === "native-wave" ? run("native-wave", Number(r.report.arm.parameters.find((p) => p.name === "native_threads")?.value), t3 + Number(r.run_id.slice(-1)), Number(r.run_id.slice(-1)), { stride: 0, checked: 79_000, auditMs: 5000 }) : r));
    const fullVerdict = evaluateWindow(full, timed);
    expect(fullVerdict).toMatchObject({ status: "go", audit_mode: "full", audit_ms: 75_000 });
    expect(renderVerdict(fullVerdict, full)).toContain("audit time 75,000 ms (reported separately");
    expect(planHashOf(full)).not.toBe(planHashOf(PLAN));
  });
  it("is incomplete while a point has fewer valid runs than the repeats, and with no records", () => {
    const short = window((t) => t * 50_000).filter((r) => r.run_id !== "native-wave-8-r3");
    const verdict = evaluateWindow(PLAN, short);
    expect(verdict).toMatchObject({ status: "incomplete", reasons: ["native-wave native_threads 8: 2 valid runs of 3"] });
    expect(renderVerdict(verdict, PLAN)).toContain("**INCOMPLETE**");
    expect(evaluateWindow(PLAN, []).reasons).toHaveLength(PLAN.game_processes.length + PLAN.native_threads.length);
    expect(evaluateWindow(PLAN, []).status).toBe("incomplete");
  });
  it("is void for a run that measured nothing and for a point outside the plan", () => {
    const zero = evaluateWindow(PLAN, [...PLAN.game_processes.flatMap((gp) => [1, 2, 3].map((n) => run("showdown", gp, 0, n))), ...window((t) => t * 50_000).filter((r) => r.report.arm.id === "native-wave")]);
    expect(zero.status).toBe("void");
    expect(zero.reasons[0]).toMatch(/not a measurement/);
    const off = evaluateWindow(PLAN, [...window((t) => t * 50_000), run("native-wave", 3, 150_000, 1), run("showdown", 5, 20_000, 1)]);
    expect(off.status).toBe("void");
    expect(off.reasons).toEqual(["native-wave-3-r1: native_threads 3 is not a point of the plan", "showdown-5-r1: game_processes 5 is not a point of the plan"]);
    expect(renderVerdict(evaluateWindow(PLAN, window(() => 500_000)), PLAN)).toContain("7,000,002");
    expect(renderVerdict(evaluateWindow(PLAN, []), PLAN)).toContain("| 1 | 0 | n/a | n/a |");
    expect(renderVerdict(evaluateWindow(PLAN, [...window(() => 0).filter((r) => r.report.arm.id === "showdown"), ...PLAN.native_threads.flatMap((t) => [1, 2, 3].map((n) => run("native-wave", t, 200_018, n)))]), PLAN)).toContain("9.999x");
  });
});
