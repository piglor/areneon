// The native battles against recorded traces of the pinned engine (ADR-031 section 2, level 2): committed battles recorded on
// Showdown, replayed on the native engine natural-seed and forced-draw, compared at every step by `compareBattles` (channels,
// requests, the mask of every candidate pending ones included, draws, outcome); then deliberately broken backends, which the same
// comparison must catch (G2's negative controls, through this adapter). The built module is required in the `ninjask` CI job
// (ARENEON_REQUIRE_NINJASK=1); elsewhere the real-engine tests skip.
import type { BattleBackend, BattleStepOutput, BattleTrace } from "@areneon/differential/battle";
import { compareBattles } from "@areneon/differential/battle";
import { committedBattles, recordBattleTrace } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { nativeBattleBackend } from "../src/index.ts";
import { COMMIT, engine, HAVE_NATIVE, nativeCommand, PYTHON_MESSAGE, PYTHON_OK, REQUIRED } from "./support.ts";

it("has the built module when it is required", () => {
  if (REQUIRED) expect(PYTHON_OK, PYTHON_MESSAGE).toBe(true);
  if (REQUIRED) expect(HAVE_NATIVE).toBe(true);
});

const CORPORA: [string, number][] = [["golden", 1], ["random", 40], ["unavailable", 2], ["singles", 6], ["search-fidelity", 30], ["scripted", Infinity]];
const all: BattleTrace[] = [];
let pendingTraces: BattleTrace[] = [];

const run = HAVE_NATIVE ? describe : describe.skip;

run("the native battle backend against the pinned engine's traces", () => {
  beforeAll(async () => {
    for (const [corpus, count] of CORPORA) {
      for (const { spec } of committedBattles([corpus]).slice(0, count)) all.push((await recordBattleTrace(engine, spec)).trace as unknown as BattleTrace);
    }
    // A battle whose team holds an ability or an item the native engine does not simulate is refused at its start (the engine's own typed
    // refusal): it is left out here, as a campaign leaves such teams out of its pool, and the rest must replay with no difference.
    const probe = nativeBattleBackend(engine, { command: nativeCommand(), backend_commit: COMMIT, mode: "natural" });
    const kept: BattleTrace[] = [];
    try {
      for (const trace of all) {
        const [result] = compareBattles(probe, [trace], 16);
        if (result?.difference?.kind === "refusal" && result.difference.step === 0) continue;
        kept.push(trace);
      }
    } finally {
      probe.close();
    }
    expect(kept.length).toBeGreaterThan(all.length / 2);
    // A scripted battle is there for one interaction, so none may be left out.
    const scripted = (of: BattleTrace[]): string[] => of.map((t) => t.battle_id).filter((id) => id.startsWith("scripted/"));
    expect(scripted(all).length).toBeGreaterThan(0);
    expect(scripted(kept)).toEqual(scripted(all));
    all.splice(0, all.length, ...kept);
    pendingTraces = all.filter((t) => t.battle_id.startsWith("unavailable/"));
  }, 600_000);

  for (const mode of ["natural", "forced"] as const) {
    it(`replays every committed battle with no difference and compares every step (${mode})`, () => {
      const backend = nativeBattleBackend(engine, { command: nativeCommand(), backend_commit: COMMIT, mode });
      try {
        const results = compareBattles(backend, all, 16);
        for (const r of results) expect({ id: r.battle_id, difference: r.difference, compared: r.compared }).toEqual({ id: r.battle_id, difference: null, compared: r.steps });
        expect(results.reduce((n, r) => n + r.compared, 0)).toBeGreaterThan(1000);
      } finally {
        backend.close();
      }
    }, 600_000);
  }

  it("holds a battle the turn cap cut (a forcetie command) and one that ends by itself, so the tie path stays exercised", () => {
    const withTie = all.filter((t) => t.steps.some((s) => s.actions.some((a) => a.kind === "command" && a.command === "forcetie")));
    expect(withTie.length).toBeGreaterThan(0);
    expect(withTie.every((t) => t.outcome.winner === null && t.steps.at(-1)?.omniscient.join("") === "||tie")).toBe(true);
    expect(all.some((t) => t.outcome.winner !== null)).toBe(true);
  });

  it("has candidates with a pending verdict in its corpus (the mask check is not vacuous)", () => {
    const pending = pendingTraces.flatMap((t) => t.steps.flatMap((s) => [...s.requests.p1, ...s.requests.p2].flatMap((r) => r.mask ?? []))).filter((m) => m.verdict !== "legal");
    expect(pending.length).toBeGreaterThan(0);
  });

  describe("deliberately broken backends are caught", () => {
    type Start = Parameters<BattleBackend["start"]>[0][number];
    /** The native backend with one fault: `start` alters the input of a start, `mutate` the output of a start or a step (in place). */
    function broken(fault: { start?: (i: Start) => Start; mutate?: (o: BattleStepOutput) => void }, mode: "natural" | "forced" = "natural"): { backend: BattleBackend; close: () => void } {
      const real = nativeBattleBackend(engine, { command: nativeCommand(), backend_commit: COMMIT, mode });
      const backend: BattleBackend = {
        id: "broken",
        backend_format: 1,
        backend_commit: COMMIT,
        start: (batch) => {
          const outs = real.start(fault.start === undefined ? batch : batch.map(fault.start));
          for (const o of outs) if (o.ok) fault.mutate?.(o.result.output);
          return outs;
        },
        step: (batch) => {
          const outs = real.step(batch);
          for (const o of outs) if (o.ok) fault.mutate?.(o.result);
          return outs;
        },
        release: (h) => real.release(h),
      };
      return { backend, close: () => real.close() };
    }
    const kindsOf = (traces: BattleTrace[], b: BattleBackend) => compareBattles(b, traces, 16).map((r) => r.difference?.kind ?? null);

    it("a battle on another seed differs in its channels or draws", () => {
      const { backend, close } = broken({ start: (i) => ({ ...i, seed: "sodium,ffffffffffffffffffffffffffffffff" }) });
      try {
        expect(kindsOf(all.slice(0, 5), backend).every((k) => k !== null)).toBe(true);
      } finally {
        close();
      }
    });
    it("a flipped verdict on a pending candidate is a mask difference", () => {
      const { backend, close } = broken({
        mutate(out) {
          for (const seat of ["p1", "p2"] as const) for (const r of out.requests[seat]) for (const m of r.mask ?? []) if (m.verdict !== "legal") m.verdict = m.verdict === "pending_legal" ? "pending_illegal" : "pending_legal";
        },
      });
      try {
        const kinds = kindsOf(pendingTraces, backend);
        expect(kinds).toContain("mask");
      } finally {
        close();
      }
    });
    it("a dropped draw request is a draws difference", () => {
      const { backend, close } = broken({
        mutate(out) {
          out.draws = out.draws.slice(1);
        },
      });
      try {
        expect(kindsOf(all.slice(1, 5), backend)).toContain("draws");
      } finally {
        close();
      }
    });
    it("a changed request hash is a request difference", () => {
      const { backend, close } = broken({
        mutate(out) {
          for (const r of out.requests.p1) r.request_hash = "0".repeat(64);
        },
      });
      try {
        expect(kindsOf(all.slice(1, 4), backend).every((k) => k === "request")).toBe(true);
      } finally {
        close();
      }
    });
    it("a wrong winner or turn count is an outcome difference", () => {
      const { backend, close } = broken({
        mutate(out) {
          if (out.ended) out.turns += 1;
        },
      });
      try {
        expect(kindsOf(all.slice(1, 4), backend)).toContain("outcome");
      } finally {
        close();
      }
    });
  });
});
