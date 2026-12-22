import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT, battleLedgerSuffix, KERNEL_LEDGER_SUFFIX, NATIVE_BATTLE_LEDGER, NATIVE_BATTLE_LEDGER_SUFFIX, NATIVE_DAMAGE_LEDGER, NATIVE_LEDGER_SUFFIX, nativeLedgerPath, PINNED_NINJASK_COMMIT, PINNED_SHOWDOWN_COMMIT } from "../src/index.ts";

const root = (path: string): string => readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8");

describe("the names of the native ledgers of the live pins", () => {
  it("carry the Showdown commit and the fork commit, eight digits each", () => {
    expect(NATIVE_LEDGER_SUFFIX).toBe(`${PINNED_SHOWDOWN_COMMIT.slice(0, 8)}-${PINNED_NINJASK_COMMIT.slice(0, 8)}`);
    expect(KERNEL_LEDGER_SUFFIX).toBe(PINNED_SHOWDOWN_COMMIT.slice(0, 8));
  });

  it("place each file under config/backends with the format and the suffix", () => {
    const fmt = ACTIVE_FORMAT;
    expect(nativeLedgerPath(fmt, "probe-ledger")).toBe(`config/backends/${fmt}.native-probe.admission.${NATIVE_LEDGER_SUFFIX}.jsonl`);
    expect(nativeLedgerPath(fmt, "probe-report")).toBe(`config/backends/${fmt}.native-probe.admission-report.${NATIVE_LEDGER_SUFFIX}.json`);
    expect(nativeLedgerPath(fmt, "battle-form")).toBe(`config/backends/${fmt}.native-battle.routing.${NATIVE_BATTLE_LEDGER_SUFFIX}.jsonl`);
    expect(nativeLedgerPath(fmt, "battle-report")).toBe(`config/backends/${fmt}.native-battle.admission-report.${NATIVE_BATTLE_LEDGER_SUFFIX}.json`);
  });

  it("name a battle ledger rebuilt at the live pins by the pins' suffix and its admission hash's first twelve digits", () => {
    expect(NATIVE_BATTLE_LEDGER).toMatch(/^[0-9a-f]{12}$/);
    expect(NATIVE_BATTLE_LEDGER_SUFFIX).toBe(`${NATIVE_LEDGER_SUFFIX}-${NATIVE_BATTLE_LEDGER}`);
    // The pins' first ledger carries the pins' suffix alone.
    expect(battleLedgerSuffix("")).toBe(NATIVE_LEDGER_SUFFIX);
    const report = JSON.parse(root(nativeLedgerPath(ACTIVE_FORMAT, "battle-report"))) as { admission_hash: string };
    expect(report.admission_hash.slice(0, 12)).toBe(NATIVE_BATTLE_LEDGER);
  });

  it("name the damage features' probe ledger by its admission hash, beside the probe ledger of every kind", () => {
    expect(nativeLedgerPath(ACTIVE_FORMAT, "damage-ledger")).toBe(`config/backends/${ACTIVE_FORMAT}.native-probe.admission.${NATIVE_LEDGER_SUFFIX}-${NATIVE_DAMAGE_LEDGER}.jsonl`);
    const report = JSON.parse(root(nativeLedgerPath(ACTIVE_FORMAT, "damage-report"))) as { admission_hash: string };
    expect(report.admission_hash.slice(0, 12)).toBe(NATIVE_DAMAGE_LEDGER);
  });

  // The Rust, Python and workflow readers cannot import the constant: each names the suffix in one place, and this holds them to it.
  it("are the suffix the Rust, Python and workflow readers name", () => {
    expect(root("crates/areneon-loop/src/native_probe.rs")).toContain(`pub const LEDGER_SUFFIX: &str = "${NATIVE_LEDGER_SUFFIX}";`);
    expect(root("crates/areneon-loop/src/routing.rs")).toContain(`pub const BATTLE_LEDGER_SUFFIX: &str = "${NATIVE_BATTLE_LEDGER_SUFFIX}";`);
    expect(root("tests/native_ledger_names.py")).toContain(`NATIVE_LEDGER_SUFFIX = "${NATIVE_LEDGER_SUFFIX}"`);
    expect(root(".github/workflows/ci.yml")).toContain(`NATIVE_LEDGER_SUFFIX: ${NATIVE_LEDGER_SUFFIX}`);
    expect(root(".github/workflows/ci.yml")).toContain(`NATIVE_BATTLE_LEDGER_SUFFIX: ${NATIVE_BATTLE_LEDGER_SUFFIX}`);
    expect(root("tests/native_ledger_names.py")).toContain(`NATIVE_BATTLE_LEDGER_SUFFIX = "${NATIVE_BATTLE_LEDGER_SUFFIX}"`);
    expect(root(".github/workflows/native-seat-admission.yml")).toContain(`NATIVE_LEDGER_SUFFIX: ${NATIVE_LEDGER_SUFFIX}`);
  });
});
