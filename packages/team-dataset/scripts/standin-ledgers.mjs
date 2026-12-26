// THROWAWAY, never merged, never evidence: writes the last real ledgers with another fork commit into this checkout, so that
// the tests that read a ledger run past its absence. No engine at this commit was compared for what these files say.
// Run on a CI runner only; its output is never committed, uploaded or published.
import { readFileSync, writeFileSync } from "node:fs";
import { admissionHash, admissionLines, freshCorpusId, freshSeed, readAdmissionLines, routingForm, routingFormLines } from "@areneon/differential";
import { PINNED_NINJASK_COMMIT } from "@areneon/showdown-bridge";
const [oldBattle, oldProbe, oldProbeReport, out] = process.argv.slice(2), F = "gen9championsvgc2026regmd", N = PINNED_NINJASK_COMMIT, S = `a2eddd7d-${N.slice(0, 8)}`, D = "config/backends/";
const retag = (f) => { const t = readFileSync(f, "utf8"), o = JSON.parse(t.slice(0, t.indexOf("\n"))).header.backend, n = { ...o, backend_commit: N };
  return readAdmissionLines(t.replaceAll(o.backend_commit, N).replaceAll(freshSeed(o), freshSeed(n)).replaceAll(freshCorpusId(o), freshCorpusId(n)), { showdown_commit: JSON.parse(t.slice(0, t.indexOf("\n"))).header.showdown_commit }); };
const report = (from, to, ledger, commit) => { const r = JSON.parse(readFileSync(from, "utf8")), o = { backend_format: 1, backend_commit: commit }, n = { backend_format: 1, backend_commit: N };
  writeFileSync(to, JSON.stringify(r, null, 2).replaceAll(r.admission_hash, admissionHash(ledger)).replaceAll(commit, N).replaceAll(freshSeed(o), freshSeed(n)).replaceAll(freshCorpusId(o), freshCorpusId(n)) + "\n"); };
const b = retag(oldBattle), p = retag(oldProbe), h12 = admissionHash(b).slice(0, 12), SB = `${S}-${h12}`;
// The battle files are named by the ledger's hash, as the final ones will be: the five places that spell the name follow, in this checkout.
const edit = (f, from, to) => { const t = readFileSync(f, "utf8"); if (!t.includes(from)) throw new Error(`${f} does not hold the name`); writeFileSync(f, t.replaceAll(from, to)); };
edit("packages/showdown-bridge/src/native-ledger-names.ts", 'NATIVE_BATTLE_LEDGER: string = ""', `NATIVE_BATTLE_LEDGER: string = "${h12}"`);
edit(".github/workflows/ci.yml", `NATIVE_BATTLE_LEDGER_SUFFIX: ${S}`, `NATIVE_BATTLE_LEDGER_SUFFIX: ${SB}`);
edit("crates/areneon-loop/src/routing.rs", `BATTLE_LEDGER_SUFFIX: &str = "${S}"`, `BATTLE_LEDGER_SUFFIX: &str = "${SB}"`);
edit("tests/native_ledger_names.py", `NATIVE_BATTLE_LEDGER_SUFFIX = "${S}"`, `NATIVE_BATTLE_LEDGER_SUFFIX = "${SB}"`);
writeFileSync(out, admissionLines(b)); writeFileSync(`${D}${F}.native-battle.routing.${SB}.jsonl`, routingFormLines(routingForm(b))); writeFileSync(`${D}${F}.native-probe.admission.${S}.jsonl`, admissionLines(p));
report(`${D}${F}.native-battle.admission-report.a2eddd7d-44618a3a-c661b677a5db.json`, `${D}${F}.native-battle.admission-report.${SB}.json`, b, "44618a3a21ed46dcc7521776bbd85cf89bc3012e");
report(oldProbeReport, `${D}${F}.native-probe.admission-report.${S}.json`, p, "47f9a77805a2cf062f55aaf06fe7807feab9e61f");
console.log("STAND-IN, not evidence. battle", admissionHash(b), "probe", admissionHash(p));
