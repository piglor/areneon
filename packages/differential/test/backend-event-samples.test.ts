// The BackendEvent corpus samples (fixtures/contracts/v1/backend-event/): each is a one-line log. Valid ones read back and hash as
// the corpus records; invalid ones fail the schema; each reader-invalid one is refused for its rule (the Python reader refuses
// the same samples with the same words, tests/contracts/test_backend_event.py).
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { type BackendEvent, BackendEventError, lineHash, readBackendEvents } from "../src/backend-event.ts";

const SAMPLES = fileURLToPath(new URL("../../../fixtures/contracts/", import.meta.url));
const DIR = "v1/backend-event";
const hashes = JSON.parse(readFileSync(join(SAMPLES, "hashes.json"), "utf8")) as Record<string, string>;
const load = (path: string): unknown => JSON.parse(readFileSync(join(SAMPLES, path), "utf8"));
const names = (kind: string): string[] => readdirSync(join(SAMPLES, DIR, kind)).sort();

const READER_INVALID: Record<string, string> = {
  "arm-single-difference-native": "switches to showdown",
  "arm-single-difference-on-ledger": "does not take that cause",
  "canary-failure-native": "switches to showdown",
  "canary-failure-on-ledger": "does not take that cause",
  "cause-for-another-kind": "does not take that cause",
  "check-of-a-mode-cause": "does not take that cause",
  "check-overdue-native": "switches to showdown",
  "check-overdue-on-ledger": "does not take that cause",
  "check-without-its-state": "carries state_hash",
  "clear-of-untainted": "tainted",
  "journal-without-owner-decision": "only an owner_decision names a journal",
  "ledger-without-hash": "carries admission_hash",
  "mode-native-on-showdown-cause": "switches to showdown",
  "mode-with-a-state": "no other kind's field",
  "recorded-on-mode": "does not take that cause",
  "taint-of-later-generation": "earlier generations only",
  "taint-unsorted": "sorted and unique",
};

describe("the BackendEvent samples", () => {
  it.each(names("valid"))("reads %s as a one-line log, with the corpus's digest", (file) => {
    const value = load(`${DIR}/valid/${file}`);
    const [event] = readBackendEvents([value]);
    expect(event).toEqual(value);
    expect(lineHash(event as BackendEvent)).toBe(hashes[`${DIR}/valid/${file}`]);
  });
  it.each(names("invalid"))("refuses %s by the schema", (file) => {
    expect(() => readBackendEvents([load(`${DIR}/invalid/${file}`)])).toThrow("invalid BackendEvent");
  });
  it("lists every reader-invalid sample", () => {
    expect(names("reader-invalid")).toEqual(Object.keys(READER_INVALID).map((n) => `${n}.json`));
  });
  it.each(Object.entries(READER_INVALID))("refuses %s: %s", (name, message) => {
    const read = () => readBackendEvents([load(`${DIR}/reader-invalid/${name}.json`)]);
    expect(read).toThrow(BackendEventError);
    expect(read).toThrow(message);
  });
});
