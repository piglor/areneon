/* eslint-disable @typescript-eslint/no-explicit-any */
// The EncoderRebind's share of the sample corpus (ADR-008 section 2, #1636): the committed record and
// schema-invalid mutations of it. The record is read by the Python loader (`areneon_ml.checkpoint.rebind`);
// no TypeScript reader needs it, so there are no reader-invalid samples.

import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";

type Cases = Record<string, unknown>;

const IDENTITY = resolve(import.meta.dirname, "../../../config/identity");

function committed(): any {
  const [file = ""] = readdirSync(IDENTITY).filter((name) => /^encoder-rebind-.*\.json$/.test(name));
  const record = JSON.parse(readFileSync(resolve(IDENTITY, file), "utf8"));
  // The samples are fixed contract samples: only the approved sample carries an approval, so the record's own never moves them.
  delete record.approval;
  return record;
}

function mutated(change: (copy: any) => void): Record<string, unknown> {
  const copy = structuredClone(committed());
  change(copy);
  return copy;
}

export function encoderRebindSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  return {
    valid: {
      "encoder-rebind/v1": committed(),
      "encoder-rebind/approved": mutated((c) => (c.approval = { journal: 1, record_sha256: "0".repeat(64) })),
      "encoder-rebind/one-table": mutated((c) => (c.tables = c.tables.slice(0, 1))),
    },
    invalid: {
      "encoder-rebind/extra-field": mutated((c) => (c.note = "x")),
      "encoder-rebind/fractional-approval": mutated((c) => (c.approval = { journal: 1.5, record_sha256: "0".repeat(64) })),
      "encoder-rebind/zero-approval": mutated((c) => (c.approval = { journal: 0, record_sha256: "0".repeat(64) })),
      "encoder-rebind/approval-without-hash": mutated((c) => (c.approval = { journal: 1 })),
      "encoder-rebind/option-set-without-config": mutated((c) => delete c.verification.option_sets[0].config),
      "encoder-rebind/too-few-records": mutated((c) => (c.verification.records = 100)),
      "encoder-rebind/fractional-records": mutated((c) => (c.verification.records = 20000.5)),
      "encoder-rebind/unknown-table": mutated((c) => (c.tables[0].table = "engine-data-3")),
      "encoder-rebind/bad-encoder-version": mutated((c) => (c.verification.option_sets[0].versions[0].old_encoder_version = "enc1:xyz")),
      "encoder-rebind/short-commit": mutated((c) => (c.old_showdown_commit = "7244fe8e")),
      "encoder-rebind/bad-facts-format": mutated((c) => (c.new_history_facts_format = "history-facts")),
      "encoder-rebind/other-differing-field": mutated((c) => (c.verification.table_fields_differing = ["showdown_commit", "moves"])),
      "encoder-rebind/empty-difference-columns": mutated((c) => (c.verification.differences[0].columns = [])),
      "encoder-rebind/difference-without-record": mutated((c) => delete c.verification.differences[0].record),
      "encoder-rebind/missing-verification": mutated((c) => delete c.verification),
      "encoder-rebind/missing-history-files": mutated((c) => delete c.history_files),
      "encoder-rebind/fractional-version": mutated((c) => (c.schema_version = 1.5)),
      "encoder-rebind/next-version": mutated((c) => (c.schema_version = 2)),
    },
    readerInvalid: {},
  };
}
