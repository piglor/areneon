---
paths:
  - "packages/schema/**"
  - "fixtures/contracts/**"
---
# Schemas and contracts

- Contracts follow the ADR-008 profile (`src/profile.ts`): closed objects, bounded integers (no `number`), local `$ref`s, `kind`-tagged `oneOf`; `engine` schemas also allow scalar unions.
- Additive optional fields are a minor change within the version: absent keeps every byte and hash, older readers reject the new field, generated types, models and samples ship with the change. Anything else is a new `schema_version` (a new file beside the old).
- Run `make contracts-update` after a schema change and commit the generated TS types and pydantic models; `make contracts` fails on drift.
- Reader rules the profile cannot state (sorted unique lists, sums, resolving references, recomputed hashes) exist in a TS reader and a Python twin, held equal by `fixtures/contracts/` (valid, invalid, `reader-invalid/`, `hashes.json`).
- Hashes are RFC 8785 JCS bytes; regenerate samples with `capture-samples.ts` and re-pin Python-computed vectors.
- Corpus samples must not carry the `private` label except the reviewed marker lists in `scripts/check_data_class.py`.

Docs: `docs/architecture/contracts.md`.
