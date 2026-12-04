---
paths:
  - "packages/showdown-bridge/**"
  - "packages/public-state/**"
  - "rules/**"
  - "config/mechanics/**"
---
# showdown-bridge and rules records

- This package is the only code that talks to the pinned engine (`loadEngine()` refuses a missing build or a HEAD that is not `PINNED_SHOWDOWN_COMMIT`; a pin bump changes the constant, the submodule and the rules channel together).
- Legality comes from the engine (`TeamValidator`, `side.choose`); never write a game rule, list or number in code. Areneon's own rules are JSON records in `rules/` (fail closed on validation).
- Observations are built only by `buildObservation` from a branded `PlayerChannel`; the omniscient log, `CloneJudge` verdicts, seed and opponent team have no parameter (type tests with `@ts-expect-error`). Keep that pattern for new consumers.
- `canonical-json.ts`, `request-bytes.ts` and `rules-hash.ts` import only Node built-ins (or nothing): CI reruns old commits' copies.
- Pending candidates are judged only for evaluation; no hidden-information verdict reaches an actor.
- Optional contract fields: absent keeps every byte. A value computed differently for the same input needs its `*_FORMAT` bump (`ENCODER_FORMAT`, `MECHANICS_ADAPTER_FORMAT`, `WORLD_BUILDER_FORMAT`, ...), with golden fixtures rewritten deliberately.
- Never edit `packages/public-state/src/interpreter.cjs` for a feature: its hash (`readerSha256`) moves every baseline, feature-set and belief identity.
- A change to the pin, request decoder or legal-choice enumeration re-runs the golden fixtures (skill `regenerate-fixtures`).

Docs: `docs/architecture/showdown-bridge.md`, `observation-episodes.md`, `mechanics-probe.md`, `inspector-replay.md`, `engine-data-vocabulary.md`.
