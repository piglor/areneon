---
paths:
  - "ml/**"
  - "tests/ml/**"
---
# Python ML (reducer, encoder, networks, learner, loop, progress)

- The reducer sees ONE player's own channel and own team; it fails closed with typed `ReducerError`s and ids are checked against the hashed engine-data vocabulary. An opponent `|split|` or exact HP raises `OpponentSecretError`.
- A change in how a value is computed with the same names needs an `ENCODER_FORMAT` bump; a golden test pins `encoder_version` and tensor digests. Encoder options that change layout use checkpoint format `"2"`; absent options keep every tensor, checkpoint id and policy id.
- No module in `ml/areneon_ml` imports a network module; no pickle or `torch.load`; checkpoints load only through the safetensors reader with id and role checks.
- Evaluation runs one query per forward pass on CPU with `configure_cpu_inference()`; determinism claims are per machine and software; a CUDA learner is not bit-reproducible.
- Optional run-config fields are minor changes: absent keeps every hash, report and file; both TS and Python readers apply the cross-field rules.
- Loop generations are committed atomically (partial dir, fsync, one rename); a killed run resumes to identical bytes; never edit a committed generation.
- Validation results are never held-out evidence; every shown validation result appends a look to the look log.
- The worker never receives a seed, `rqid`, decision context or opponent hidden state.

Docs: `docs/architecture/reducer-encoder.md`, `policy-worker.md`, `training-loop-learner.md`, `progress-evaluation.md`, `features.md`, `league.md`, `population.md`.
