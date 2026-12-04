---
paths:
  - "packages/private-team-store/**"
  - "private-data/**"
  - "ml/areneon_ml/private/**"
  - "scripts/check_data_class.py"
  - "scripts/check_binary_files.py"
---
# Private teams

- Real teams are never committed, logged or sent to a cloud worker; they live in the private bucket and under gitignored `private-data/` on the owner's workstation. Do not read `private-data/`, keys or tokens.
- Owner-run commands call `assertOwnerSession` first (no agent session, real terminals); agents never run commands that hold bucket tokens.
- Error messages on private paths state a rule and a 1-based position, never a species, paste, name, id or value; canary tests with negative controls enforce it.
- Private output goes only under an `assertPrivateRoot` directory (0700, owned, `private-data` segment); files are 0600 and never overwritten.
- Snapshots are content-addressed and append-only; `current.json` is overwritten last; objects are never deleted.
- Private data never reaches a public dataset, checkpoint, Episode or training stream; pairs with private ancestry are tested only on holdout or public data.
- The package is never shipped: no Dockerfile or other package.json names it.

Docs: `docs/architecture/private-teams.md`.
