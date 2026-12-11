# Regression corpus of the native observation path (ADR-033 section 3)

One `<seed hex>.json` per fresh sweep battle that once failed a comparison: the recipe (seed, teams, mix, actor seeds,
turn limit) that replays it with `playRecipe` (`packages/team-dataset/src/native-observation-fresh.ts`). The light sweep
replays every file here on every pull request. A failing sweep uploads the recipe as the artifact `native-sweep-regressions-<mode>`
(`fixtures/native-observation/regressions/<seed hex>.json`); the pull request that fixes the failure commits it here. The
files are listed in `config/native-observation/bit-equality.json`, so adding one is a release (ADR-033 section 7).

Triage owner: the native observation maintainer. The recipes are synthetic (teams of the committed dev fixtures) and CC0.
