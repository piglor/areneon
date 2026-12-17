#!/usr/bin/env bash
# Spike (never merged). Runs from the repository root of the spike branch; the vendored (old) pin is built already.
set -uo pipefail
ROOT=$PWD
OUT=$ROOT/spike-out
W=$RUNNER_TEMP/md
UP_SHA=71f3f3178
PLAIN=$W/up-plain
PATCHED=$W/up-patched
OLD=$ROOT/vendor/pokemon-showdown
FORK=https://github.com/piglor/pokemon-showdown.git
mkdir -p "$OUT/patch" "$W"
: > "$OUT/notes.txt"
note() { echo "$*" | tee -a "$OUT/notes.txt"; }

echo "::group::clone and build upstream $UP_SHA"
git clone --quiet https://github.com/smogon/pokemon-showdown.git "$PLAIN"
git -C "$PLAIN" checkout --quiet "$UP_SHA"
UP_FULL=$(git -C "$PLAIN" rev-parse HEAD)
note "upstream commit $UP_FULL"
(cd "$PLAIN" && npm ci --ignore-scripts --no-audit --no-fund >/dev/null 2>&1 && cp -a "$PLAIN" "$PATCHED" && node build >/dev/null 2>&1) || { note "plain upstream build FAILED"; exit 1; }
echo "::endgroup::"

echo "::group::revival blessing patch"
git -C "$PLAIN" remote add fork "$FORK"
git -C "$PLAIN" fetch --quiet fork revival-blessing-pass
PATCH_TIP=$(git -C "$PLAIN" rev-parse fork/revival-blessing-pass)
note "fork tip $PATCH_TIP"
git -C "$PLAIN" log --format='%H %s' 7244fe8e..fork/revival-blessing-pass > "$OUT/patch/commits.txt" 2>&1 || true
V=$OUT/patch/verdict.md
mocha() { (cd "$1" && npx mocha --no-config --reporter spec --exit test/main.js test/sim/moves/revivalblessing.js) ; }
# 1. upstream's own test file, if it has one
if git -C "$PLAIN" cat-file -e HEAD:test/sim/moves/revivalblessing.js 2>/dev/null; then
  mocha "$PLAIN" > "$OUT/patch/plain-own-test.log" 2>&1; own=$?
  echo "- plain upstream, its own test file: exit $own ($( [ $own = 0 ] && echo green || echo RED ))" >> "$V"
fi
# 2. the fork's test file on plain upstream
git -C "$PLAIN" checkout "$PATCH_TIP" -- test/sim/moves/revivalblessing.js
mocha "$PLAIN" > "$OUT/patch/plain-fork-test.log" 2>&1; forkt=$?
echo "- plain upstream, the fork's test file (patch tip): exit $forkt ($( [ $forkt = 0 ] && echo green || echo RED ))" >> "$V"
git -C "$PLAIN" checkout HEAD -- test/sim/moves/revivalblessing.js 2>/dev/null || git -C "$PLAIN" rm -qf --cached test/sim/moves/revivalblessing.js
# 3. the patch rebased (cherry-picked) onto upstream
git -C "$PATCHED" remote add fork "$FORK"; git -C "$PATCHED" fetch --quiet fork revival-blessing-pass
PATCH_OK=0
if git -C "$PATCHED" -c user.name=spike -c user.email=spike@example.invalid cherry-pick $(git -C "$PATCHED" rev-list --reverse 7244fe8e..fork/revival-blessing-pass) > "$OUT/patch/cherry-pick.log" 2>&1; then
  PATCH_OK=1
  echo "- the 2 patch commits cherry-pick onto upstream $UP_SHA CLEANLY" >> "$V"
  git -C "$PATCHED" diff --stat "$UP_FULL" HEAD > "$OUT/patch/applied.stat" 2>&1
  (cd "$PATCHED" && node build >/dev/null 2>&1)
  mocha "$PATCHED" > "$OUT/patch/patched-test.log" 2>&1; pt=$?
  echo "- patched upstream, the fork's test file: exit $pt ($( [ $pt = 0 ] && echo green || echo RED ))" >> "$V"
else
  echo "- the patch does NOT apply cleanly (see cherry-pick.log)" >> "$V"
  git -C "$PATCHED" status --short > "$OUT/patch/conflicts.txt" 2>&1
  git -C "$PATCHED" cherry-pick --abort >/dev/null 2>&1 || true
  git -C "$PATCHED" log --oneline "7244fe8e..$UP_FULL" -- sim/side.ts sim/battle.ts > "$OUT/patch/upstream-touching-commits.txt" 2>&1 || true
  PATCHED=$PLAIN
fi
if [ "$forkt" != 0 ]; then echo "- VERDICT: the test is red on plain upstream, so the patch is STILL NEEDED" >> "$V"; else echo "- VERDICT: the test is green on plain upstream, so the patch looks no longer needed" >> "$V"; fi
cat "$V"
echo "::endgroup::"

echo "::group::teams"
DS=$W/dataset-dl; mkdir -p "$DS"
if gh release download "$DATASET_TAG" --repo "$REPO" --dir "$DS" --pattern train-v1.tar.gz --pattern SHA256SUMS; then
  echo "$DATASET_TARBALL_SHA256  train-v1.tar.gz" > "$DS/pinned.sha256"
  (cd "$DS" && sha256sum --check pinned.sha256 && sha256sum --check SHA256SUMS) || { note "dataset checksum FAILED"; exit 1; }
  tar -tzf "$DS/train-v1.tar.gz" | grep -Ev '^train-v1/?$|^train-v1/[A-Za-z0-9_][A-Za-z0-9._-]*$' && { note "unexpected tar entry"; exit 1; }
  mkdir -p "$W/dataset"; tar -xzf "$DS/train-v1.tar.gz" -C "$W/dataset" --no-same-owner --no-same-permissions
  [[ "$(node -p "require('$W/dataset/train-v1/manifest.json').data_class")" == "synthetic" ]] || { note "dataset not synthetic"; exit 1; }
else note "train-v1 download FAILED"; fi
GEN=$W/gen; mkdir -p "$GEN"
specs=("fixtures=$ROOT/fixtures/teams" "train-v1=$W/dataset/train-v1")
i=0
for cfg in config/teams/gen9championsvgc2026regmc/generator*.json; do
  i=$((i+1)); id=$(basename "$cfg" .json | sed 's/^generator\.\?//; s/^$/base/')
  key=$(printf '%064x' $((i*7919+1))); akey=$(printf '%064x' $((i*104729+3)))
  if node packages/team-dataset/scripts/generate.ts generate --config "$cfg" --labels config/teams/gen9championsvgc2026regmc/labels.json --format gen9championsvgc2026regmc --out "$GEN/$id" --dataset-id "spike-$id" --generation-key "$key" --assignment-key "$akey" --dev 50 --validation 50 --training 2000 > "$GEN/$id.log" 2>&1; then
    specs+=("gen:$id=$GEN/$id"); note "generated $id"
  else note "generator $id FAILED: $(tail -n 2 "$GEN/$id.log" | tr '\n' ' ' | cut -c1-300)"; fi
done
node spike/md-revalidate/collect.ts "$W/teams.jsonl" "${specs[@]}" | tee "$OUT/team-counts.json"
echo "::endgroup::"

echo "::group::validate"
FMTS="gen9championsvgc2026regmc gen9championsvgc2026regmd"
SHOWDOWN_DIR=$OLD node spike/md-revalidate/validate.ts "$W/teams.jsonl" "$OUT/validate.old-pin-27c735b6.json" $FMTS
SHOWDOWN_DIR=$PLAIN node spike/md-revalidate/validate.ts "$W/teams.jsonl" "$OUT/validate.new-plain-$UP_SHA.json" $FMTS
[ $PATCH_OK = 1 ] && SHOWDOWN_DIR=$PATCHED node spike/md-revalidate/validate.ts "$W/teams.jsonl" "$OUT/validate.new-patched-$UP_SHA.json" $FMTS
echo "::endgroup::"

echo "::group::engine data and vocabulary"
EXF="gen9championsvgc2026regmc gen9championsvgc2026regmd gen9championsvgc2026regmcbo3 gen9championsvgc2026regmdbo3"
SHOWDOWN_DIR=$OLD node spike/md-revalidate/export.ts "$OUT/export/old" $EXF
SHOWDOWN_DIR=$PLAIN node spike/md-revalidate/export.ts "$OUT/export/new" $EXF
mkdir -p "$OUT/export/mc-new-vs-old"
R=gen9championsvgc2026regmc; D=gen9championsvgc2026regmd
cmp_() { # name oldfile-prefix-dir oldfmt newdir newfmt
  mkdir -p "$W/a" "$W/b"; rm -f "$W/a"/* "$W/b"/*
  for k in engine-data team-vocabulary; do cp "$2/$k.$3.json" "$W/a/$k.json" 2>/dev/null; cp "$4/$k.$5.json" "$W/b/$k.json" 2>/dev/null; done
  python3 -I spike/md-revalidate/diff.py "$W/a" "$W/b" "$OUT/diff.$1.md" "$OUT/diff.$1.json" > /dev/null
}
cmp_ "regmc-old-to-regmc-new" "$OUT/export/old" $R "$OUT/export/new" $R
cmp_ "regmc-old-to-regmd-new" "$OUT/export/old" $R "$OUT/export/new" $D
cmp_ "regmc-new-to-regmd-new" "$OUT/export/new" $R "$OUT/export/new" $D
echo "::endgroup::"
cp -r "$GEN"/*.log "$OUT/" 2>/dev/null
for f in "$GEN"/*/coverage.json; do [ -f "$f" ] && cp "$f" "$OUT/coverage.$(basename "$(dirname "$f")").json"; done
python3 -I spike/md-revalidate/summarise.py "$OUT" > /dev/null
cat "$OUT/SUMMARY.md" >> "$GITHUB_STEP_SUMMARY"
