#!/usr/bin/env bash
# Downloads the native module that the "Native module" workflow built at a git ref, verifies it and installs it at .tmp/ninjask
# (the layout `make ninjask` makes), so a campaign or a training run can use a CI-built module without a local Rust build.
#   scripts/fetch-native-module.sh REF [--dest DIR]
# REF is a branch, tag or commit of this repository. The script finds the newest successful run of native-module.yml for REF's
# commit (or dispatches one and waits), downloads its artifact, checks SHA256SUMS, and refuses unless build.json names the fork
# commit that PINNED_NINJASK_COMMIT holds at REF and the build was clean. Needs gh (authenticated), git and sha256sum; no Rust.
set -euo pipefail
ref="${1:?usage: fetch-native-module.sh REF [--dest DIR]}"
shift
dest=".tmp/ninjask"
if [[ "${1:-}" == "--dest" ]]; then dest="${2:?--dest needs a directory}"; fi
repo=$(git config --get remote.origin.url | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##')
sha=$(git rev-parse "$ref^{commit}" 2>/dev/null || git rev-parse "origin/$ref^{commit}")
pinned=$(git show "$sha:packages/showdown-bridge/src/ninjask-pin.ts" | sed -n 's/.*PINNED_NINJASK_COMMIT = "\([0-9a-f]\{40\}\)".*/\1/p')
[[ -n "$pinned" ]] || { echo "no PINNED_NINJASK_COMMIT at $ref" >&2; exit 1; }

find_run() {
  gh run list --repo "$repo" --workflow native-module.yml --status success --limit 50 --json databaseId,headSha --jq ".[] | select(.headSha==\"$sha\") | .databaseId" | head -1
}
run=$(find_run)
if [[ -z "$run" ]]; then
  echo "no successful run for $sha: dispatching" >&2
  gh workflow run native-module.yml --repo "$repo" --ref "$ref" -f ref="$sha"
  for _ in $(seq 1 30); do
    sleep 10
    id=$(gh run list --repo "$repo" --workflow native-module.yml --limit 10 --json databaseId,headSha,status --jq ".[] | select(.headSha==\"$sha\" and .status!=\"completed\") | .databaseId" | head -1)
    [[ -n "$id" ]] && break
  done
  [[ -n "${id:-}" ]] || { echo "the dispatched run did not appear" >&2; exit 1; }
  gh run watch "$id" --repo "$repo" --exit-status >&2
  run=$id
fi
echo "run $run" >&2

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
gh run download "$run" --repo "$repo" --dir "$tmp" >&2
art=$(find "$tmp" -maxdepth 1 -mindepth 1 -type d -name 'native-module-*' | head -1)
[[ -n "$art" ]] || { echo "the run has no native-module artifact" >&2; exit 1; }
(cd "$art" && sha256sum --check --quiet SHA256SUMS) || { echo "SHA256SUMS does not match the files" >&2; exit 1; }
# Nothing may be in the artifact that SHA256SUMS does not list.
listed=$(cd "$art" && awk '{print $2}' SHA256SUMS | LC_ALL=C sort)
present=$(cd "$art" && find ninjask -type f | LC_ALL=C sort)
[[ "$listed" == "$present" ]] || { echo "the artifact holds files SHA256SUMS does not list" >&2; exit 1; }
built=$(node -p "const b=require('$PWD/$art/ninjask/build.json');b.fork_commit+' '+b.fork_clean")
[[ "$built" == "$pinned true" ]] || { echo "build.json says '$built', not the clean pinned fork commit $pinned at $ref" >&2; exit 1; }
src=$(node -p "require('$PWD/$art/ninjask/SOURCE.json').monorepo_commit")
[[ "$src" == "$sha" ]] || { echo "the artifact was built from $src, not $sha" >&2; exit 1; }

rm -rf "$dest.new"
mkdir -p "$dest.new"
cp -r "$art/ninjask/." "$dest.new/"
chmod +x "$dest.new/target/release/ninjask-probe"
rm -rf "$dest"
mv "$dest.new" "$dest"
echo "installed native module for fork $pinned at $dest" >&2
