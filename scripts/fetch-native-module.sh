#!/usr/bin/env bash
# Downloads the native module that the "Native module" workflow built at a git ref, verifies it and installs it at .tmp/ninjask
# (the layout `make ninjask` makes), so a campaign or a training run can use a CI-built module without a local Rust build.
#   scripts/fetch-native-module.sh REF [--dest DIR]
# REF is a branch, tag or commit of this repository. The script finds a successful run of native-module.yml named for REF's commit
# (its artifact not expired), or dispatches one on main and waits, downloads the artifact next to the destination, verifies it,
# and swaps it in with a rename. It refuses unless the artifact holds exactly the regular files SHA256SUMS lists (no symlink, no
# extra or missing file, no absolute or `..` path), build.json names the clean PINNED_NINJASK_COMMIT of REF, and SOURCE.json names
# REF's commit. Needs gh (authenticated), git, jq, find and sha256sum; no Rust, no Node. Artifact content is only ever read as
# data (jq, sha256sum); it is never put into a program.
set -euo pipefail

die() { echo "fetch-native-module: $*" >&2; exit 1; }
HEX40='^[0-9a-f]{40}$'

# The destination must be a plain directory path that is not the root or the home directory.
check_dest() {
  local d="${1:-}"
  [[ -n "$d" ]] || die "empty destination"
  d=$(realpath -m -- "$d")
  [[ "$d" != "/" && "$d" != "$(realpath -m -- "${HOME:-/nonexistent}")" ]] || die "refusing to replace $d"
  [[ "$d" != "$(realpath -m -- "$PWD")" ]] || die "refusing to replace the working directory"
  [[ -d "$(dirname -- "$d")" ]] || die "the parent of $d does not exist"
  printf '%s\n' "$d"
}

# verify DIR PINNED_FORK_COMMIT SHA: DIR is an unpacked artifact.
verify() {
  local art="$1" pinned="$2" sha="$3"
  [[ "$pinned" =~ $HEX40 && "$sha" =~ $HEX40 ]] || die "bad commit id"
  [[ -f "$art/SHA256SUMS" && ! -L "$art/SHA256SUMS" && -d "$art/ninjask" && ! -L "$art/ninjask" ]] || die "not a native-module artifact"
  # Only regular files and directories, anywhere: a symlink (or a device, fifo, socket) could point out of the artifact.
  [[ -z "$(find "$art" -mindepth 1 ! -type f ! -type d -print -quit)" ]] || die "the artifact holds a symlink or a special file"
  local path_re='^ninjask/[A-Za-z0-9._+/-]+$'
  local listed present line p
  listed=$(
    while IFS= read -r line; do
      [[ "$line" =~ ^[0-9a-f]{64}\ \ (.+)$ ]] || die "malformed SHA256SUMS line"
      p="${BASH_REMATCH[1]}"
      [[ "$p" =~ $path_re && "/$p/" != *"/../"* && "/$p/" != *"/./"* && "$p" != *"//"* ]] || die "unsafe path in SHA256SUMS"
      printf '%s\n' "$p"
    done < "$art/SHA256SUMS" | LC_ALL=C sort
  )
  present=$(cd "$art" && find ninjask -type f | LC_ALL=C sort)
  [[ -n "$listed" && "$listed" == "$present" ]] || die "the files of the artifact are not exactly the files SHA256SUMS lists"
  (cd "$art" && sha256sum --check --quiet --strict SHA256SUMS) >&2 || die "SHA256SUMS does not match the files"
  local built clean src
  built=$(jq -er '.fork_commit' "$art/ninjask/build.json") || die "build.json has no fork_commit"
  clean=$(jq -er '.fork_clean | tostring' "$art/ninjask/build.json") || die "build.json has no fork_clean"
  src=$(jq -er '.monorepo_commit' "$art/ninjask/SOURCE.json") || die "SOURCE.json has no monorepo_commit"
  [[ "$built" == "$pinned" && "$clean" == "true" ]] || die "build.json is not the clean pinned fork commit $pinned"
  [[ "$src" == "$sha" ]] || die "the artifact was built from another commit than $sha"
}

if [[ "${1:-}" == "--verify" ]]; then verify "${2:?}" "${3:?}" "${4:?}"; exit 0; fi
if [[ "${1:-}" == "--check-dest" ]]; then check_dest "${2-}" >/dev/null; exit 0; fi

ref="${1:?usage: fetch-native-module.sh REF [--dest DIR]}"
shift
[[ "$ref" != -* ]] || die "unknown flag $ref"
dest_arg=".tmp/ninjask"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) [[ $# -ge 2 ]] || die "--dest needs a directory"; dest_arg="$2"; shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
dest=$(check_dest "$dest_arg")

repo=$(git config --get remote.origin.url | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##')
sha=$(git rev-parse --verify --end-of-options "$ref^{commit}" 2>/dev/null || git rev-parse --verify --end-of-options "origin/$ref^{commit}") || die "no such ref $ref"
[[ "$sha" =~ $HEX40 ]] || die "no such ref $ref"
pinned=$(git show "$sha:packages/showdown-bridge/src/ninjask-pin.ts" | sed -n 's/.*PINNED_NINJASK_COMMIT = "\([0-9a-f]\{40\}\)".*/\1/p')
[[ "$pinned" =~ $HEX40 ]] || die "no PINNED_NINJASK_COMMIT at $ref"

title="native module @ $sha"
# The newest run of this commit's title that succeeded after $1 (an ISO time) and whose artifact has not expired.
find_run() {
  local since="$1" id
  while read -r id; do
    [[ -n "$id" ]] || continue
    if [[ "$(gh api "repos/$repo/actions/runs/$id/artifacts" --jq '[.artifacts[] | select(.expired == false and (.name | startswith("native-module-")))] | length')" -ge 1 ]]; then
      echo "$id"; return 0
    fi
  done < <(gh run list --repo "$repo" --workflow native-module.yml --limit 100 --json databaseId,displayTitle,createdAt,conclusion \
    --jq ".[] | select(.displayTitle == \"$title\" and .conclusion == \"success\" and .createdAt >= \"$since\") | .databaseId")
  return 1
}

run=$(find_run "1970-01-01T00:00:00Z" || true)
if [[ -z "$run" ]]; then
  echo "no usable run for $sha: dispatching on main" >&2
  since=$(date -u -d '-30 seconds' +%Y-%m-%dT%H:%M:%SZ)
  # workflow_dispatch takes a branch or tag for --ref (the workflow file comes from main), the commit goes in as the input.
  gh workflow run native-module.yml --repo "$repo" --ref main -f ref="$sha"
  id=""
  for _ in $(seq 1 30); do
    sleep 10
    id=$(gh run list --repo "$repo" --workflow native-module.yml --limit 50 --json databaseId,displayTitle,createdAt \
      --jq "[.[] | select(.displayTitle == \"$title\" and .createdAt >= \"$since\")] | (.[0].databaseId // empty)")
    [[ -n "$id" ]] && break
  done
  [[ -n "$id" ]] || die "the dispatched run did not appear"
  gh run watch "$id" --repo "$repo" >&2 || true
  [[ "$(gh run view "$id" --repo "$repo" --json conclusion --jq .conclusion)" == "success" ]] || die "run $id did not succeed"
  run=$id
fi
echo "run $run" >&2

parent=$(dirname -- "$dest")
stage=$(mktemp -d "$parent/.native-module.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
gh run download "$run" --repo "$repo" --dir "$stage/dl" >&2
mapfile -t arts < <(find "$stage/dl" -mindepth 1 -maxdepth 1 -name 'native-module-*')
[[ ${#arts[@]} -eq 1 && -d "${arts[0]}" && ! -L "${arts[0]}" ]] || die "expected exactly one native-module artifact"
verify "${arts[0]}" "$pinned" "$sha"
chmod +x "${arts[0]}/ninjask/target/release/ninjask-probe"
# Swap in with renames: the old tree is moved aside first and put back if the new one cannot take its place.
if [[ -e "$dest" ]]; then mv -T -- "$dest" "$stage/old"; fi
if ! mv -T -- "${arts[0]}/ninjask" "$dest"; then
  [[ -e "$stage/old" ]] && mv -T -- "$stage/old" "$dest"
  die "could not install"
fi
echo "installed native module for fork $pinned at $dest" >&2
