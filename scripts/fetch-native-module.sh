#!/usr/bin/env bash
# Downloads the native module that the "Native module" workflow built at a git ref, verifies it and installs it at .tmp/ninjask
# (the layout `make ninjask` makes), so a campaign or a training run can use a CI-built module without a local Rust build.
#   scripts/fetch-native-module.sh REF [--dest DIR]
# REF is a branch, tag or commit of this repository. The script finds a successful run of native-module.yml named for REF's commit
# (its artifact not expired), or dispatches one on main and waits, downloads the artifact next to the destination, verifies it,
# and swaps it in with renames. It refuses unless the artifact holds exactly the regular files SHA256SUMS lists (no symlink, no
# extra, missing or repeated file, only plain path characters), build.json names the clean PINNED_NINJASK_COMMIT of REF, and
# SOURCE.json names REF's commit. Needs gh (authenticated), git, jq, find and sha256sum; no Rust, no Node. Artifact content is only
# ever read as data (jq, sha256sum, comparisons); it is never put into a program.
#
# Each check line below ends in `# check:<name>`: tests/scripts/test_fetch_native_module.py deletes each such line in a copy of
# this script and requires the test of that check to fail, so no check goes untested.
set -euo pipefail
shopt -s inherit_errexit

die() { echo "fetch-native-module: $*" >&2; exit 1; }
HEX40='^[0-9a-f]{40}$'
# A path inside the artifact: `ninjask`, then components of plain characters (no newline, no space, no `.` or `..` component).
SAFE_PATH='^ninjask(/[A-Za-z0-9_+-][A-Za-z0-9._+-]*)*$'

# check_dest DEST [mkparent]: prints the normalised destination, or dies if it must not be replaced.
check_dest() {
  local arg="${1:-}" d pwd_real home_real
  [[ -n "$arg" ]] || die "empty destination"
  [[ ! -L "${arg%/}" ]] || die "refusing a destination that is a symlink" # check:dest-symlink
  d=$(realpath -m -- "$arg")
  pwd_real=$(realpath -m -- "$PWD")
  home_real=$(realpath -m -- "${HOME:-/nonexistent}")
  [[ "$d" != "/" && "$d" != "$home_real" ]] || die "refusing to replace $d" # check:dest-root-home
  [[ "$pwd_real/" != "$d/"* ]] || die "refusing to replace the working directory or one of its parents" # check:dest-pwd
  if [[ "${2:-}" == "mkparent" ]]; then mkdir -p -- "$(dirname -- "$d")"; fi
  [[ -d "$(dirname -- "$d")" ]] || die "the parent of $d does not exist" # check:dest-parent
  printf '%s\n' "$d"
}

# verify DIR PINNED_FORK_COMMIT SHA: DIR is an unpacked artifact.
verify() {
  local art="$1" pinned="$2" sha="$3" line p sums
  [[ "$pinned" =~ $HEX40 && "$sha" =~ $HEX40 ]] || die "bad commit id"
  [[ -d "$art" && ! -L "$art" && -f "$art/SHA256SUMS" && ! -L "$art/SHA256SUMS" && -d "$art/ninjask" && ! -L "$art/ninjask" ]] || die "not a native-module artifact" # check:artifact-shape
  # Only regular files and directories, anywhere: a symlink (or a device, fifo, socket) could point out of the artifact.
  [[ -z "$(find "$art" -mindepth 1 ! -type f ! -type d -print -quit)" ]] || die "the artifact holds a symlink or a special file" # check:symlink
  # Every path under ninjask/ (directories too) is plain: no newline, no space, no `..`.
  while IFS= read -r -d '' p; do
    [[ "$p" =~ $SAFE_PATH ]] || die "unsafe path in the artifact" # check:artifact-paths
  done < <(cd "$art" && find ninjask -print0)
  sums="$art/SHA256SUMS"
  [[ -s "$sums" && "$(tail -c1 -- "$sums" | od -An -c | tr -d ' ')" == '\n' ]] || die "SHA256SUMS must end with a newline" # check:sums-newline
  local -a listed=()
  # `|| [[ -n $line ]]`: a last line with no newline is still read, and so still checked.
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[0-9a-f]{64}\ \ (.+)$ ]] || die "malformed SHA256SUMS line"
    p="${BASH_REMATCH[1]}"
    [[ "$p" =~ $SAFE_PATH ]] || die "unsafe path in SHA256SUMS" # check:sums-paths
    listed+=("$p")
  done < "$sums"
  [[ ${#listed[@]} -gt 0 ]] || die "SHA256SUMS lists nothing"
  # Compared NUL-delimited, so no name can pass as two.
  [[ "$(printf '%s\0' "${listed[@]}" | LC_ALL=C sort -z | tr '\0' '\n' | wc -l)" == "$(printf '%s\0' "${listed[@]}" | LC_ALL=C sort -zu | tr '\0' '\n' | wc -l)" ]] || die "SHA256SUMS lists a path twice" # check:sums-duplicates
  cmp -s <(printf '%s\0' "${listed[@]}" | LC_ALL=C sort -z) <(cd "$art" && find ninjask -type f -print0 | LC_ALL=C sort -z) || die "the files of the artifact are not exactly the files SHA256SUMS lists" # check:exact-set
  (cd "$art" && sha256sum --check --quiet --strict SHA256SUMS) >&2 || die "SHA256SUMS does not match the files" # check:checksums
  # The values are compared inside jq, exactly (no command substitution that would strip a newline).
  jq -e --arg pinned "$pinned" '.fork_commit == $pinned' -- "$art/ninjask/build.json" >/dev/null || die "build.json does not name the pinned fork commit $pinned" # check:fork-commit
  jq -e '.fork_clean == true' -- "$art/ninjask/build.json" >/dev/null || die "build.json is not a clean build" # check:fork-clean
  jq -e --arg sha "$sha" '.monorepo_commit == $sha' -- "$art/ninjask/SOURCE.json" >/dev/null || die "the artifact was built from another commit than $sha" # check:source-commit
}

# A seam for the tests of the install: FETCH_NM_TEST_HOOK=<point>:<sleep|fail> pauses or fails the install at that point.
hook() {
  [[ "${FETCH_NM_TEST_HOOK:-}" == "$1:"* ]] || return 0
  case "${FETCH_NM_TEST_HOOK#*:}" in
    sleep) sleep 30 & wait $! ;;
    fail) return 1 ;;
  esac
}

stage="" dest=""
# On every exit, including SIGINT and SIGTERM: if the destination is missing and the old tree is aside, put it back, then remove the stage.
cleanup() {
  local rc=$?
  trap - EXIT
  if [[ -n "$stage" && -d "$stage" ]]; then
    if [[ -n "$dest" && ! -e "$dest" && ! -L "$dest" && -e "$stage/old" ]]; then
      mv -T -- "$stage/old" "$dest" || { echo "fetch-native-module: could not restore $dest; the old tree is in $stage/old" >&2; exit "$rc"; } # check:rollback
    fi
    rm -rf -- "$stage"
  fi
  exit "$rc"
}

# install_tree SRC: moves SRC to $dest; $stage (beside $dest) holds the old tree meanwhile.
install_tree() {
  local src="$1"
  if [[ -e "$dest" || -L "$dest" ]]; then mv -T -- "$dest" "$stage/old"; fi
  hook aside
  if ! { hook swap && mv -T -- "$src" "$dest"; }; then
    die "could not install" # the exit trap (cleanup) puts the old tree back
  fi
}

if [[ "${1:-}" == "--verify" ]]; then
  [[ $# -eq 4 ]] || die "usage: --verify DIR PINNED SHA" # check:verify-args
  verify "$2" "$3" "$4"; exit 0
fi
if [[ "${1:-}" == "--check-dest" ]]; then
  [[ $# -ge 2 && $# -le 3 && ( $# -eq 2 || "$3" == "mkparent" ) ]] || die "usage: --check-dest DEST [mkparent]"
  check_dest "${2-}" "${3:-}" >/dev/null; exit 0
fi
if [[ "${1:-}" == "--install" ]]; then # SRC DEST: the swap alone, for its tests
  [[ $# -eq 3 ]] || die "usage: --install SRC DEST"
  dest=$(check_dest "$3")
  stage=$(mktemp -d "$(dirname -- "$dest")/.native-module.XXXXXX")
  trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
  install_tree "$2"
  exit 0
fi

ref="${1:?usage: fetch-native-module.sh REF [--dest DIR]}"
shift
[[ "$ref" != -* ]] || die "unknown flag $ref"
dest_arg=".tmp/ninjask" mk="mkparent"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) [[ $# -ge 2 ]] || die "--dest needs a directory"; dest_arg="$2"; mk=""; shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
dest=$(check_dest "$dest_arg" "$mk")

repo=$(git config --get remote.origin.url | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##')
sha=$(git rev-parse --verify --end-of-options "$ref^{commit}" 2>/dev/null || git rev-parse --verify --end-of-options "origin/$ref^{commit}") || die "no such ref $ref"
[[ "$sha" =~ $HEX40 ]] || die "no such ref $ref"
pinned=$(git show "$sha:packages/showdown-bridge/src/ninjask-pin.ts" | sed -n 's/.*PINNED_NINJASK_COMMIT = "\([0-9a-f]\{40\}\)".*/\1/p')
[[ "$pinned" =~ $HEX40 ]] || die "no PINNED_NINJASK_COMMIT at $ref"

title="native module @ $sha"
# The newest successful run of this commit's title (run ids above $1) whose artifact has not expired; empty if none. A failing gh call is fatal.
find_run() {
  local after="$1" list id n
  list=$(gh run list --repo "$repo" --workflow native-module.yml --limit 100 --json databaseId,displayTitle,conclusion \
    --jq ".[] | select(.displayTitle == \"$title\" and .conclusion == \"success\" and .databaseId > $after) | .databaseId")
  for id in $list; do
    n=$(gh api "repos/$repo/actions/runs/$id/artifacts" --jq '[.artifacts[] | select(.expired == false and (.name | startswith("native-module-")))] | length')
    [[ "$n" =~ ^[0-9]+$ ]] || die "unexpected answer from gh"
    if [[ "$n" -ge 1 ]]; then echo "$id"; return 0; fi
  done
}
latest_id() { # the highest run id of the workflow so far (0 if none)
  gh run list --repo "$repo" --workflow native-module.yml --limit 100 --json databaseId --jq 'map(.databaseId) | (max // 0)'
}

run=$(find_run 0)
if [[ -z "$run" ]]; then
  echo "no usable run for $sha: dispatching on main" >&2
  before=$(latest_id)
  [[ "$before" =~ ^[0-9]+$ ]] || die "unexpected answer from gh"
  # workflow_dispatch takes a branch or tag for --ref (the workflow file comes from main), the commit goes in as the input.
  gh workflow run native-module.yml --repo "$repo" --ref main -f ref="$sha"
  id=""
  for _ in $(seq 1 30); do
    sleep 10
    id=$(gh run list --repo "$repo" --workflow native-module.yml --limit 50 --json databaseId,displayTitle \
      --jq "[.[] | select(.displayTitle == \"$title\" and .databaseId > $before)] | (.[0].databaseId // empty)")
    [[ -n "$id" ]] && break
  done
  [[ -n "$id" ]] || die "the dispatched run did not appear"
  gh run watch "$id" --repo "$repo" >&2 || true
  [[ "$(gh run view "$id" --repo "$repo" --json conclusion --jq .conclusion)" == "success" ]] || die "run $id did not succeed"
  run=$id
fi
echo "run $run" >&2

stage=$(mktemp -d "$(dirname -- "$dest")/.native-module.XXXXXX")
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
gh run download "$run" --repo "$repo" --dir "$stage/dl" >&2
mapfile -t arts < <(find "$stage/dl" -mindepth 1 -maxdepth 1 -name 'native-module-*')
[[ ${#arts[@]} -eq 1 && -d "${arts[0]}" && ! -L "${arts[0]}" ]] || die "expected exactly one native-module artifact"
verify "${arts[0]}" "$pinned" "$sha"
chmod +x "${arts[0]}/ninjask/target/release/ninjask-probe"
install_tree "${arts[0]}/ninjask"
echo "installed native module for fork $pinned at $dest" >&2
