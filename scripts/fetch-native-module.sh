#!/usr/bin/env bash
# Downloads the native module that the "Native module" workflow built at a git ref and installs it at .tmp/ninjask (the layout
# `make ninjask` makes), so a campaign or a training run can use a CI-built module without a local Rust build.
#   scripts/fetch-native-module.sh REF [--dest DIR]
# REF is a branch, tag or commit of this repository. This script only finds and downloads: it takes a successful run of
# native-module.yml that was dispatched by hand on exactly REF's commit (the run's head SHA, so the workflow file that ran is the
# commit's own; never a push) and whose artifact has not expired, or dispatches one on a branch whose head is that commit and
# waits. All verification and the install are scripts/native_module_artifact.py
# TRUST: a run of any branch is accepted when its head SHA is the requested commit, so for a commit that is not on main, that
# commit's own workflow built the artifact (its code ran in CI and produced what is installed). Fetch only commits you trust:
# your own reviewed branches or main. A commit that is not an ancestor of origin/main is fetched with a warning on stderr.
# (stdlib Python, run isolated): exact file set, no links, hashes, build and source commits, atomic swap. Needs gh
# (authenticated), git, jq and python3; no Rust, no Node.
set -euo pipefail
shopt -s inherit_errexit

die() { echo "fetch-native-module: $*" >&2; exit 1; }
HEX40='^[0-9a-f]{40}$'
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

[[ $# -ge 1 && "$1" != -* ]] || die "usage: fetch-native-module.sh REF [--dest DIR]"
ref="$1"
shift
dest=".tmp/ninjask" mkparent="--mkparent"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) [[ $# -ge 2 ]] || die "--dest needs a directory"; dest="$2"; mkparent=""; shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done

repo=$(git config --get remote.origin.url | sed -E 's#(git@github.com:|https://github.com/)##; s#\.git$##')
sha=$(git rev-parse --verify --end-of-options "$ref^{commit}" 2>/dev/null || git rev-parse --verify --end-of-options "origin/$ref^{commit}") || die "no such ref $ref"
[[ "$sha" =~ $HEX40 ]] || die "no such ref $ref"
pinned=$(git show "$sha:packages/showdown-bridge/src/ninjask-pin.ts" | sed -n 's/.*PINNED_NINJASK_COMMIT = "\([0-9a-f]\{40\}\)".*/\1/p')
[[ "$pinned" =~ $HEX40 ]] || die "no PINNED_NINJASK_COMMIT at $ref"

if ! git merge-base --is-ancestor "$sha" origin/main 2>/dev/null; then
  echo "fetch-native-module: warning: $sha is not an ancestor of origin/main; its own workflow built the module, so fetch only commits you trust" >&2
fi

title="native module @ $sha"
# Only runs started by hand on exactly this commit: a run of another commit could carry a modified copy of the workflow.
RUNS='.headSha == "'"$sha"'" and .event == "workflow_dispatch"'
list_runs() { # the runs of this commit's title above run id $1 that succeeded (ids, one per line)
  gh run list --repo "$repo" --workflow native-module.yml --event workflow_dispatch --limit 100 \
    --json databaseId,displayTitle,conclusion,headSha,event \
    --jq ".[] | select($RUNS and .displayTitle == \"$title\" and .conclusion == \"success\" and .databaseId > $1) | .databaseId"
}
numeric() { [[ "$1" =~ ^[0-9]+$ ]] || die "unexpected answer from gh: $1"; }
find_run() { # the newest such run whose artifact has not expired; empty if none. A failing gh call is fatal.
  local list id n
  list=$(list_runs 0)
  for id in $list; do
    numeric "$id"
    n=$(gh api "repos/$repo/actions/runs/$id/artifacts" --jq '[.artifacts[] | select(.expired == false and (.name | startswith("native-module-")))] | length')
    numeric "$n"
    if [[ "$n" -ge 1 ]]; then echo "$id"; return 0; fi
  done
}

run=$(find_run)
if [[ -z "$run" ]]; then
  # The workflow builds the commit it is dispatched on, so the dispatch names a branch whose head is this commit.
  branch=$(git for-each-ref --format='%(refname:short)' --points-at "$sha" refs/remotes/origin refs/heads | sed 's#^origin/##' | grep -vxE 'HEAD|origin' | head -n 1 || true)
  [[ -n "$branch" ]] || die "no usable run for $sha and no branch of $repo has it as its head: push a branch at it"
  echo "no usable run for $sha: dispatching on $branch" >&2
  before=$(gh run list --repo "$repo" --workflow native-module.yml --limit 100 --json databaseId --jq 'map(.databaseId) | (max // 0)')
  numeric "$before"
  gh workflow run native-module.yml --repo "$repo" --ref "$branch"
  id=""
  for _ in $(seq 1 "${FETCH_NM_POLLS:-30}"); do
    sleep "${FETCH_NM_POLL_SECS:-10}"
    id=$(gh run list --repo "$repo" --workflow native-module.yml --event workflow_dispatch --limit 50 \
      --json databaseId,displayTitle,headSha,event \
      --jq "[.[] | select($RUNS and .displayTitle == \"$title\" and .databaseId > $before)] | (.[0].databaseId // empty)")
    [[ -n "$id" ]] && break
  done
  [[ -n "$id" ]] || die "the dispatched run did not appear (the commit's native-module.yml may predate the input-less workflow, so an older commit cannot be built this way)"
  numeric "$id"
  gh run watch "$id" --repo "$repo" >&2 || true
  [[ "$(gh run view "$id" --repo "$repo" --json conclusion --jq .conclusion)" == "success" ]] || die "run $id did not succeed"
  run=$id
fi
numeric "$run"
echo "run $run" >&2

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
gh run download "$run" --repo "$repo" --dir "$tmp/dl" >&2
python3 -I "$here/native_module_artifact.py" install --download "$tmp/dl" --pinned "$pinned" --sha "$sha" --dest "$dest" $mkparent
# The wave host's Python extension rides in the same artifact as ninjask/loop-py/ (python/areneon_loop_py.abi3.so and build.json, which
# names the commit of this repository it was built from), covered by the same SHA256SUMS and SOURCE.json checks. It belongs beside the
# module, at the layout `make native-loop-py` makes (.tmp/loop-py), so it is moved out of the installed module. An artifact without
# one (built before the extension was added) is fine for campaigns; the window's gate refuses it.
if [[ -d "$dest/loop-py" ]]; then
  loop_dest="$(dirname -- "$dest")/loop-py"
  rm -rf -- "$loop_dest"
  mv -- "$dest/loop-py" "$loop_dest"
  echo "installed the wave host's extension at $loop_dest" >&2
else
  echo "this artifact carries no wave host extension" >&2
fi
