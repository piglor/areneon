#!/usr/bin/env bash
# Turns a fresh Linux machine into a training run host at one commit (docs/run-host.md).
#   setup-run-host.sh --commit SHA --dir DIR --generations N --games G [--runs K] [--prune-keep N] (--ledger HEX12 | --without-native) [--without-gpu]
# This part needs git, curl, tar and sha256sum only: it checks the public repository out at exactly SHA (with the pinned
# Showdown source), downloads the uv named in config/run-host/requirements.json against its SHA-256, and hands over to
# `scripts/run_host.py`, which checks the machine before it installs anything. It reads no credential and never uses sudo.
set -euo pipefail

die() { echo "setup-run-host: $1: $2" >&2; exit "${3:-1}"; }

commit="" dir="" rest=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --commit) [[ $# -ge 2 ]] || die usage "--commit needs a value" 2; commit="$2"; shift 2 ;;
    --dir) [[ $# -ge 2 ]] || die usage "--dir needs a value" 2; dir="$2"; shift 2 ;;
    *) rest+=("$1"); shift ;;
  esac
done
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || die usage "--commit is a full commit hash (40 lowercase hex digits)" 2
[[ -n "$dir" ]] || die usage "--dir names the checkout to make" 2
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || die platform "only Linux on x86-64 is supported"
for tool in git curl tar sha256sum; do
  command -v "$tool" >/dev/null || die tool_missing "install $tool first (Ubuntu: apt-get install -y git curl make xz-utils)"
done

# The driver first, before anything is downloaded: a rented machine with the wrong image is given back in its first minute.
# `scripts/run_host.py` checks it again against the locked torch; a test holds this number to that lock.
cuda_needed=13.0
if [[ " ${rest[*]} " != *" --without-gpu "* ]]; then
  header=$(nvidia-smi 2>/dev/null) || die gpu_missing "nvidia-smi does not work here: on Google Cloud install the driver first (docs/run-host.md), anywhere else give the machine back and rent one with an NVIDIA GPU and its driver installed"
  cuda=$(sed -nE 's/.*CUDA (UMD )?Version: *([0-9]+\.[0-9]+).*/\2/p' <<<"$header" | head -n 1)
  [[ -n "$cuda" && "$(printf '%s\n' "$cuda_needed" "$cuda" | sort -V | head -n 1)" == "$cuda_needed" ]] ||
    die driver_old "this machine's NVIDIA driver is too old (it runs CUDA ${cuda:-?}, training needs $cuda_needed): give the machine back and rent one whose image has driver 580 or newer"
fi

# A download is tried five times: a site that fails for a moment must not cost a start of a rented machine.
again() {
  local try
  for try in 1 2 3 4; do
    "$@" && return
    echo "run-host: a download failed, trying again" >&2
    sleep "${RUN_HOST_PAUSE_S:-10}"
  done
  "$@"
}

repo="${RUN_HOST_REPO_URL:-https://github.com/piglor/areneon}"
if [[ ! -e "$dir" ]]; then
  # Made beside its place and moved there when it is whole, so an interrupted start leaves no half checkout under --dir.
  mkdir -p -- "$(dirname -- "$dir")"
  part=$(mktemp -d "$dir.partial-XXXXXX")
  trap 'rm -rf -- "$part"' EXIT
  git -C "$part" init -q
  git -C "$part" remote add origin "$repo"
  again git -C "$part" fetch -q --depth 1 origin "$commit" || die fetch_failed "the commit could not be fetched: the repository does not have it or cannot be reached; run the script again"
  git -C "$part" checkout -q --detach FETCH_HEAD
  chmod 755 "$part"
  mv -T -- "$part" "$dir"
  trap - EXIT
elif [[ "$(git -C "$dir" rev-parse --show-toplevel 2>/dev/null)" != "$(cd -- "$dir" && pwd -P)" ]]; then
  die directory_in_use "--dir exists and is not a checkout this script made"
elif ! git -C "$dir" rev-parse -q --verify HEAD >/dev/null; then
  die checkout_incomplete "--dir holds a checkout that was never finished: remove it and run the script again"
fi
cd -- "$dir"
[[ "$(git rev-parse HEAD)" == "$commit" ]] || die commit_mismatch "the checkout is at another commit"
again git submodule update -q --init --depth 1 vendor/pokemon-showdown || die fetch_failed "the pinned Showdown could not be fetched: run the script again"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || die tree_dirty "the checkout has changed tracked files"
# Python is started here, so a stray module of this directory or of scripts/ could be imported in place of the real one.
[[ -z "$(git ls-files --others --exclude-standard -- '*.py' '*.pyc' '*.so' | head -n 1)" ]] || die untracked_code "the checkout holds Python files that are not the commit's"

pin() { sed -n "s/^  \"$1\": \"\([0-9a-f.]*\)\",\$/\1/p" config/run-host/requirements.json; }
version=$(pin uv_version) digest=$(pin uv_sha256)
[[ -n "$version" && "$digest" =~ ^[0-9a-f]{64}$ ]] || die pins_missing "config/run-host/requirements.json names no uv version and hash"
uv="$PWD/.tmp/run-host/uv-$version"
if [[ ! -x "$uv/uv" ]]; then
  part=$(mktemp -d)
  trap 'rm -rf -- "$part"' EXIT
  name=uv-x86_64-unknown-linux-gnu
  again curl -fsSL --proto '=https,file' -o "$part/uv.tar.gz" "${RUN_HOST_UV_URL:-https://github.com/astral-sh/uv/releases/download}/$version/$name.tar.gz" ||
    die download_failed "uv could not be downloaded"
  echo "$digest  $part/uv.tar.gz" | sha256sum -c --status || die hash_mismatch "the uv download does not match its pinned SHA-256"
  tar -xzf "$part/uv.tar.gz" -C "$part"
  mkdir -p -- "$uv"
  mv -- "$part/$name/uv" "$uv/uv"
  rm -rf -- "$part"
  trap - EXIT
fi
export PATH="$uv:$PATH"
exec uv run --no-project --python "$(pin python)" python -m scripts.run_host "${rest[@]}"
