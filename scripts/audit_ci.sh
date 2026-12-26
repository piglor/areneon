#!/bin/bash
# THROWAWAY. audit_ci.sh NAME... : random games on the module in .tmp with the full audit; "plain-N" is the whole pool, any other name a move or an ability.
# "tamper" plays a few games in which one digest of each kind is changed: the audit has to find exactly those.
set -uo pipefail
export PYTHON="$PWD/.venv/bin/python" REPLAY="$PWD/scripts" OMP_NUM_THREADS=1 PLAYER="$PWD/scripts/audit_player.sh"
export PYTHONPATH="$PWD/ml:$PWD/packages/schema/python:$PWD/.tmp/loop-py/python"
F=.tmp/ninjask/data/format/gen9championsvgc2026regmd
bad=0
for name in "$@"; do
  key="final-${name// /}"; out="$PWD/out/$key"; mkdir -p "$out"; games=250
  unset SOURCE TAMPER; export ARENEON_AUDIT_DUMP="$out/dump"
  case "$name" in plain-*) games=300;; tamper-*) games=8; export TAMPER="${name#tamper-}";; *) export SOURCE="$name";; esac
  node packages/team-dataset/scripts/audit-rehearsal.ts "$out" "$key" "$games" > "$out/log.txt" 2>&1
  n=$(cat "$out/dump/differences.jsonl" 2>/dev/null | wc -l); played=$(cat "$out/records.jsonl" 2>/dev/null | wc -l)
  echo "== $name: $played of $games games, $n differing decisions; $(grep -h '^ended\|^{"audit' "$out/log.txt" | cut -c1-260)"
  grep -h '^game ' "$out/log.txt" | head -5
  if [ "$played" != "$games" ]; then bad=1; tail -5 "$out/log.txt" | cut -c1-400; fi
  case "$name" in tamper-*) [ "$n" = 1 ] || { echo "THE CONTROL FAILED"; exit 2; }; continue;; esac
  "$PYTHON" -I scripts/audit_foreign_state.py "$out/records.jsonl"
  if [ "$n" -gt 0 ]; then
    bad=1
    "$PYTHON" -I scripts/audit_transform_seen.py "$out"
    "$PYTHON" -W ignore scripts/audit_replay.py "$out/dump" "$out/replayed.json" --wave g3-a1 --dex "$F.json" --open-dex "${F}bo3.json" --root "$PWD" --config "$out/config.json" --engine-data fixtures/showdown/gen9championsvgc2026regmd/engine-data-2.json 2>&1 | tail -3 | cut -c1-600
  else rm -rf "$out/play" "$out/service" "$out/dump"; fi
  gzip -f "$out/records.jsonl"
done
exit $bad
