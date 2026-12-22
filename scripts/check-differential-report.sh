#!/usr/bin/env bash
# The verdict of a differential self-report: exit 0 only when it lists no difference. Usage: check-differential-report.sh REPORT.json
# It prints the count (to the step summary when GITHUB_STEP_SUMMARY is set) and fails, with an `::error::` line, when the count
# is not zero or cannot be read as a number (a missing, broken or differently shaped report is never a pass).
set -uo pipefail
report="${1:?usage: check-differential-report.sh REPORT.json}"
count="$(jq -er 'if (.differences | type) == "array" then .differences | length else error("no list") end' "$report" 2>/dev/null)" || count=""
if ! [[ "$count" =~ ^[0-9]+$ ]]; then
  echo "::error::the differential report's difference count cannot be read"
  exit 1
fi
line="commit ${GITHUB_SHA:-unknown}: ${count} differences"
echo "$line"
[[ -n "${GITHUB_STEP_SUMMARY:-}" ]] && echo "$line" >> "$GITHUB_STEP_SUMMARY"
if [[ "$count" -ne 0 ]]; then
  echo "::error::the differential report lists ${count} differences"
  exit 1
fi
