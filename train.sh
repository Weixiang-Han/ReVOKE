#!/usr/bin/env bash
set -euo pipefail
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$PACKAGE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PACKAGE_DIR"
MODEL="${1:-intern}"
if [[ $# -gt 0 ]]; then shift; fi
OUTPUT="runs/${MODEL}_protected"
for ((i=1; i<=$#; i++)); do
    ARG="${!i}"
    if [[ "$ARG" == --output ]]; then j=$((i+1)); OUTPUT="${!j}"; fi
    if [[ "$ARG" == --output=* ]]; then OUTPUT="${ARG#--output=}"; fi
done
mkdir -p -- "$(dirname -- "$OUTPUT")"
exec > >(tee -a -- "${OUTPUT}.log") 2>&1
export REVOKE_LOG_CAPTURED=1
printf '[launch] start=%s model=%s command=' "$(date -Is)" "$MODEL"
printf '%q ' "${REVOKE_PYTHON:-python}" -m revoke_delivery.train --model "$MODEL" --output "$OUTPUT" "$@"
printf '\n'
trap 'status=$?; printf "[launch] end=%s exit_code=%s\n" "$(date -Is)" "$status"' EXIT
"${REVOKE_PYTHON:-python}" -u -m revoke_delivery.train --model "$MODEL" --output "runs/${MODEL}_protected" "$@"
