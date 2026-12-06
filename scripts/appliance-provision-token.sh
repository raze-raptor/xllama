#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# appliance-provision-token.sh — give the console's LAN API a bearer token and
# turn the API on, then relaunch the app so the listener reads both files.
# The token goes to LocalState\api-token.txt and to OUT (mode 0600) for the
# gateway's XBOX_API_TOKEN. It never appears on a command line or in output.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/appliance-provision-token.sh [OUT]    # default ~/.config/xllama/api-token
set -euo pipefail
: "${XBOX_IP:?source ~/.config/xllama/xbox-env}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
OUT="${1:-$HOME/.config/xllama/api-token}"

umask 077
mkdir -p "$(dirname "$OUT")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
python3 -c 'import secrets; print(secrets.token_urlsafe(32))' >"$work/api-token.txt"
: >"$work/api.flag"

PFN="$("$DEPLOY" pfn)"
"$DEPLOY" upload-file "$work/api-token.txt" "$PFN" "" "api-token.txt"
"$DEPLOY" upload-file "$work/api.flag" "$PFN" "" "api.flag"
cp "$work/api-token.txt" "$OUT"
"$DEPLOY" restart-app "$PFN" || "$DEPLOY" start-app "$PFN"
echo "Token written to ${OUT}. Check the console log for 'api: token required'."
