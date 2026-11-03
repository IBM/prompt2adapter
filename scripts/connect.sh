#!/bin/bash

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# Connect your laptop to the prompt2adapter demo on a cluster's login node, and open the page.
#
#   scripts/connect.sh you@login-node      the first time (scripts/demo.sh prints this command)
#   scripts/connect.sh                     later; the login node is remembered
#
# Keep it running while you use the page; Ctrl-C closes the connection. It needs only ssh access
# to the login node.
set -euo pipefail
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    BOLD=$'\e[1m' GREEN=$'\e[32m' YELLOW=$'\e[33m' RED=$'\e[31m' CYAN=$'\e[36m' RESET=$'\e[0m'
else
    BOLD= GREEN= YELLOW= RED= CYAN= RESET=
fi

SAVED="$HOME/.config/prompt2adapter/login"
if [ $# -gt 0 ]; then
    LOGIN=$1
    mkdir -p "$(dirname "$SAVED")" && echo "$LOGIN" > "$SAVED"
elif [ -f "$SAVED" ]; then
    LOGIN=$(cat "$SAVED")
else
    sed -n '7,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
STATE=.prompt2adapter/serve

# One ssh connection carries everything, so a password or key prompt comes once.
SOCKET="${TMPDIR:-/tmp}/p2a-connect-$$"
ssh -fN -M -S "$SOCKET" -o ControlPersist=no "$LOGIN"
trap 'ssh -S "$SOCKET" -O exit "$LOGIN" 2>/dev/null || true' EXIT
remote() { ssh -S "$SOCKET" "$LOGIN" "$@"; }

if ! info=$(remote "cat $STATE/server 2>/dev/null && cat $STATE/token"); then
    echo "${RED}${BOLD}The demo is not running on $LOGIN.${RESET} Start it there with: ${CYAN}scripts/demo.sh${RESET}" >&2
    exit 1
fi
read -r host port <<< "$(echo "$info" | head -1)"
token=$(echo "$info" | tail -1)
# Compared by short name: the login node may be reached through an alias or a load balanced name.
here=$(remote hostname -s)
if [ "$here" != "${host%%.*}" ]; then
    # The user from the remote side, since LOGIN may be an ssh alias with no user in it.
    echo "${RED}${BOLD}The demo runs on $host, not $here.${RESET} Connect to that node: ${CYAN}scripts/connect.sh $(remote whoami)@$host${RESET}" >&2
    exit 1
fi
ssh -S "$SOCKET" -O forward -L "$port:127.0.0.1:$port" "$LOGIN" >/dev/null
url="http://localhost:$port/?token=$token"
echo "${GREEN}${BOLD}Connected.${RESET} The demo is at ${CYAN}http://localhost:$port${RESET} (opening it now). Ctrl-C to disconnect."
if command -v open >/dev/null; then open "$url"; elif command -v xdg-open >/dev/null; then xdg-open "$url"; else echo "$url"; fi
while ssh -S "$SOCKET" -O check "$LOGIN" 2>/dev/null; do sleep 5; done
