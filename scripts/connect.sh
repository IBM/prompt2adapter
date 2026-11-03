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
#
# It first brings this checkout up to date with main, by fast forward only, so the page matches the
# server's code. It leaves the checkout alone when it is on another branch or has uncommitted
# changes; P2A_NO_PULL=1 skips the pull.
set -euo pipefail
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    BOLD=$'\e[1m' GREEN=$'\e[32m' YELLOW=$'\e[33m' RED=$'\e[31m' CYAN=$'\e[36m' RESET=$'\e[0m'
else
    BOLD= GREEN= YELLOW= RED= CYAN= RESET=
fi

# Bring this checkout up to date with origin's main. A fast forward only, so nothing of the person's
# is merged or lost; anything else is left alone with a note, and the connection goes ahead.
pull_main() {
    local repo branch before after
    repo="$(cd "$(dirname "$0")/.." && pwd)"
    git -C "$repo" rev-parse --git-dir >/dev/null 2>&1 || return 0
    branch=$(git -C "$repo" symbolic-ref --short -q HEAD || true)
    if [ "$branch" != main ]; then
        echo "${YELLOW}Not pulling: this checkout is on ${branch:-a detached HEAD}, not main.${RESET}" >&2
        return 0
    fi
    if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then
        echo "${YELLOW}Not pulling: this checkout has uncommitted changes.${RESET}" >&2
        return 0
    fi
    if ! git -C "$repo" fetch -q origin main 2>/dev/null; then
        echo "${YELLOW}Not pulling: could not reach origin.${RESET}" >&2
        return 0
    fi
    before=$(git -C "$repo" rev-parse HEAD)
    if ! git -C "$repo" merge -q --ff-only origin/main 2>/dev/null; then
        echo "${YELLOW}Not pulling: main has commits here that origin does not; pull or rebase by hand.${RESET}" >&2
        return 0
    fi
    after=$(git -C "$repo" rev-parse HEAD)
    if [ "$before" != "$after" ]; then
        local n; n=$(git -C "$repo" rev-list --count "$before..$after")
        echo "${GREEN}Pulled main:${RESET} $n new commit$([ "$n" = 1 ] || echo s), now at $(git -C "$repo" log -1 --format='%h %s' | cut -c1-80)."
    fi
}
if [ -z "${P2A_NO_PULL:-}" ] && [ -z "${P2A_PULLED:-}" ]; then
    self_before=$(git hash-object "$0" 2>/dev/null || true)
    pull_main
    # When the pull changed this script, the new one runs instead.
    if [ "$(git hash-object "$0" 2>/dev/null || true)" != "$self_before" ]; then
        P2A_PULLED=1 exec "$0" ${1+"$@"}
    fi
fi

SAVED="$HOME/.config/prompt2adapter/login"
if [ $# -gt 0 ]; then
    LOGIN=$1
    mkdir -p "$(dirname "$SAVED")" && echo "$LOGIN" > "$SAVED"
elif [ -f "$SAVED" ]; then
    LOGIN=$(cat "$SAVED")
else
    sed -n '7,17p' "$0" | sed 's/^# \{0,1\}//'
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
