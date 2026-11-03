#!/bin/bash

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# The prompt2adapter demo on one machine, with every model local and no SLURM (docs/running.md).
# On an Apple silicon Mac, models run on MLX from ./env_mlx; with an NVIDIA GPU of 80 GB or more,
# they run on vLLM from ./env. The default is vLLM when nvidia-smi finds a GPU and ./env has vLLM,
# else MLX; P2A_ENGINE=mlx or P2A_ENGINE=vllm chooses.
#
#   scripts/local.sh            start the server, or show it if it is running, and open the page
#   scripts/local.sh stop       stop the server and every model and job it started
#   scripts/local.sh restart    stop, then start
#   scripts/local.sh log        follow the server's output (Ctrl-C leaves it running)
#
# The server runs in the background, so it keeps running when this terminal closes. Start the
# teachers from the page. Arguments after start go to the server, for example
# scripts/local.sh start --model google/gemma-4-31B-it.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
STATE=${P2A_SERVE_STATE:-$HOME/.prompt2adapter/serve/local}
LOG="$REPO/logs/serve/local_server.log"
PIDFILE="$STATE/server.pid"
if [ -z "${P2A_ENGINE:-}" ]; then
    if [ -x "$REPO/env/bin/vllm" ] && command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then P2A_ENGINE=vllm; else P2A_ENGINE=mlx; fi
fi
if [ "$P2A_ENGINE" = vllm ]; then ENV="$REPO/env"; BUILD=./build_env.sh; else ENV="$REPO/env_mlx"; BUILD=./build_env_mlx.sh; fi
command=${1:-start}
[ $# -gt 0 ] && shift
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    BOLD=$'\e[1m' GREEN=$'\e[32m' RED=$'\e[31m' CYAN=$'\e[36m' RESET=$'\e[0m'
else
    BOLD= GREEN= RED= CYAN= RESET=
fi

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

url() {
    read -r _ port < "$STATE/server"
    echo "http://localhost:$port/?token=$(cat "$STATE/token")"
}

show() {
    read -r _ port < "$STATE/server"
    echo "${GREEN}${BOLD}The demo is running on this machine ($P2A_ENGINE)${RESET} at ${CYAN}http://localhost:$port${RESET}."
    echo "Stop it with: ${CYAN}scripts/local.sh stop${RESET}; its output: ${CYAN}scripts/local.sh log${RESET}"
    # A Mac opens the page; elsewhere, the line to open (or to forward with ssh -L $port:localhost:$port).
    if command -v open >/dev/null; then open "$(url)"; else echo "Open: $(url)"; fi
}

stop() {
    # The server stops what it started (its model servers, Train and Evaluate jobs) as it exits.
    if running; then
        kill "$(cat "$PIDFILE")" 2>/dev/null || true
        for _ in $(seq 50); do running || break; sleep 0.2; done
        running && kill -9 "$(cat "$PIDFILE")" 2>/dev/null || true
    fi
    # Then anything left, for a server that was killed or crashed: every model server of this checkout,
    # and every local job a run records. Each gets SIGTERM, then SIGKILL after 5 seconds, and this
    # waits until they are gone, so their memory is free when it returns.
    pids=$(pgrep -f "$REPO/env_mlx/bin/python -m prompt2adapter.serve.mlx_server" || true)
    # And the vLLM servers this state directory's records started (the local serve script, then vllm serve).
    # Only where /proc exists (Linux): on macOS the loop's last grep fails, and under set -e that ended
    # stop() before it killed anything, leaving a Compare student or teacher running on a Mac.
    if [ -d /proc ]; then
        pids="$pids $(pgrep -f "vllm serve .*--host 127.0.0.1" -u "$(id -u)" | while read -r p; do grep -qz "P2A_SERVE_STATE=$STATE" /proc/$p/environ 2>/dev/null && echo "$p"; done || true)"
    fi
    for job in "$STATE"/teachers/*/job.json "$STATE"/student/job.json \
               "$REPO"/runs/*/*/train/*/*/*/job.json "$REPO"/runs/*/*/evaluate/*/*.job.json; do
        [ -f "$job" ] || continue
        pid=$(sed -nE 's/.*"job_id": *"local:([0-9]+)".*/\1/p' "$job")
        [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && pids="$pids $pid"
    done
    for pid in $pids; do kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true; done
    for _ in $(seq 25); do
        alive=""
        for pid in $pids; do kill -0 "$pid" 2>/dev/null && alive="$alive $pid"; done
        [ -z "$alive" ] && break
        sleep 0.2
    done
    for pid in $alive; do kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; done
    rm -f "$PIDFILE" "$STATE/server" "$STATE"/teachers/*/job.json "$STATE"/student/job.json
}

case "$command" in
    start)
        if [ ! -x "$ENV/bin/python" ]; then
            echo "${RED}${BOLD}No ${ENV#$REPO/} yet.${RESET} Build it with: ${CYAN}$BUILD${RESET}" >&2
            exit 1
        fi
        if running; then show; exit 0; fi
        mkdir -p "$(dirname "$LOG")" "$STATE"
        rm -f "$STATE/server"
        cd "$REPO"
        nohup "$ENV/bin/python" -m prompt2adapter.serve.app --local --engine "$P2A_ENGINE" --state "$STATE" "$@" > "$LOG" 2>&1 &
        echo $! > "$PIDFILE"
        for _ in $(seq 30); do [ -s "$STATE/server" ] && break; sleep 1; done
        if [ ! -s "$STATE/server" ] || ! running; then
            echo "${RED}${BOLD}The server did not start.${RESET} Its output:" >&2
            tail -20 "$LOG" >&2
            rm -f "$PIDFILE"
            exit 1
        fi
        show
        echo "Start the teachers from the page (Generate and annotate); each takes under a minute to load."
        ;;
    stop)
        stop
        echo "Stopped."
        ;;
    restart)
        stop
        exec "$0" start "$@"
        ;;
    log)
        tail -f "$LOG"
        ;;
    *)
        sed -n '7,19p' "$0" | sed 's/^# \{0,1\}//'
        exit 2
        ;;
esac
