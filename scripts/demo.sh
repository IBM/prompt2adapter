#!/bin/bash
# The prompt2adapter demo on a SLURM cluster's login node. One command, no flags needed:
#
#   scripts/demo.sh            start the demo (or show it, if it is already running)
#   scripts/demo.sh stop       stop the demo and its GPU jobs: teachers, test writers, the student,
#                              and any model job of this demo that no record points to
#   scripts/demo.sh restart    restart the server, keeping the GPU job, to pick up new code
#   scripts/demo.sh restart --gpu   restart the GPU job as well
#   scripts/demo.sh log        watch the server (Ctrl-b d to leave it running)
#   scripts/demo.sh start --no-gpu   the server only; start teachers from the page
#
# Then, on the laptop: scripts/connect.sh
#
# The server runs in a tmux session, so it keeps running after you log out. Its GPU jobs use the
# account, partition, QOS and resources in configs/cluster.yaml (copied from cluster.example.yaml;
# python -m prompt2adapter.serve.cluster shows what a job asks for). Anything after start or
# restart goes to the server: scripts/demo.sh start --model Qwen/Qwen3.8-27B
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SESSION=${P2A_DEMO_SESSION:-p2a-demo}
STATE=${P2A_SERVE_STATE:-$HOME/.prompt2adapter/serve}
command=${1:-start}
[ $# -gt 0 ] && shift

# Colors when writing to a terminal, none when piped or when NO_COLOR is set (no-color.org).
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    BOLD=$'\e[1m' DIM=$'\e[2m' GREEN=$'\e[32m' YELLOW=$'\e[33m' RED=$'\e[31m' CYAN=$'\e[36m' RESET=$'\e[0m'
else
    BOLD= DIM= GREEN= YELLOW= RED= CYAN= RESET=
fi
ok() { echo "${GREEN}${BOLD}$*${RESET}"; }
note() { echo "${YELLOW}$*${RESET}"; }
fail() { echo "${RED}${BOLD}$*${RESET}" >&2; }

running() { tmux has-session -t "$SESSION" 2>/dev/null; }

show() {
    read -r host port < "$STATE/server"
    ok "The demo is running on $host, port $port."
    echo "On your laptop, from a checkout of this repository, run:"
    echo ""
    echo "    ${CYAN}${BOLD}scripts/connect.sh $(whoami)@$host${RESET}"
    echo ""
    echo "${DIM}Stop it with: scripts/demo.sh stop${RESET}"
}

# Stop the server only; the GPU job keeps running, and a new server finds it in the state directory.
stop_server() {
    running && tmux kill-session -t "$SESSION"
    rm -f "$STATE/server"
}

# Stop the server and the GPU job.
stop_all() {
    if running; then
        token=$(cat "$STATE/token")
        read -r _ port < "$STATE/server"
        curl -s -X POST -H "Authorization: Bearer $token" "http://127.0.0.1:$port/api/backend/stop" >/dev/null || true
    fi
    stop_server
    # Every teacher job, the header's and the loop's, has its job.json under teachers/ (one job per
    # model, shared; the test writers too); the Compare step's student job has its own under student/.
    for job in "$STATE"/teachers/*/job.json "$STATE"/student/job.json; do
        [ -f "$job" ] || continue
        scancel "$(sed -E 's/.*"job_id": *"([0-9]+)".*/\1/' "$job")" 2>/dev/null || true
        rm -f "$job"
    done
    # A job no record points to: two starts of one model a moment apart can each queue a job, and the
    # record keeps the second, so the first would hold a GPU unseen until its time limit. Each job the
    # server starts carries its state directory on its submit line, so only this demo's jobs match:
    # not another user's, nor another state directory's, nor training or evaluation jobs, which have
    # other names.
    for id in $(orphans); do
        scancel "$id" 2>/dev/null && note "Cancelled job $id, a model job of this demo that no record pointed to."
    done
}

# This user's model jobs (p2a_serve_vllm) whose submit line names this state directory or one inside it.
orphans() {
    command -v squeue >/dev/null || return 0
    for id in $(squeue -u "$(whoami)" -h -n p2a_serve_vllm -o %i 2>/dev/null); do
        line=$(sacct -j "$id" -X -n -P -o SubmitLine 2>/dev/null | head -1)
        case "$line" in
            *"P2A_SERVE_STATE=$STATE/"*|*"P2A_SERVE_STATE=$STATE "*|*"P2A_SERVE_STATE=$STATE,"*) echo "$id" ;;
        esac
    done
}

if [ "$command" = restart ]; then
    args=()
    gpu=false
    for a in "$@"; do
        if [ "$a" = --gpu ]; then gpu=true; else args+=("$a"); fi
    done
    if [ "$gpu" = true ]; then
        stop_all
        ok "Stopped the demo and its GPU job; starting again."
    else
        stop_server
        ok "Stopped the server; the GPU job keeps running. Starting again."
    fi
    set -- ${args[@]+"${args[@]}"}
    command=start
fi

case "$command" in
    start)
        if [ ! -x "$REPO/env/bin/p2a-serve" ]; then
            fail "No environment yet: run ./build_env.sh first (about 10 minutes)."
            exit 1
        fi
        if running; then show; exit 0; fi
        if ! command -v sbatch >/dev/null; then
            fail "No sbatch here: run this on a SLURM login node, or use scripts/local.sh on one machine."
            exit 1
        fi
        if [ ! -f "$REPO/configs/cluster.yaml" ] && [ -z "${P2A_CLUSTER_CONFIG:-}" ]; then
            note "No configs/cluster.yaml: jobs take the cluster's default account and partition."
            note "Copy configs/cluster.example.yaml to configs/cluster.yaml to set them."
        fi
        rm -f "$STATE/server"
        backend=--start-backend
        args=()
        for a in "$@"; do
            if [ "$a" = --no-gpu ]; then backend=; else args+=("$a"); fi
        done
        # The state directory is passed explicitly: a tmux server already running for this user
        # does not see this shell's environment.
        tmux new-session -d -s "$SESSION" -c "$REPO" -e "P2A_SERVE_STATE=$STATE" \
            "$REPO/env/bin/p2a-serve $backend ${args[*]+${args[*]}}; read -p 'server stopped; Enter to close'"
        for _ in $(seq 30); do [ -s "$STATE/server" ] && break; sleep 1; done
        if [ ! -s "$STATE/server" ]; then
            fail "The server did not start; its output:"
            tmux capture-pane -p -t "$SESSION" >&2
            exit 1
        fi
        show
        note "The model takes a few minutes to load; the page shows when it is ready."
        ;;
    stop)
        stop_all
        ok "Stopped."
        ;;
    log)
        running || { fail "The demo is not running."; exit 1; }
        tmux attach -t "$SESSION"
        ;;
    *)
        sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
        exit 2
        ;;
esac
