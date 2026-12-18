#!/usr/bin/env bash
# Daily backup of coding-agent transcripts into llm-memex.
#
# PROPOSED replacement for ~/.memex/backup-claude-code.sh. It is not
# installed: the cron entry still runs the old script. Installing it is a
# live step for Alex (see "Installing" below).
#
# Why this exists: Claude Code prunes old session files under
# ~/.claude/projects and cleans ~/.claude/paste-cache; Codex moves threads
# to ~/.codex/archived_sessions; Antigravity keeps transcripts only in its
# own tree. These idempotent imports copy every session into local SQLite
# databases so nothing is lost. A source file whose path, size and mtime
# match what the last import recorded is skipped without being read
# ("N unchanged source(s) skipped without parsing" in the log), and an
# import holds one conversation in memory at a time. A whole re-import
# after an IMPORTER_REVISION bump still reads everything and can take an
# hour.
#
# Steps (database names come from ~/.memex/config.yaml; a name missing
# there is an error, never a new database under the current directory):
#   claude_code          ~/.claude/projects, conversation only
#   claude_code_full     ~/.claude/projects, full fidelity (tool calls, subagents)
#   codex                ~/.codex (its sessions and archived_sessions), conversation only
#   codex_full           the same, full fidelity
#   claude_code_history  ~/.claude/history.jsonl, the user's prompts only
#   copilot              ~/.config/Code/User, VS Code Copilot Chat
#   agy                  ~/.gemini/antigravity-cli, Antigravity CLI transcripts
#
# Compared with backup-claude-code.sh this adds the agy step and Codex's
# archived_sessions root (threads archived before a backup saw them were
# never imported), and:
#   - one run at a time: flock on $BACKUP_LOCK, which records when the
#     holding run started. A second run logs a line and exits 0, unless
#     the holder started more than BACKUP_HUNG_HOURS (12) ago: then it is
#     probably hung (an orphaned import keeps the lock after its script
#     dies), so the second run logs an ERROR, raises the desktop
#     notification and exits 1, every day until the holder is gone;
#   - every import runs under nice and ionice, and logs its UTC start,
#     duration, exit status and peak RSS (from GNU time, when installed);
#   - a failing step no longer stops the later ones; the run then exits 1
#     and raises a desktop notification (BACKUP_NOTIFY=0 turns that off);
#   - SIGINT/SIGTERM (a shutdown) are logged with the step they interrupted;
#   - on success only, $BACKUP_STATUS (~/.memex/backup-status.json) is
#     rewritten atomically: per-step seconds and peak RSS, UTC times, the
#     llm-memex version. A freshness check reads it; a failed or killed
#     run leaves the previous one in place.
#
# Environment (all optional):
#   LLM_MEMEX       llm-memex executable   (~/.venvs/memex/bin/llm-memex)
#   MEMEX_HOME      state directory        (~/.memex)
#   CLAUDE_HOME     Claude Code home       (~/.claude)
#   CODEX_HOME      Codex home             (~/.codex; Codex reads the same variable)
#   COPILOT_SRC     VS Code user dir       (~/.config/Code/User)
#   AGY_HOME        Antigravity CLI home   (~/.gemini/antigravity-cli)
#   BACKUP_STEPS    space-separated subset of the steps above (default: all)
#   BACKUP_LOG, BACKUP_STATUS, BACKUP_LOCK   file locations under MEMEX_HOME
#   BACKUP_NOTIFY   0 disables the failure and hung-run notifications
#   BACKUP_HUNG_HOURS  age in hours past which a lock holder counts as hung (12)
#   BACKUP_NICE     0 runs imports at normal CPU and I/O priority
#
# Installing (Wave 3, Alex): merge the llm-memex branch into the live tree
# first (this script relies on its --db checks and skip-before-parse),
# run `llm-memex migrate --db <name>` by hand for each database, then run
# this script once by hand against a scratch HOME as the R4 backup guard
# (set HOME, MEMEX_CONFIG and TMPDIR to the scratch tree, as
# tests/llm_memex/test_backup_script.py does; with no overrides it writes
# the live ~/.memex databases), then point the cron entry (`crontab -l`)
# at it. The first run after the upgrade reads every source once to record
# fingerprints; later runs skip unchanged files.
#
# llm-memex comes from the dedicated ~/.venvs/memex env, not the shared
# ~/venv: rebuilding ~/venv on 2026-07-10 silently broke the old job for 98
# days.
set -uo pipefail

LLM_MEMEX="${LLM_MEMEX:-$HOME/.venvs/memex/bin/llm-memex}"
MEMEX_HOME="${MEMEX_HOME:-$HOME/.memex}"
CLAUDE_HOME="${CLAUDE_HOME:-$HOME/.claude}"
CODEX_HOME="${CODEX_HOME:-$HOME/.codex}"
COPILOT_SRC="${COPILOT_SRC:-$HOME/.config/Code/User}"
AGY_HOME="${AGY_HOME:-$HOME/.gemini/antigravity-cli}"
LOG="${BACKUP_LOG:-$MEMEX_HOME/backup-agents.log}"
STATUS="${BACKUP_STATUS:-$MEMEX_HOME/backup-status.json}"
LOCK="${BACKUP_LOCK:-$MEMEX_HOME/backup-agents.lock}"
ALL_STEPS="claude_code claude_code_full codex codex_full claude_code_history copilot agy"
STEPS="${BACKUP_STEPS:-$ALL_STEPS}"

mkdir -p "$MEMEX_HOME"
exec >>"$LOG" 2>&1

ts() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }

notify() {  # notify SUMMARY BODY: a desktop alert, unless BACKUP_NOTIFY=0
  [[ "${BACKUP_NOTIFY:-1}" == "0" ]] && return 0
  # cron has no session env; reach the user's desktop bus explicitly.
  DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus" \
    notify-send --urgency=critical "$1" "$2" 2>/dev/null || true
}

# One run at a time. A run still going when the next one starts (a slow
# full re-import) must not be joined by a second writer. Every import
# inherits the lock, so an import that outlives its script keeps it; the
# holder's start time (first word of the lock file) tells a slow run from
# a hung one. Open for append: a waiting run must not clobber that record.
HUNG_HOURS="${BACKUP_HUNG_HOURS:-12}"
[[ $HUNG_HOURS =~ ^(0|[1-9][0-9]{0,5})$ ]] || HUNG_HOURS=12
exec 9>>"$LOCK"
if ! flock -n 9; then
  held_since="" holder_pid=""
  read -r held_since holder_pid _ <"$LOCK" 2>/dev/null || true
  [[ $holder_pid =~ ^[0-9]+$ ]] || holder_pid="?"
  if [[ $held_since =~ ^[1-9][0-9]{0,11}$ ]] \
      && (( $(date +%s) - held_since >= HUNG_HOURS * 3600 )); then
    echo "ERROR: backup skipped @ $(ts): the run holding $LOCK" \
      "(script pid $holder_pid) started $(date -u -d "@$held_since" '+%Y-%m-%dT%H:%M:%SZ')," \
      "over ${HUNG_HOURS}h ago; it may be hung"
    notify "llm-memex agent backup stuck" \
      "a run has held the lock for over ${HUNG_HOURS}h; see $LOG"
    exit 1
  fi
  echo "===== backup skipped @ $(ts): another run holds $LOCK ====="
  exit 0
fi
printf '%s %s\n' "$(date +%s)" "$$" >"$LOCK"

CURRENT_STEP="(setup)"
FAILED=0
STEP_RECORDS=()
WORK="$(mktemp -d "${TMPDIR:-/tmp}/llm-memex-backup.XXXXXX")"

notify_failure() {
  local status=$?
  rm -rf "$WORK"
  [[ $status -eq 0 ]] && return
  echo "ERROR: backup failed with exit $status @ $(ts) (last step: $CURRENT_STEP)"
  notify "llm-memex agent backup failed" "exit $status; see $LOG"
}
trap notify_failure EXIT
trap 'echo "ERROR: interrupted by SIGTERM @ $(ts) during $CURRENT_STEP"; exit 143' TERM
trap 'echo "ERROR: interrupted by SIGINT @ $(ts) during $CURRENT_STEP"; exit 130' INT

NICE=()
if [[ "${BACKUP_NICE:-1}" != "0" ]]; then
  NICE=(nice -n 10)
  command -v ionice >/dev/null 2>&1 && NICE+=(ionice -c 2 -n 7)
fi

# Peak RSS needs GNU time (-f/-o); without it the field is null.
TIME_BIN=""
if [[ -x /usr/bin/time ]] && /usr/bin/time -f '%M' -o /dev/null true 2>/dev/null; then
  TIME_BIN=/usr/bin/time
fi

wanted() { [[ " $STEPS " == *" $1 "* ]]; }

# record NAME DB STATUS SECONDS RSS: one JSON object per import. Every
# value is generated here (step and database names are fixed words), so
# no escaping is needed.
record() {
  local rss=$5
  [[ $rss =~ ^[0-9]+$ ]] || rss=null
  STEP_RECORDS+=("{\"name\":\"$1\",\"db\":\"$2\",\"status\":\"$3\",\"seconds\":$4,\"max_rss_kb\":$rss}")
}

# run_import NAME DB IMPORT-ARGS...: one `llm-memex import`, timed.
run_import() {
  local name=$1 db=$2
  shift 2
  CURRENT_STEP=$name
  local start rc rss="" secs
  start=$(date +%s)
  echo "-- $name: start @ $(ts) --"
  if [[ -n $TIME_BIN ]]; then
    "$TIME_BIN" -f '%M' -o "$WORK/rss" "${NICE[@]}" "$LLM_MEMEX" import "$@" --db "$db"
    rc=$?
    rss=$(tail -n 1 "$WORK/rss" 2>/dev/null || true)
  else
    "${NICE[@]}" "$LLM_MEMEX" import "$@" --db "$db"
    rc=$?
  fi
  secs=$(( $(date +%s) - start ))
  if [[ $rc -eq 0 ]]; then
    echo "-- $name: ok in ${secs}s (peak RSS ${rss:-?} kB) --"
    record "$name" "$db" ok "$secs" "$rss"
  else
    echo "-- $name: FAILED with exit $rc after ${secs}s --"
    record "$name" "$db" failed "$secs" "$rss"
    FAILED=1
  fi
}

skip() {  # skip NAME REASON
  echo "-- $1: skipped ($2) --"
  record "$1" "-" skipped 0 ""
}

RUN_START=$(date +%s)
STARTED_AT=$(ts)
echo "===== backup run @ $STARTED_AT ====="
if [[ ! -x "$LLM_MEMEX" ]]; then
  echo "ERROR: llm-memex not found: $LLM_MEMEX"
  exit 1
fi
VERSION=$("$LLM_MEMEX" --version 2>/dev/null | awk '{print $2}')
[[ $VERSION =~ ^[0-9A-Za-z.+-]+$ ]] || VERSION=unknown

PROJECTS="$CLAUDE_HOME/projects"
for step in claude_code claude_code_full; do
  wanted "$step" || continue
  if [[ -d "$PROJECTS" ]]; then
    run_import "$step" "$step" "$PROJECTS" --recursive --format "$step"
  else
    # The main source: its absence is an error, as in the old script.
    echo "ERROR: source not found: $PROJECTS"
    record "$step" "$step" failed 0 ""
    FAILED=1
  fi
done

for step in codex codex_full; do
  wanted "$step" || continue
  # One import of the Codex home reads exactly its sessions and
  # archived_sessions trees (a thread archived before a backup saw it
  # exists only under archived_sessions) and assembles a thread split
  # across them whole.
  if [[ -d "$CODEX_HOME/sessions" || -d "$CODEX_HOME/archived_sessions" ]]; then
    run_import "$step" "$step" "$CODEX_HOME" --format "$step"
  else
    skip "$step" "no $CODEX_HOME/sessions or archived_sessions"
  fi
done

if wanted claude_code_history; then
  if [[ -f "$CLAUDE_HOME/history.jsonl" ]]; then
    run_import claude_code_history claude_code_history \
      "$CLAUDE_HOME/history.jsonl" --format claude_code_history
  else
    skip claude_code_history "no $CLAUDE_HOME/history.jsonl"
  fi
fi

if wanted copilot; then
  if [[ -d "$COPILOT_SRC" ]]; then
    run_import copilot copilot "$COPILOT_SRC" --format copilot_chat
  else
    skip copilot "no $COPILOT_SRC"
  fi
fi

if wanted agy; then
  if [[ -d "$AGY_HOME" ]]; then
    run_import agy agy "$AGY_HOME" --format agy
  else
    skip agy "no $AGY_HOME"
  fi
fi

CURRENT_STEP="(done)"
DURATION=$(( $(date +%s) - RUN_START ))
if [[ $FAILED -ne 0 ]]; then
  echo "===== finished with failures @ $(ts) after ${DURATION}s ====="
  exit 1
fi

steps_json=$(IFS=,; echo "${STEP_RECORDS[*]}")
tmp_status="$STATUS.tmp.$$"
printf '{"status":"ok","script":"backup-agents","llm_memex_version":"%s","started_at":"%s","finished_at":"%s","duration_s":%d,"steps":[%s]}\n' \
  "$VERSION" "$STARTED_AT" "$(ts)" "$DURATION" "$steps_json" > "$tmp_status" \
  && mv -f "$tmp_status" "$STATUS"
echo "===== done @ $(ts) after ${DURATION}s ====="
