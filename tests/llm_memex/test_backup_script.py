"""The proposed daily backup script (scripts/backup-agents.sh), run for real
against a scratch HOME with tiny synthetic sources.

Covers llm-A-B10 (Codex archived_sessions), llm-A-B11 (agy), llm-A-B15
(lock, per-step timing, status file) and llm-A-B14 through the script.
"""
import fcntl
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "backup-agents.sh"
DB_NAMES = ("claude_code", "claude_code_full", "codex", "codex_full",
            "claude_code_history", "copilot", "agy")

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("flock") is None,
    reason="needs bash and flock",
)


def _jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def _codex_thread(tid, ts):
    def rec(rtype, payload, n):
        return {"timestamp": ts, "type": rtype, "payload": payload, "ordinal": n}
    return [
        rec("session_meta", {"id": tid, "timestamp": ts, "cwd": "/w",
                             "cli_version": "0.1", "source": "cli"}, 0),
        rec("response_item", {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": f"synthetic prompt {tid}"}]}, 1),
        rec("response_item", {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "synthetic answer"}]}, 2),
    ]


def _make_sources(home):
    """One tiny synthetic source per step. Returns nothing."""
    session = [
        {"type": "user", "uuid": "u1", "parentUuid": None, "sessionId": "sess-1",
         "timestamp": "2026-02-18T10:00:00Z", "userType": "external",
         "isSidechain": False, "message": {"role": "user", "content": "hello"}},
        {"type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": "sess-1",
         "timestamp": "2026-02-18T10:00:01Z", "userType": "external",
         "isSidechain": False, "message": {"role": "assistant", "model": "m",
                                           "content": [{"type": "text", "text": "hi"}]}},
    ]
    _jsonl(home / ".claude" / "projects" / "-w-proj" / "sess-1.jsonl", session)
    _jsonl(home / ".claude" / "history.jsonl", [{
        "display": "a synthetic prompt", "pastedContents": {},
        "timestamp": 1762024328263, "project": "/w", "sessionId": "hist-1"}])
    codex = home / ".codex"
    _jsonl(codex / "sessions" / "2026" / "07" / "01"
           / "rollout-2026-07-01T10-00-00-th-live.jsonl",
           _codex_thread("th-live", "2026-07-01T10:00:00Z"))
    # Archived before any backup saw it: only under archived_sessions.
    _jsonl(codex / "archived_sessions" / "rollout-2026-06-01T10-00-00-th-arch.jsonl",
           _codex_thread("th-arch", "2026-06-01T10:00:00Z"))
    (codex / "log").mkdir()
    (codex / "log" / "noise.jsonl").write_text('{"not": "a rollout"}\n')
    copilot = (home / ".config" / "Code" / "User" / "workspaceStorage" / "h1"
               / "chatSessions")
    copilot.mkdir(parents=True)
    (copilot / "s1.json").write_text(json.dumps({
        "version": 3, "sessionId": "s1", "creationDate": 1751385600000,
        "lastMessageDate": 1751385660000, "requests": [{
            "requestId": "r1", "responseId": "p1", "timestamp": 1751385600000,
            "message": {"text": "hello copilot"}, "response": [{"value": "hi"}]}],
    }))
    logs = (home / ".gemini" / "antigravity-cli" / "brain" / "uuid-agy-1"
            / ".system_generated" / "logs")
    _jsonl(logs / "transcript_full.jsonl", [
        {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT",
         "status": "DONE", "created_at": "2026-11-25T13:44:55Z",
         "content": "a synthetic agy prompt"},
        {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE",
         "status": "DONE", "created_at": "2026-11-25T13:44:57Z",
         "model": "m", "content": "a synthetic agy answer"},
    ])


def _write_config(home):
    memex = home / ".memex"
    memex.mkdir(parents=True, exist_ok=True)
    lines = ["databases:"]
    for name in DB_NAMES:
        lines += [f"  {name}:", f"    path: {memex / name}"]
    (memex / "config.yaml").write_text("\n".join(lines) + "\n")


def _wrapper(tmp_path, fail_format=None, hang_format=None):
    """An llm-memex executable that runs this checkout's code. It exits 3
    for an import with *fail_format*, and hangs on one with *hang_format*."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    exe = bin_dir / f"llm-memex-{fail_format or ''}-{hang_format or ''}"
    fail = ""
    if fail_format:
        fail = (f'case " $* " in *" --format {fail_format} "*) '
                f'echo "synthetic failure" >&2; exit 3;; esac\n')
    if hang_format:
        fail += (f'case " $* " in *" --format {hang_format} "*) '
                 f'exec sleep 60;; esac\n')
    exe.write_text(
        "#!/bin/sh\n" + fail
        + f'PYTHONPATH="{REPO}" exec "{sys.executable}" -m llm_memex "$@"\n'
    )
    exe.chmod(0o755)
    return exe


@pytest.fixture
def scratch(tmp_path, _isolated_home):
    home = _isolated_home
    _make_sources(home)
    _write_config(home)
    return home


def _run(home, llm_memex, **env_extra):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "MEMEX_CONFIG": str(home / ".memex" / "config.yaml"),
        "LLM_MEMEX": str(llm_memex),
        "BACKUP_NOTIFY": "0",
        "TMPDIR": str(home),
        **env_extra,
    }
    return subprocess.run(["bash", str(SCRIPT)], cwd=home, env=env,
                          capture_output=True, text=True, timeout=600)


def _ids(home, name):
    db = home / ".memex" / name / "conversations.db"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        return {r[0] for r in conn.execute("SELECT id FROM conversations")}


def test_full_run_imports_every_source_and_writes_status(scratch, tmp_path):
    home = scratch
    result = _run(home, _wrapper(tmp_path))
    log = (home / ".memex" / "backup-agents.log").read_text()
    assert result.returncode == 0, log[-3000:]
    assert result.stdout == "" and result.stderr == ""  # cron mails nothing

    assert _ids(home, "claude_code") == {"sess-1"}
    assert _ids(home, "claude_code_full") == {"sess-1"}
    assert _ids(home, "codex") == {"th-live", "th-arch"}
    assert _ids(home, "codex_full") == {"th-live", "th-arch"}
    assert _ids(home, "claude_code_history") == {"history:hist-1"}
    assert _ids(home, "copilot") == {"s1"}
    assert _ids(home, "agy") == {"uuid-agy-1"}

    status = json.loads((home / ".memex" / "backup-status.json").read_text())
    assert status["status"] == "ok"
    assert status["started_at"].endswith("Z") and status["finished_at"].endswith("Z")
    assert isinstance(status["duration_s"], int)
    names = [s["name"] for s in status["steps"]]
    assert names == [
        "claude_code", "claude_code_full", "codex", "codex_full",
        "claude_code_history", "copilot", "agy",
    ]
    for step in status["steps"]:
        assert step["status"] == "ok"
        assert isinstance(step["seconds"], int)
        assert step["max_rss_kb"] is None or step["max_rss_kb"] > 0
    for name in names:
        assert f"-- {name}: start @ " in log
        assert f"-- {name}: ok in " in log
    assert not list(home.glob("llm-memex-backup.*"))  # temp dir removed

    # A second run changes nothing, reads no session file and succeeds.
    first_finished = status["finished_at"]
    result = _run(home, _wrapper(tmp_path),
                  BACKUP_STEPS="claude_code claude_code_full codex codex_full agy")
    assert result.returncode == 0
    log = (home / ".memex" / "backup-agents.log").read_text()
    assert log.count("===== backup run @ ") == 2
    second = log.split("===== backup run @ ")[2]
    assert second.count("Imported 0 conversation(s) (1 unchanged)") == 3
    assert second.count("Imported 0 conversation(s) (2 unchanged)") == 2
    assert second.count("1 unchanged source(s) skipped without parsing") == 3
    assert second.count("2 unchanged source(s) skipped without parsing") == 2
    status = json.loads((home / ".memex" / "backup-status.json").read_text())
    assert status["finished_at"] >= first_finished
    assert [s["name"] for s in status["steps"]] == [
        "claude_code", "claude_code_full", "codex", "codex_full", "agy"]


def _notify_spy(tmp_path):
    """A notify-send that records its arguments. Returns (PATH, record file)."""
    bin_dir = tmp_path / "notify-bin"
    bin_dir.mkdir(exist_ok=True)
    record = tmp_path / "notifications.txt"
    spy = bin_dir / "notify-send"
    spy.write_text(f'#!/bin/sh\nprintf "%s|" "$@" >> "{record}"\necho >> "{record}"\n')
    spy.chmod(0o755)
    return f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}", record


def _hold_lock_and_run(home, tmp_path, age, **env_extra):
    """Run the script while another 'run' (script pid 4242) that started
    *age* seconds ago holds the lock; *age* None leaves its start unknown.
    Returns (result, lock file text afterwards)."""
    import time
    lock = home / ".memex" / "backup-agents.lock"
    with open(lock, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held.write(f"{int(time.time()) - age} 4242\n" if age is not None else "")
        held.flush()
        result = _run(home, _wrapper(tmp_path), **env_extra)
        return result, lock.read_text()


def test_a_held_lock_skips_the_run(scratch, tmp_path):
    home = scratch
    path, notes = _notify_spy(tmp_path)
    for age in (None, 3600):  # holder start unknown, or one hour ago
        result, lock_text = _hold_lock_and_run(home, tmp_path, age,
                                               PATH=path, BACKUP_NOTIFY="1")
        assert result.returncode == 0
        if age is not None:  # the waiting run left the holder's record alone
            assert lock_text.endswith(" 4242\n")
    log = (home / ".memex" / "backup-agents.log").read_text()
    assert log.count("another run holds") == 2
    assert "backup run @" not in log and "ERROR" not in log
    assert not notes.exists()
    assert not (home / ".memex" / "backup-status.json").exists()
    assert not (home / ".memex" / "codex").exists()


def test_a_lock_held_too_long_raises_an_alert(scratch, tmp_path):
    """An import that outlives its script keeps the lock. Skipping quietly
    every day after that would hide a stopped backup (review llm-A-R4)."""
    home = scratch
    path, notes = _notify_spy(tmp_path)
    result, lock_text = _hold_lock_and_run(home, tmp_path, 13 * 3600,
                                           PATH=path, BACKUP_NOTIFY="1")
    assert result.returncode == 1
    assert result.stdout == "" and result.stderr == ""
    log = (home / ".memex" / "backup-agents.log").read_text()
    assert "ERROR: backup skipped" in log and "it may be hung" in log
    assert "script pid 4242" in log
    assert "backup run @" not in log
    assert notes.read_text().count("llm-memex agent backup stuck") == 1
    assert lock_text.endswith(" 4242\n")
    assert not (home / ".memex" / "codex").exists()
    # The threshold is configurable; below it the skip stays quiet.
    result, _ = _hold_lock_and_run(home, tmp_path, 13 * 3600, PATH=path,
                                   BACKUP_NOTIFY="1", BACKUP_HUNG_HOURS="24")
    assert result.returncode == 0
    assert notes.read_text().count("llm-memex agent backup stuck") == 1


def test_a_run_records_its_start_in_the_lock(scratch, tmp_path):
    import time
    home = scratch
    before = int(time.time())
    result = _run(home, _wrapper(tmp_path), BACKUP_STEPS="agy")
    assert result.returncode == 0
    started, pid = (home / ".memex" / "backup-agents.lock").read_text().split()
    assert before <= int(started) <= int(time.time()) and pid.isdigit()


def test_a_failed_step_does_not_stop_the_others_or_claim_success(scratch, tmp_path):
    home = scratch
    result = _run(home, _wrapper(tmp_path, fail_format="codex"))
    assert result.returncode == 1
    log = (home / ".memex" / "backup-agents.log").read_text()
    assert "-- codex: FAILED with exit 3" in log
    assert "-- agy: ok in " in log  # later steps still ran
    assert _ids(home, "agy") == {"uuid-agy-1"}
    assert "ERROR: backup failed with exit 1" in log
    assert not (home / ".memex" / "backup-status.json").exists()


def test_missing_optional_sources_are_skipped(scratch, tmp_path):
    home = scratch
    shutil.rmtree(home / ".gemini")
    shutil.rmtree(home / ".config")
    shutil.rmtree(home / ".codex" / "archived_sessions")
    result = _run(home, _wrapper(tmp_path), BACKUP_STEPS="codex copilot agy")
    assert result.returncode == 0
    status = json.loads((home / ".memex" / "backup-status.json").read_text())
    assert [(s["name"], s["status"]) for s in status["steps"]] == [
        ("codex", "ok"), ("copilot", "skipped"), ("agy", "skipped")]


def test_an_unconfigured_database_name_fails_loudly(scratch, tmp_path):
    """Under cron with a broken config the old script wrote into
    $HOME/<name>/; now the step fails and no stray database appears."""
    home = scratch
    (home / ".memex" / "config.yaml").write_text("databases: {}\n")
    result = _run(home, _wrapper(tmp_path), BACKUP_STEPS="agy")
    assert result.returncode == 1
    log = (home / ".memex" / "backup-agents.log").read_text()
    assert "unknown database 'agy'" in log
    assert not (home / "agy").exists()


def test_a_killed_run_leaves_a_trace_and_no_status(scratch, tmp_path):
    """The 12-16 run was killed at shutdown mid-import and left no line
    saying so. A shutdown signals the whole process group."""
    import signal
    import time
    home = scratch
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home),
        "MEMEX_CONFIG": str(home / ".memex" / "config.yaml"),
        "LLM_MEMEX": str(_wrapper(tmp_path, hang_format="agy")),
        "BACKUP_NOTIFY": "0", "BACKUP_STEPS": "agy", "TMPDIR": str(home),
    }
    proc = subprocess.Popen(["bash", str(SCRIPT)], cwd=home, env=env,
                            start_new_session=True)
    log = home / ".memex" / "backup-agents.log"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if log.exists() and "-- agy: start @ " in log.read_text():
            break
        time.sleep(0.2)
    time.sleep(0.5)
    os.killpg(proc.pid, signal.SIGTERM)
    assert proc.wait(timeout=60) == 143
    text = log.read_text()
    assert "interrupted by SIGTERM" in text and "during agy" in text
    assert "ERROR: backup failed with exit 143" in text
    assert not (home / ".memex" / "backup-status.json").exists()
