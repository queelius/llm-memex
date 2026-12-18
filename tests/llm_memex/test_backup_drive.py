"""scripts/backup-drive.py against a local directory as the rclone remote."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "backup-drive.py"
pytestmark = pytest.mark.skipif(
    not all(shutil.which(t) for t in ("zstd", "gpg", "rclone", "sha256sum")), reason="needs zstd, gpg, rclone")


@pytest.fixture
def box(tmp_path):
    home = tmp_path / ".memex"
    lines = ["databases:"]
    for name, mode in (("alpha", "wal"), ("beta", "delete")):
        (home / name).mkdir(parents=True)
        conn = sqlite3.connect(home / name / "conversations.db")
        conn.execute(f"PRAGMA journal_mode={mode}")
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.executemany("INSERT INTO t VALUES (?)", [(f"SECRET-{name}-{i}",) for i in range(500)])
        conn.commit()
        conn.close()
        lines += [f"  {name}:", f"    path: {home / name}"]
    (home / "config.yaml").write_text("\n".join(lines) + "\n")
    passfile = tmp_path / "pass"
    passfile.write_text("correct horse battery staple\n")
    passfile.chmod(0o600)
    gnupg = tmp_path / "gnupg"
    gnupg.mkdir(mode=0o700)
    remote = tmp_path / "remote"
    remote.mkdir()
    env = {**os.environ, "HOME": str(tmp_path), "MEMEX_HOME": str(home), "GNUPGHOME": str(gnupg),
           "MEMEX_CONFIG": str(home / "config.yaml"), "DRIVE_BACKUP_REMOTE": str(remote),
           "DRIVE_BACKUP_PASSFILE": str(passfile), "BACKUP_NOTIFY": "0", "DRIVE_BACKUP_LOCK_WAIT": "0"}
    for key in ("BACKUP_LOCK", "DRIVE_BACKUP_KEEP", "DRIVE_BACKUP_STAGING"):
        env.pop(key, None)
    return tmp_path, home, remote, passfile, env


def go(env, **extra):
    return subprocess.run([sys.executable, str(SCRIPT)], env={**env, **extra}, capture_output=True, text=True, timeout=120)


def sets(remote):
    return sorted(p.name for p in remote.iterdir())


def test_round_trip_is_encrypted_and_restorable(box):
    tmp, home, remote, passfile, env = box
    writer = sqlite3.connect(home / "alpha" / "conversations.db")  # rows still in the WAL
    writer.execute("INSERT INTO t VALUES ('in-the-wal')")
    writer.commit()
    done = go(env)
    writer.close()
    assert done.returncode == 0, done.stdout + done.stderr
    (name,) = sets(remote)
    folder = remote / name
    assert sorted(p.name for p in folder.iterdir()) == [
        "RESTORE.txt", "alpha.db.zst.gpg", "beta.db.zst.gpg", "manifest.json"]
    assert b"SECRET" not in (folder / "alpha.db.zst.gpg").read_bytes()
    out = tmp / "restored.db"
    subprocess.run(
        f"gpg --batch --quiet --pinentry-mode loopback --passphrase-file '{passfile}' -d "
        f"'{folder / 'alpha.db.zst.gpg'}' | zstd -q -d -o '{out}'", shell=True, check=True, env=env)
    conn = sqlite3.connect(out)
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 501
    conn.close()
    assert json.loads((home / "drive-backup-status.json").read_text())["status"] == "ok"
    assert not list((home / "drive-staging").iterdir())


def test_keeps_the_newest_three_and_leaves_other_folders(box):
    _, _, remote, _, env = box
    for old in ("20260101T000000Z", "20260115T000000Z", "20260201T000000Z", "20260210T000000Z.partial", "mine"):
        (remote / old).mkdir()
        (remote / old / "f").write_text("x")
    assert go(env).returncode == 0
    names = sets(remote)
    assert "mine" in names and len(names) == 4
    assert {"20260115T000000Z", "20260201T000000Z"} < set(names)


def test_failure_prunes_nothing(box):
    _, home, remote, _, env = box
    for old in ("20260101T000000Z", "20260115T000000Z", "20260201T000000Z", "20260215T000000Z"):
        (remote / old).mkdir()
        (remote / old / "f").write_text("x")
    (home / "beta" / "conversations.db").unlink()
    done = go(env)
    assert done.returncode == 1 and "beta" in done.stdout
    assert len(sets(remote)) == 4
    assert not (home / "drive-backup-status.json").exists()


def test_refuses_a_readable_or_missing_passphrase_file(box):
    _, _, remote, passfile, env = box
    passfile.chmod(0o644)
    assert "chmod 600" in go(env).stdout
    passfile.unlink()
    assert "no passphrase file" in go(env).stdout
    assert sets(remote) == []


@pytest.mark.parametrize("text", ["", "\n", "short\n", "\nthe real passphrase on line two\n",
                                  "a long enough first line\nand another line\n"])
def test_refuses_a_passphrase_gpg_would_not_use_as_written(box, text):
    _, _, remote, passfile, env = box
    passfile.write_text(text)
    done = go(env)
    assert done.returncode == 1 and "one line of at least 16" in done.stdout
    assert sets(remote) == []


def test_waits_for_the_agent_backup_lock(box):
    import fcntl
    _, home, remote, _, env = box
    with open(home / "backup-agents.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        done = go(env)
    assert done.returncode == 1 and "still holds" in done.stdout
    assert sets(remote) == []
