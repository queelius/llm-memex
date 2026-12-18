#!/usr/bin/env python3
"""Copy the llm-memex databases off this machine: compressed, encrypted, rolling.

Each run makes one complete set, <remote>/<UTC stamp>/, holding
<name>.db.zst.gpg for every database in ~/.memex/config.yaml, a
manifest.json (sizes and SHA-256) and RESTORE.txt. The newest
DRIVE_BACKUP_KEEP (3) complete sets are kept.

Per database: take SQLite's write lock with an empty WAL, so the file cannot
change; stream it through zstd and gpg (AES-256, passphrase file) to a local
staging file; release the lock; decrypt the staging file and compare its
SHA-256 with the source; upload it; compare the uploaded checksum; delete the
staging file. No uncompressed copy is ever written.

A set uploads under <stamp>.partial and gets its final name only when every
file is verified. Old sets are pruned after that, so a failed run never costs
a good copy. Deletions on Google Drive go to its trash.

The passphrase file is the only key. Keep a copy of it off this machine.

Environment: MEMEX_HOME (~/.memex), MEMEX_CONFIG, DRIVE_BACKUP_REMOTE
(gdrive:Backups/llm-memex), DRIVE_BACKUP_KEEP (3), DRIVE_BACKUP_PASSFILE
(~/.config/memex/drive-backup.pass), DRIVE_BACKUP_STAGING
(MEMEX_HOME/drive-staging), DRIVE_BACKUP_LOCK_WAIT seconds (14400),
BACKUP_LOCK, BACKUP_NOTIFY=0 to silence the failure alert.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

SET_NAME = re.compile(r"^\d{8}T\d{6}Z$")
PARTIAL_NAME = re.compile(r"^\d{8}T\d{6}Z\.partial$")
MIN_PASSPHRASE = 16
DB_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
GPG = ["gpg", "--batch", "--yes", "--quiet", "--no-symkey-cache", "--pinentry-mode", "loopback"]

RESTORE = """\
Restore one database (asks for the passphrase):
  gpg -d NAME.db.zst.gpg | zstd -d -o conversations.db
Then compare `sha256sum conversations.db` with manifest.json and put the file
at ~/.memex/NAME/conversations.db while no llm-memex process is running.
"""


class BackupError(Exception):
    pass


def env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default).expanduser()


def log(message: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {message}", flush=True)


def databases(config: Path) -> dict[str, Path]:
    entries = (yaml.safe_load(config.read_text()) or {}).get("databases") or {}
    found = {}
    for name, entry in entries.items():
        if not DB_NAME.match(str(name)):
            raise BackupError(f"unusable database name in {config}")
        path = Path(entry["path"] if isinstance(entry, dict) else entry).expanduser()
        path = path if path.suffix == ".db" else path / "conversations.db"
        if not path.is_file():
            raise BackupError(f"database {name} is missing: {path}")
        found[str(name)] = path
    if not found:
        raise BackupError(f"no databases in {config}")
    return found


@contextlib.contextmanager
def agent_backup_lock(path: Path, wait: float):
    """The lock scripts/backup-agents.sh takes, so no import runs meanwhile."""
    with open(path, "a") as handle:
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise BackupError(f"another backup still holds {path}") from None
                time.sleep(min(10, max(0.1, wait / 10)))
        path.write_text(f"{int(time.time())} {os.getpid()}\n")
        yield


@contextlib.contextmanager
def frozen(db: Path, attempts: int = 30, pause: float = 2.0):
    """Hold the write lock with an empty WAL: the main file is then complete
    and cannot change. Never open() the file in this process while it is held:
    closing any descriptor of it would drop SQLite's POSIX locks."""
    wal = Path(f"{db}-wal")
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=rw", uri=True, timeout=60, isolation_level=None)
    try:
        for _ in range(attempts):
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            conn.execute("BEGIN IMMEDIATE")
            if not wal.exists() or wal.stat().st_size == 0:
                break
            conn.execute("ROLLBACK")
            time.sleep(pause)
        else:
            raise BackupError(f"a reader keeps the WAL of {db} busy")
        yield
        conn.execute("ROLLBACK")
    finally:
        conn.close()


def pipeline(*commands: list[str]) -> str:
    """Run commands as a pipe; every one must succeed. Returns the last stdout."""
    procs: list[subprocess.Popen] = []
    for i, command in enumerate(commands):
        procs.append(subprocess.Popen(
            command, stdin=procs[-1].stdout if procs else subprocess.DEVNULL, stdout=subprocess.PIPE))
        if i:
            procs[i - 1].stdout.close()
    out = procs[-1].stdout.read().decode()
    codes = [p.wait() for p in procs]
    if any(codes):
        raise BackupError(f"{' | '.join(c[0] for c in commands)} failed with exits {codes}")
    return out


def encrypt(db: Path, target: Path, passfile: Path) -> str:
    """Write TARGET from DB; return the SHA-256 of the database file."""
    with frozen(db):
        digest = subprocess.Popen(["sha256sum", "--", str(db)], stdout=subprocess.PIPE)
        try:
            pipeline(
                ["zstd", "-q", "-T2", "-6", "-c", "--", str(db)],
                [*GPG, "--passphrase-file", str(passfile), "--symmetric", "--cipher-algo", "AES256",
                 "--s2k-digest-algo", "SHA512", "--s2k-count", "65011712",
                 "--compress-algo", "none", "-o", str(target)])
        finally:
            out = digest.communicate()[0].decode()
        if digest.returncode:
            raise BackupError(f"sha256sum failed on {db}")
    return out.split()[0].lstrip("\\")


def decrypted_sha256(target: Path, passfile: Path) -> str:
    return pipeline([*GPG, "--passphrase-file", str(passfile), "-d", str(target)],
                    ["zstd", "-q", "-d", "-c"], ["sha256sum"]).split()[0]


def rclone(*args: str) -> str:
    done = subprocess.run(["rclone", *args], stdout=subprocess.PIPE, text=True)
    if done.returncode:
        raise BackupError(f"rclone {args[0]} failed with exit {done.returncode}")
    return done.stdout


def upload(staging: Path, remote_set: str, name: str) -> None:
    rclone("copyto", str(staging / name), f"{remote_set}/{name}")
    rclone("check", str(staging), remote_set, "--one-way", "--include", f"/{name}")


def remote_dirs(remote: str) -> list[str]:
    return [e["Name"] for e in json.loads(rclone("lsjson", "--dirs-only", remote))]


def prune(remote: str, keep: int, current: str) -> list[str]:
    """Drop complete sets past the newest KEEP, and abandoned partial sets."""
    names = remote_dirs(remote)
    complete = sorted(n for n in names if SET_NAME.match(n))
    if current not in complete:
        raise BackupError("the new set is not listed on the remote; nothing pruned")
    doomed = complete[:-keep] + [n for n in names if PARTIAL_NAME.match(n)]
    for name in doomed:
        rclone("purge", f"{remote}/{name}")
    return doomed


def run() -> dict:
    home = env_path("MEMEX_HOME", Path.home() / ".memex")
    remote = os.environ.get("DRIVE_BACKUP_REMOTE", "gdrive:Backups/llm-memex").rstrip("/")
    keep = int(os.environ.get("DRIVE_BACKUP_KEEP", "3"))
    passfile = env_path("DRIVE_BACKUP_PASSFILE", Path.home() / ".config/memex/drive-backup.pass")
    if keep < 1:
        raise BackupError("DRIVE_BACKUP_KEEP must be at least 1")
    for tool in ("zstd", "gpg", "rclone", "sha256sum"):
        if not shutil.which(tool):
            raise BackupError(f"{tool} is not installed")
    if not passfile.is_file():
        raise BackupError(f"no passphrase file at {passfile}")
    # gpg uses only the first line, exactly as written: check that line.
    phrase, _, rest = passfile.read_bytes().partition(b"\n")
    if len(phrase.strip()) < MIN_PASSPHRASE or rest.strip():
        raise BackupError(f"{passfile} must hold one line of at least {MIN_PASSPHRASE} characters")
    if passfile.stat().st_mode & 0o077:
        raise BackupError(f"{passfile} must be readable by you only (chmod 600)")

    dbs = databases(env_path("MEMEX_CONFIG", home / "config.yaml"))
    started = datetime.now(timezone.utc)
    stamp = f"{started:%Y%m%dT%H%M%SZ}"
    partial = f"{remote}/{stamp}.partial"
    staging_root = env_path("DRIVE_BACKUP_STAGING", home / "drive-staging")
    staging_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    files = {}
    with agent_backup_lock(env_path("BACKUP_LOCK", home / "backup-agents.lock"),
                           float(os.environ.get("DRIVE_BACKUP_LOCK_WAIT", "14400"))), \
            tempfile.TemporaryDirectory(dir=staging_root) as tmp:
        staging = Path(tmp)
        for name, db in sorted(dbs.items(), key=lambda item: item[1].stat().st_size):
            size = db.stat().st_size
            if shutil.disk_usage(staging).free < size // 2 + 2**30:
                raise BackupError(f"not enough free space to stage {name}")
            target = staging / f"{name}.db.zst.gpg"
            digest = encrypt(db, target, passfile)
            if decrypted_sha256(target, passfile) != digest:
                raise BackupError(f"{name}: the encrypted copy does not match the database")
            packed = target.stat().st_size
            upload(staging, partial, target.name)
            target.unlink()
            files[target.name] = {"db_bytes": size, "db_sha256": digest, "bytes": packed}
            log(f"{name}: {size:,} -> {packed:,} bytes, verified and uploaded")
        manifest = {"created_at": stamp, "files": files}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (staging / "RESTORE.txt").write_text(RESTORE)
        for name in ("manifest.json", "RESTORE.txt"):
            upload(staging, partial, name)
        rclone("moveto", partial, f"{remote}/{stamp}")
        removed = prune(remote, keep, stamp)
    return {"status": "ok", "set": f"{remote}/{stamp}", "started_at": f"{started:%Y-%m-%dT%H:%M:%SZ}",
            "finished_at": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}", "files": files, "removed": removed}


def main() -> int:
    os.umask(0o077)
    home = env_path("MEMEX_HOME", Path.home() / ".memex")
    try:
        status = run()
    except (BackupError, OSError, sqlite3.Error, ValueError, KeyError, yaml.YAMLError) as exc:
        log(f"ERROR: {exc}")
        if os.environ.get("BACKUP_NOTIFY", "1") != "0" and shutil.which("notify-send"):
            subprocess.run(["notify-send", "--urgency=critical", "llm-memex Drive backup failed", str(exc)], check=False)
        return 1
    out = home / "drive-backup-status.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n")
    tmp.replace(out)
    log(f"done: {status['set']}; removed {len(status['removed'])} old set(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
