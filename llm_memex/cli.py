"""Thin CLI for memex. Delegates to core for all logic."""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import shlex
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from llm_memex._display import display, guard_terminal


def _cli_config_path() -> str:
    return os.environ.get(
        "MEMEX_CONFIG", os.path.expanduser("~/.memex/config.yaml")
    )


def _load_cli_config():
    """Load config for CLI commands. Cached per config path and modification
    time, so neither a MEMEX_CONFIG change nor an edit of the file within the
    process is served a stale config."""
    config_path = _cli_config_path()
    try:
        mtime = os.stat(config_path).st_mtime_ns
    except OSError:
        mtime = None
    key = (config_path, mtime)
    cache = getattr(_load_cli_config, "_cache", None)
    if cache is None or cache[0] != key:
        from llm_memex.config import load_config
        _load_cli_config._cache = (key, load_config(config_path))
    return _load_cli_config._cache[1]


def _looks_like_path(value: str) -> bool:
    """True when a --db value spells a location rather than a config name."""
    return (
        os.path.isabs(value)
        or value.startswith(("~", "."))
        or os.sep in value
        or (os.altsep is not None and os.altsep in value)
    )


def _resolve_db_path(name_or_path: str) -> str:
    """Resolve a --db value: a database name from the config, or a path.

    A bare name (no path separator, not starting with ``~`` or ``.``) that
    the config does not define and that is not an existing directory is an
    error, not a new database under the current directory. Under cron a
    missing or broken config would otherwise send ``--db claude_code`` to
    ``$HOME/claude_code/`` without a word. ``./name`` creates one on purpose.
    """
    config = _load_cli_config()
    databases = config.get("databases") or {}
    if name_or_path in databases:
        return os.path.expanduser(databases[name_or_path]["path"])
    expanded = os.path.expanduser(name_or_path)
    if _looks_like_path(name_or_path) or os.path.isdir(expanded):
        return expanded
    known = ", ".join(sorted(databases)) or "none"
    print(
        display(
            f"Error: unknown database '{name_or_path}': it is not defined in "
            f"{_cli_config_path()} (known: {known}) and is not an existing "
            f"directory. Pass a path such as {shlex.quote('./' + name_or_path)} "
            f"to create a database there."
        ),
        file=sys.stderr,
    )
    sys.exit(1)


def _default_db() -> str:
    """Default --db value: primary from config, env var, or ~/.memex/default."""
    config = _load_cli_config()
    primary = config.get("primary")
    databases = config.get("databases", {})
    if primary and primary in databases:
        return primary
    return os.environ.get("MEMEX_DATABASE_PATH", "~/.memex/default")


def _db_path(args) -> str:
    """The database directory a command targets: ``--db`` (a config name or a
    path) or the default (the config's primary, else ``MEMEX_DATABASE_PATH``,
    else ``~/.memex/default``; the latter two are always paths)."""
    if args.db:
        return _resolve_db_path(args.db)
    default = _default_db()
    databases = _load_cli_config().get("databases") or {}
    if default in databases:
        return os.path.expanduser(databases[default]["path"])
    return os.path.expanduser(default)


def _open_db(args, readonly=True):
    """Open a database, exiting with an error if not found."""
    from llm_memex.db import Database

    db_name = args.db or _default_db()
    db_path = _db_path(args)
    try:
        return Database(db_path, readonly=readonly)
    except FileNotFoundError:
        print(display(f"Error: database not found: {db_name}"), file=sys.stderr)
        sys.exit(1)


_DB_HELP = ("Database: a name from the config, or a directory path "
            "(an unknown bare name is an error; use ./NAME to create one)")


class _ArgumentParser(argparse.ArgumentParser):
    """argparse with a terminal-safe error line (D15).

    "unrecognized arguments" echoes argv as given, which a script may have
    built from archive values. Sub-parsers (commands, and a script's own
    actions) are this class too: ``add_subparsers`` uses the parent's class.
    """

    def error(self, message):
        super().error(display(message))


def main():
    # Uncaught tracebacks and unconfigured log records go to the terminal
    # too, and can quote a source (D15).
    guard_terminal()
    parser = _ArgumentParser(
        prog="llm-memex", description="Personal conversation knowledge base"
    )
    parser.add_argument(
        "--version", action="version", version=f"llm-memex {_get_version()}"
    )
    sub = parser.add_subparsers(dest="command")

    # import
    imp = sub.add_parser("import", help="Import conversations from a file or directory")
    imp.add_argument("file", nargs="?", help="File or directory to import")
    imp.add_argument("--format", help="Force importer format (use --list-formats to see available)")
    imp.add_argument("--list-formats", action="store_true", help="List available import formats")
    imp.add_argument("--recursive", "-r", action="store_true",
                     help="Recursively import all detected files from a directory")
    imp.add_argument("--force", action="store_true",
                     help="Re-import conversations even when they look "
                          "unchanged, and let an arkiv bundle replace stored "
                          "conversations. Messages are rewritten from the "
                          "source; notes, tags, flags and enrichments are kept")
    imp.add_argument("--merge", action="store_true",
                     help="Merge into existing conversations without "
                          "clobbering enrichments or conversation metadata. "
                          "Adds only new conversations, messages, tags and "
                          "notes. Use this to round-trip an arkiv bundle (or "
                          "an HTML bundle's \"download arkiv\") into the "
                          "database it came from.")
    imp.add_argument("--no-copy-assets", action="store_true",
                     help="Skip copying media assets into the database directory")
    imp.add_argument(
        "--db",
        help=_DB_HELP,
        default=None,
    )

    # export
    exp = sub.add_parser("export", help="Export conversations")
    exp.add_argument("output", nargs="?", help="Output file path")
    exp.add_argument("--format", default="markdown", help="Export format (use --list-formats to see available)")
    exp.add_argument("--list-formats", action="store_true", help="List available export formats")
    exp.add_argument("--no-notes", action="store_true",
                     help="Exclude notes from exported output")
    exp.add_argument("--include-archived", action="store_true",
                     help="Include soft-deleted (archived) conversations in the "
                          "export (every format, HTML and longecho included, "
                          "excludes them by default)")
    exp.add_argument("--include-sensitive", action="store_true",
                     help="Keep conversations and messages marked sensitive "
                          "(and notes on them) in an html or longecho export, "
                          "which leave them out by default. arkiv, json and "
                          "markdown always keep them")
    exp.add_argument("--include-host-paths", action="store_true",
                     help="Keep host details in an html or longecho export: "
                          "provenance source file paths and the metadata keys "
                          "outside the published list (cwd, git branch, "
                          "workspace URIs, source file lists). Both leave them "
                          "out by default; other formats ignore this")
    exp.add_argument("--owner", default=None, metavar="NAME",
                     help="Name shown in a longecho archive's README "
                          "(other formats ignore it)")
    exp.add_argument(
        "--db",
        help=_DB_HELP,
        default=None,
    )

    # show
    show = sub.add_parser("show", help="Display a conversation")
    show.add_argument("id", nargs="?", help="Conversation ID (omit to list all)")
    show.add_argument("--search", help="Search conversations by text (FTS)")
    show.add_argument("--raw", action="store_true", help="(deprecated, now always prints markdown)")
    show.add_argument(
        "--db",
        help=_DB_HELP,
        default=None,
    )

    # mcp
    sub.add_parser("mcp", help="Start MCP server")

    # run
    run_p = sub.add_parser("run", help="Run a memex script")
    run_p.add_argument("name", nargs="?", help="Script name (omit or use --list to list)")
    run_p.add_argument("--list", action="store_true", help="List available scripts")
    run_p.add_argument("--apply", action="store_true", help="Commit changes (default: dry-run)")
    run_p.add_argument("--verbose", action="store_true", help="Verbose output")
    run_p.add_argument(
        "--db",
        help=_DB_HELP,
        default=None,
    )

    # migrate
    mig = sub.add_parser(
        "migrate",
        help="Apply the schema upgrades that rewrite data (snapshot first)",
        description="Bring a database to the current schema. Opening a "
                    "database only applies cheap changes; the upgrades that "
                    "backfill or rewrite data run here, after a snapshot "
                    "(SQLite backup API) and a free-space check. Run it by "
                    "hand, not from cron, while no import is running.",
    )
    mig.add_argument("--db", help=_DB_HELP, default=None)
    mig.add_argument("--backup-dir", metavar="DIR", default=None,
                     help="Where the snapshot goes (default: <database dir>/backups)")
    mig.add_argument("--no-backup", action="store_true",
                     help="Skip the snapshot. Only for a database you can "
                          "rebuild from its sources")
    mig.add_argument("--dry-run", action="store_true",
                     help="Report the pending upgrades and the space they "
                          "need; change nothing")
    mig.add_argument("--vacuum", action="store_true",
                     help="VACUUM and truncate WAL after upgrading to reclaim freed pages")

    # compact
    cmp_p = sub.add_parser(
        "compact",
        help="Optimize FTS5 indexes, reclaim free pages (VACUUM), and truncate WAL",
    )
    cmp_p.add_argument("--db", help=_DB_HELP, default=None)
    cmp_p.add_argument("--no-vacuum", action="store_true",
                       help="Run FTS5 optimize and WAL checkpoint only (skip full VACUUM)")
    cmp_p.add_argument("--dry-run", action="store_true",
                       help="Report file size, WAL size, and reclaimable freelist without modifying the DB")
    cmp_p.add_argument("--transcode-images", choices=["webp"], default=None,
                       help="Lossily transcode stored PNG/JPEG images to the given format (opt-in; default is lossless)")
    cmp_p.add_argument("--image-quality", type=int, default=80,
                       help="Encoder quality (1-100) for --transcode-images (default: 80)")
    cmp_p.add_argument("--image-method", type=int, default=2,
                       help="WebP compression effort (0-6) for --transcode-images (default: 2)")

    # parse_known_args, not parse_args: `run` forwards the leftovers to the
    # script's own parser, and flags such as --apply/--db may come after the
    # script name (`run redact --words x --apply`). Every other command
    # rejects leftovers, so a typo such as --no_notes is an error rather than
    # a silently ignored flag (it once published notes the user had excluded).
    args, remaining = parser.parse_known_args()
    if remaining and not (args.command == "run" and args.name):
        (sub.choices.get(args.command) or parser).error(
            f"unrecognized arguments: {' '.join(remaining)}"
        )
    if args.command == "import":
        _cmd_import(args)
    elif args.command == "show":
        _cmd_show(args)
    elif args.command == "export":
        _cmd_export(args)
    elif args.command == "mcp":
        _cmd_mcp(args)
    elif args.command == "run":
        _cmd_run(args, remaining)
    elif args.command == "migrate":
        _cmd_migrate(args)
    elif args.command == "compact":
        _cmd_compact(args)
    else:
        parser.print_help()


_MiB = 1024 * 1024


def _free_bytes(path: Path) -> int:
    """Free bytes on the filesystem holding *path* (or its nearest parent)."""
    import shutil

    return shutil.disk_usage(_nearest(path)).free


def _cmd_compact(args):
    """Optimize FTS5 indexes, VACUUM free pages, and truncate the WAL."""
    import sqlite3

    transcode_fmt = getattr(args, "transcode_images", None)
    image_quality = getattr(args, "image_quality", 80)
    image_method = getattr(args, "image_method", 2)
    if transcode_fmt is not None:
        if not (1 <= image_quality <= 100):
            print(
                display(f"Error: --image-quality must be between 1 and 100 (got {image_quality})"),
                file=sys.stderr,
            )
            sys.exit(1)
        if not (0 <= image_method <= 6):
            print(
                display(f"Error: --image-method must be between 0 and 6 (got {image_method})"),
                file=sys.stderr,
            )
            sys.exit(1)

    db_dir = Path(_db_path(args))
    db_file = db_dir / "conversations.db"
    if not db_file.exists():
        print(display(f"Error: no database at {db_file}"), file=sys.stderr)
        sys.exit(1)

    wal_file = db_file.with_name(db_file.name + "-wal")

    def _total_bytes() -> tuple[int, int]:
        db_sz = db_file.stat().st_size if db_file.exists() else 0
        wal_sz = wal_file.stat().st_size if wal_file.exists() else 0
        return db_sz, wal_sz

    db_before, wal_before = _total_bytes()
    ro = sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro", uri=True)
    try:
        ps = ro.execute("PRAGMA page_size").fetchone()[0]
        pc = ro.execute("PRAGMA page_count").fetchone()[0]
        fl = ro.execute("PRAGMA freelist_count").fetchone()[0]
        transcode_info = None
        if args.dry_run and transcode_fmt is not None:
            from llm_memex.transcode import count_transcode_candidates

            transcode_info = count_transcode_candidates(ro)
    finally:
        ro.close()
    free_bytes = fl * ps
    pct = 100.0 * fl / max(pc, 1)
    if args.dry_run:
        extra = ""
        if transcode_info is not None:
            extra = (
                f", transcode({transcode_fmt} q={image_quality} m={image_method}) candidates: "
                f"{transcode_info['candidate_blobs']} blob(s) "
                f"({transcode_info['candidate_blob_bytes'] / _MiB:.1f} MiB raw), "
                f"{transcode_info['candidate_message_rows']} message row(s)"
            )
        print(display(
            f"{db_file}: {db_before / _MiB:.1f} MiB (WAL {wal_before / _MiB:.1f} MiB), "
            f"freelist {free_bytes / _MiB:.1f} MiB ({pct:.1f}%){extra}"
        ))
        return

    if not args.no_vacuum:
        need = db_before + 100 * _MiB
        avail = _free_bytes(db_dir)
        if avail < need:
            print(display(
                f"Error: VACUUM needs ~{need / _MiB:.0f} MiB free on {db_dir}, "
                f"only {avail / _MiB:.0f} MiB available (use --no-vacuum to skip VACUUM)"
            ), file=sys.stderr)
            sys.exit(1)

    conn = sqlite3.connect(str(db_file), timeout=60.0)
    transcode_stats = None
    try:
        from llm_memex.blobs import prune_orphan_blobs

        pruned = prune_orphan_blobs(conn)
        if transcode_fmt is not None:
            from llm_memex.transcode import transcode_db_images

            conn.commit()
            try:
                transcode_stats = transcode_db_images(
                    conn,
                    target_format=transcode_fmt,
                    quality=image_quality,
                    method=image_method,
                )
            except RuntimeError as exc:
                print(display(f"Error: {exc}"), file=sys.stderr)
                sys.exit(1)
            pruned += prune_orphan_blobs(conn)
        tables = {
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        for fts in ("messages_fts", "notes_fts"):
            if fts in tables:
                conn.execute(f"INSERT INTO {fts}({fts}) VALUES('optimize')")
        conn.commit()
        if not args.no_vacuum:
            conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()

    db_after, wal_after = _total_bytes()
    reclaimed = max(0, (db_before + wal_before) - (db_after + wal_after))
    extras = []
    if transcode_stats is not None:
        n_img = transcode_stats["blobs_transcoded"] + transcode_stats["inline_transcoded"]
        extras.append(
            f"transcoded {n_img} image(s) to {transcode_fmt} "
            f"({transcode_stats['bytes_before'] / _MiB:.1f} -> "
            f"{transcode_stats['bytes_after'] / _MiB:.1f} MiB raw, "
            f"{transcode_stats['messages_updated']} message(s) updated)"
        )
    if pruned:
        extras.append(f"pruned {pruned} orphan blob(s)")
    extra = f", {', '.join(extras)}" if extras else ""
    print(display(
        f"Compacted {db_file}: {(db_before + wal_before) / _MiB:.1f} MiB -> "
        f"{(db_after + wal_after) / _MiB:.1f} MiB (reclaimed {reclaimed / _MiB:.1f} MiB{extra})"
    ))


def _cmd_migrate(args):
    """``llm-memex migrate``: check space, snapshot, then upgrade.

    The database is inspected through a read-only connection and the
    snapshot is taken before the first writable open, because a writable
    open already applies the steps up to ``OPEN_SCHEMA_VERSION`` (an older
    database) and the additive columns. ``--dry-run`` never opens it
    writable.
    """
    import time
    from datetime import datetime, timezone

    from llm_memex.db import (
        SCHEMA_VERSION, Database, peek_schema_version, snapshot_file,
    )

    db_dir = Path(_db_path(args))
    db_file = db_dir / "conversations.db"
    if not db_file.exists():
        print(display(f"Error: no database at {db_file}"), file=sys.stderr)
        sys.exit(1)
    version = peek_schema_version(str(db_file))
    if version is None:
        print(display(f"{db_file}: no llm-memex database yet. Nothing to migrate."))
        return
    print(display(f"{db_file}: schema v{version}"))
    pending = list(range(version + 1, SCHEMA_VERSION + 1))
    if not pending:
        print("Nothing to migrate.")
        return
    size = db_file.stat().st_size
    wal = db_file.with_name(db_file.name + "-wal")
    size += wal.stat().st_size if wal.exists() else 0
    backup_dir = Path(args.backup_dir).expanduser() if args.backup_dir \
        else db_dir / "backups"
    # The upgrade itself grows the database and its WAL by a fraction of
    # its size (the v9 FTS map is ~5% of a typical archive); a quarter
    # plus 100 MiB is a generous bound.
    need_work = size // 4 + 100 * _MiB
    need_backup = 0 if args.no_backup else size
    free_db = _free_bytes(db_dir)
    free_backup = free_db if args.no_backup else _free_bytes(backup_dir)
    same_fs = args.no_backup or (
        os.stat(_nearest(backup_dir)).st_dev == os.stat(db_dir).st_dev
    )
    steps = ", ".join(f"v{v}" for v in pending)
    print(f"Pending: {steps}. Database: {size / _MiB:.1f} MiB.")
    if not args.no_backup:
        print(display(f"Snapshot: {size / _MiB:.1f} MiB into {backup_dir} "
                      f"({free_backup / _MiB:.0f} MiB free)"))
    print(f"Working space: up to {need_work / _MiB:.0f} MiB next to the "
          f"database ({free_db / _MiB:.0f} MiB free)")
    short = (
        free_db < need_work + need_backup if same_fs
        else free_db < need_work or free_backup < need_backup
    )
    if short:
        print("Error: not enough free disk space; nothing was changed.",
              file=sys.stderr)
        sys.exit(1)
    if args.dry_run:
        print("Dry run: nothing was changed.")
        return
    if not args.no_backup:
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = backup_dir / f"conversations-pre-v{pending[-1]}-{stamp}.db"
        t = time.monotonic()
        snapshot_file(str(db_file), str(dest))
        print(display(f"Snapshot written: {dest} ({time.monotonic() - t:.1f} s)"))
    t = time.monotonic()
    with Database(str(db_dir)) as db:
        db.migrate(progress=lambda v: print(f"Upgrading to v{v}...", flush=True))
        reached = db.schema_version
    print(f"Migrated to v{reached} in {time.monotonic() - t:.1f} s.")
    if getattr(args, "vacuum", False):
        import types

        _cmd_compact(types.SimpleNamespace(db=args.db, no_vacuum=False, dry_run=False))


def _nearest(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _get_version():
    # Installed metadata, not ``llm_memex.__version__``: robust when a test
    # package directory shadows the real package (workspace convention C10).
    # An uninstalled checkout has no metadata; every command builds the parser
    # (and reads this), so fall back rather than fail (as _longecho_docs does).
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("llm-memex")
    except PackageNotFoundError:
        return "unknown"


def _list_formats(formats, label):
    """Print available formats with descriptions."""
    print(f"Available {label} formats:\n")
    for name, info in sorted(formats.items()):
        print(display(f"  {name:20s}  {info['description']}"))
    print()


def _print_import_result(imported, unchanged, db_path):
    """Print the 'Imported N conversation(s) [(M unchanged)] into <db>' line."""
    parts = [f"Imported {imported} conversation(s)"]
    if unchanged:
        parts.append(f"({unchanged} unchanged)")
    parts.append(f"into {db_path}")
    print(display(" ".join(parts)))


# The import policy lives in llm_memex.ingest; resolve legacy re-exports lazily
# so CLI startup does not import arkiv/yaml on every invocation.
_INGEST_REEXPORTS = {
    "_ImportRefused": "ImportRefused",
    "_keep_missing_messages": "keep_missing_messages",
    "_link_existing_parent": "link_existing_parent",
    "_materialize_arkiv_notes": "materialize_arkiv_notes",
    "_take_arkiv_notes": "take_arkiv_notes",
    "_undo_parent_cycles": "undo_parent_cycles",
}


def __getattr__(name: str):
    target = _INGEST_REEXPORTS.get(name)
    if target is not None:
        from llm_memex import ingest
        return getattr(ingest, target)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _cmd_import(args):
    import logging

    from llm_memex._display import DisplayFormatter
    from llm_memex.ingest import ImportRefused as _ImportRefused

    # Importers log source file names, thread ids and error text (D15).
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(DisplayFormatter("%(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    # Discover importers once per run: discovery executes every importer
    # module, and a recursive import would otherwise repeat it per file.
    importers = _discover_importers()
    if args.list_formats:
        _list_formats(importers, "import")
        return
    if args.format and args.format not in importers:
        print(display(f"Error: unknown format '{args.format}'. "
                      f"Available: {', '.join(sorted(importers))}"),
              file=sys.stderr)
        sys.exit(1)
    if not args.file:
        print("Error: the following arguments are required: file", file=sys.stderr)
        sys.exit(1)

    from llm_memex.db import Database

    db_path = _db_path(args)
    file_path = Path(args.file).resolve()

    try:
        if _is_platform_export_zip(file_path):
            with tempfile.TemporaryDirectory(prefix="llm-memex-import-") as tmp, \
                    zipfile.ZipFile(file_path) as bundle:
                bundle.extractall(tmp)
                module, convs = _auto_import_with_module(
                    tmp, args.format, importers=importers
                )
                for conv in convs:
                    conv.metadata.get("_provenance", {})["source_file"] = str(file_path)
                with Database(db_path) as db:
                    n_imp, n_unch = _save_convs(
                        convs, Path(tmp), args, db, importer=module
                    )
                    _print_import_result(n_imp, n_unch, db_path)
        elif file_path.is_dir():
            # Try importers directly on the directory first
            found = _find_importer(str(file_path), args.format, importers,
                                   exit_on_fail=False)
            result = None
            if found is not None:
                # An importer claimed the directory (or --format named one);
                # if it cannot read it, fall back to the tree walk.
                name, module = found
                with Database(db_path) as db:
                    result = _import_with(
                        name, module, file_path, args, db, exit_on_fail=False
                    )
                    if result is not None:
                        _print_import_result(*result, db_path)
            if result is not None:
                pass
            elif args.recursive:
                _import_tree(file_path, args, db_path, importers)
            else:
                print(display(f"Error: '{args.file}' is a directory. "
                              f"Use --recursive to import all files, "
                              f"or point at a recognized export directory."),
                      file=sys.stderr)
                sys.exit(1)
        else:
            with Database(db_path) as db:
                n_imp, n_unch = _import_one(
                    file_path, args, db, exit_on_miss=True, importers=importers
                )
                _print_import_result(n_imp, n_unch, db_path)
    except _ImportRefused as e:
        print(display(f"Error: {e}"), file=sys.stderr)
        sys.exit(1)


def _import_tree(root, args, db_path, importers):
    """``import -r``: walk *root* and import every file an importer claims.

    A file whose import is refused (a lossy copy over stored conversations)
    is skipped with a warning; the walk goes on, and the command exits 1.
    """
    from llm_memex.db import Database
    from llm_memex.ingest import ImportRefused as _ImportRefused

    refused = 0
    with Database(db_path) as db:
        stats = {"imported": 0, "unchanged": 0, "files_imported": 0, "files_skipped": 0}
        for child in sorted(root.rglob("*")):
            if not child.is_file():
                continue
            try:
                n_imp, n_unch = _import_one(child, args, db, importers=importers)
            except _ImportRefused as e:
                print(display(f"Warning: skipped {child}: {e}"), file=sys.stderr)
                refused += 1
                n_imp = n_unch = 0
            if n_imp > 0 or n_unch > 0:
                stats["imported"] += n_imp
                stats["unchanged"] += n_unch
                stats["files_imported"] += 1
            else:
                stats["files_skipped"] += 1
        parts = [f"Imported {stats['imported']} conversation(s) from "
                 f"{stats['files_imported']} file(s) "
                 f"({stats['files_skipped']} skipped)"]
        if stats["unchanged"]:
            parts.append(f"({stats['unchanged']} unchanged)")
        parts.append(f"into {db_path}")
        print(display(" ".join(parts)))
    if refused:
        print(f"Error: {refused} file(s) refused; see the warnings above.",
              file=sys.stderr)
        sys.exit(1)


def _is_platform_export_zip(path):
    """True for a zip holding a platform export's conversations*.json at its
    root (arkiv bundles hold conversations.jsonl and read their own zips)."""
    try:
        with zipfile.ZipFile(path) as bundle:
            return any(
                PurePosixPath(name).match("conversations*.json")
                and "/" not in name
                for name in bundle.namelist()
            )
    except (zipfile.BadZipFile, OSError):
        return False


def _save_convs(convs, source_path, args, db, *, importer=None):
    """Save imported conversations (see :func:`llm_memex.ingest.save_conversations`).

    Returns (imported_count, unchanged_count). *source_path* is the base
    for asset resolution; ``--force``, ``--merge`` and ``--no-copy-assets``
    come from *args*.
    """
    from llm_memex.ingest import save_conversations

    source_dir = source_path if source_path.is_dir() else source_path.parent
    return save_conversations(
        convs, db,
        source_dir=source_dir,
        asset_dir=Path(_db_path(args)) / "assets",
        force=bool(getattr(args, "force", False)),
        merge=bool(getattr(args, "merge", False)),
        copy_assets=not getattr(args, "no_copy_assets", False),
        importer=importer,
    )


def _import_one(file_path, args, db, exit_on_miss=False, importers=None):
    """Import a single file into the database.

    Returns (imported_count, unchanged_count).
    If exit_on_miss=True, calls sys.exit(1) when no importer matches.
    """
    found = _find_importer(str(file_path), args.format, importers,
                           exit_on_fail=exit_on_miss)
    if found is None:
        return (0, 0)
    name, module = found
    return _import_with(name, module, file_path, args, db,
                        exit_on_fail=exit_on_miss) or (0, 0)


def _import_with(name, module, file_path, args, db, *, exit_on_fail):
    """Import *file_path* with one importer. Returns (imported, unchanged),
    or None when the importer failed to read the source.

    An importer with ``iter_items`` is streamed: unchanged sources are
    skipped before parsing and one conversation is held at a time (see
    :func:`llm_memex.ingest.import_items`). Others return the whole list
    from ``import_path``. A failure to read the source exits when
    *exit_on_fail*, otherwise it is a warning and returns None.
    """
    if not hasattr(module, "iter_items"):
        convs = _run_import_path(name, module, str(file_path), exit_on_fail)
        if convs is None:
            return None
        return _save_convs(convs, file_path, args, db, importer=module)

    from llm_memex.ingest import SourceError, import_items

    source_dir = file_path if file_path.is_dir() else file_path.parent
    try:
        imported, unchanged, not_parsed = import_items(
            module.iter_items(str(file_path)), db,
            importer_version=_importer_version(name, module),
            source_dir=source_dir,
            asset_dir=Path(_db_path(args)) / "assets",
            force=bool(getattr(args, "force", False)),
            merge=bool(getattr(args, "merge", False)),
            copy_assets=not getattr(args, "no_copy_assets", False),
        )
    except SourceError as e:
        if exit_on_fail:
            print(display(f"Error: failed to import {file_path}: {e}"),
                  file=sys.stderr)
            sys.exit(1)
        print(display(f"Warning: failed to import {file_path}: {e}"),
              file=sys.stderr)
        return None
    if not_parsed:
        print(f"{not_parsed} unchanged source(s) skipped without parsing",
              file=sys.stderr)
    return (imported, unchanged)


def _discover_formats(directory, user_directory, required_attrs, strip_suffix="",
                      package=None):
    """Discover plugin modules from built-in and user directories.

    Returns dict mapping name to {"path": Path, "description": str, "module": mod}.
    User plugins shadow built-in plugins of the same name (with warning).
    strip_suffix removes a naming suffix (e.g. "_export") so json_export.py → "json".
    Built-in modules are imported by name from *package* (when given), so
    each is one module object, the same one ``import`` gives; user plugins
    are loaded from their files. A module that fails to load is reported on
    stderr and skipped (it used to vanish from the format list silently).
    """
    formats = {}
    builtin_names = set()

    for d in [directory, user_directory]:
        if not d.exists():
            continue
        for py_file in sorted(d.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            name = py_file.stem
            if strip_suffix and name.endswith(strip_suffix):
                name = name[: -len(strip_suffix)]
            if d == directory:
                builtin_names.add(name)
            elif name in builtin_names:
                print(
                    display(
                        f"Warning: user plugin '{name}' shadows built-in. "
                        f"Rename to avoid conflicts, or use --format to "
                        f"select explicitly."
                    ),
                    file=sys.stderr,
                )
            try:
                if package and d == directory:
                    mod = importlib.import_module(f"{package}.{py_file.stem}")
                else:
                    spec = importlib.util.spec_from_file_location(name, py_file)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
            except Exception as exc:
                kind = "built-in" if d == directory else "plugin"
                print(
                    display(
                        f"Warning: could not load {kind} {py_file}: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                    file=sys.stderr,
                )
                continue
            if all(hasattr(mod, a) for a in required_attrs):
                doc = getattr(mod, "__doc__", None) or ""
                formats[name] = {
                    "path": py_file,
                    "description": doc.strip().split("\n")[0].strip(),
                    "module": mod,
                }
    return formats


def _discover_importers():
    return _discover_formats(
        Path(__file__).parent / "importers",
        Path.home() / ".memex" / "importers",
        ("detect", "import_path"),
        package="llm_memex.importers",
    )


def _discover_exporters():
    return _discover_formats(
        Path(__file__).parent / "exporters",
        Path.home() / ".memex" / "exporters",
        ("export",),
        strip_suffix="_export",
        package="llm_memex.exporters",
    )


def _importer_version(name, module):
    """``<importer>@<IMPORTER_REVISION>`` for a discovered importer module.

    Every built-in importer declares an integer ``IMPORTER_REVISION``, bumped
    whenever a change makes it read the same source differently. A user
    plugin that declares none gets None, which keeps the plain
    timestamp/message-count unchanged check for it.
    """
    rev = getattr(module, "IMPORTER_REVISION", None)
    return None if rev is None else f"{name}@{rev}"


def _run_import_path(name, module, file_path, exit_on_fail):
    """Call a module's import_path, converting failures to exit (or None).

    On success returns the imported conversations, each provenance record
    stamped with the importer's version. On exception, prints an error and
    exits when exit_on_fail, otherwise prints a warning and returns None.
    """
    try:
        convs = module.import_path(file_path)
    except Exception as e:
        if exit_on_fail:
            print(display(f"Error: failed to import {file_path}: {e}"),
                  file=sys.stderr)
            sys.exit(1)
        print(display(f"Warning: failed to import {file_path}: {e}"),
              file=sys.stderr)
        return None
    version = _importer_version(name, module)
    for conv in convs or []:
        prov = conv.metadata.get("_provenance")
        if isinstance(prov, dict):
            prov.setdefault("importer_version", version)
    return convs


def _auto_import(file_path, format_name=None, exit_on_fail=True, importers=None):
    """Auto-detect importer and import path (file or directory).

    Returns list of conversations, or None if no importer matched and exit_on_fail=False.
    """
    found = _auto_import_with_module(file_path, format_name, exit_on_fail, importers)
    return None if found is None else found[1]


def _auto_import_with_module(file_path, format_name=None, exit_on_fail=True,
                             importers=None):
    """Like :func:`_auto_import`, but returns ``(module, conversations)``.

    *importers* is a table from :func:`_discover_importers`; pass it to
    avoid re-discovering (re-executing every importer module) per file.
    """
    found = _find_importer(file_path, format_name, importers,
                           exit_on_fail=exit_on_fail)
    if found is None:
        return None
    name, module = found
    convs = _run_import_path(name, module, file_path, exit_on_fail)
    return None if convs is None else (module, convs)


def _find_importer(file_path, format_name, importers=None, *, exit_on_fail=True):
    """The ``(name, module)`` that reads *file_path*: *format_name* when
    given, else the first importer whose ``detect`` claims it. None (or an
    exit, with *exit_on_fail*) when no importer matches."""
    if importers is None:
        importers = _discover_importers()
    if format_name:
        if format_name not in importers:
            print(display(f"Error: unknown format '{format_name}'. "
                          f"Available: {', '.join(sorted(importers))}"),
                  file=sys.stderr)
            sys.exit(1)
        return format_name, importers[format_name]["module"]
    # Preferred order: the full-fidelity importers win over their
    # conversation-only twins when both detect (each pair shares one detect
    # function, so otherwise the alphabetically-earlier skeleton would win).
    _PREFERRED = ("claude_code_full", "codex_full")
    ordered = list(_PREFERRED) + [
        n for n in importers.keys() if n not in _PREFERRED
    ]
    for name in ordered:
        info = importers.get(name)
        if info is None:
            continue
        if info["module"].detect(file_path):
            return name, info["module"]
    if exit_on_fail:
        print(display(f"Error: no importer found for {file_path}"),
              file=sys.stderr)
        sys.exit(1)
    return None


def _cmd_show(args):
    with _open_db(args) as db:
        if args.id is None:
            # List mode
            cursor = None
            found = False
            while True:
                result = db.query_conversations(
                    query=args.search, limit=50, cursor=cursor,
                )
                for item in result["items"]:
                    found = True
                    tags = f"  [{item['tags_csv']}]" if item.get("tags_csv") else ""
                    print(display(
                        f"{item['id']}  {item['message_count']:3d} msgs  "
                        f"{item['title'] or '(untitled)'}{tags}"
                    ))
                if not result["has_more"]:
                    break
                cursor = result["next_cursor"]
            if not found:
                if args.search:
                    print(display(f"No conversations matching '{args.search}'."))
                else:
                    print("No conversations found.")
            return

        conv = db.load_conversation(args.id)
        if conv is None:
            print(display(f"Error: conversation '{args.id}' not found"),
                  file=sys.stderr)
            sys.exit(1)

        print(_render_conversation_md(conv))


def _render_conversation_md(conv):
    """Render a conversation as markdown text for the terminal (``show``).

    Every value goes through :func:`display` (D15): the title, metadata and
    roles as single lines, message text keeping its line breaks. ``export
    --format markdown`` is the byte-exact copy.
    """
    lines = []
    lines.append(display(f"# {conv.title or conv.id}"))
    lines.append("")
    meta = []
    if conv.source:
        meta.append(f"**Source:** {conv.source}")
    if conv.model:
        meta.append(f"**Model:** {conv.model}")
    if conv.tags:
        meta.append(f"**Tags:** {', '.join(conv.tags)}")
    if conv.message_count:
        meta.append(f"**Messages:** {conv.message_count}")
    if meta:
        lines.append(display(" | ".join(meta)))
        lines.append("")
    lines.append("---")
    lines.append("")

    for i, path_msgs in enumerate(conv.get_all_paths()):
        if i > 0:
            lines.append("---")
            lines.append("")
        for msg in path_msgs:
            text = msg.get_content_md()
            lines.append(display(f"### {msg.role}"))
            lines.append("")
            lines.append(display(text, multiline=True))
            lines.append("")

    return "\n".join(lines)


def _cmd_export(args):
    if args.list_formats:
        _list_formats(_discover_exporters(), "export")
        return
    exporters = _discover_exporters()
    if args.format not in exporters:
        print(display(f"Error: unknown export format '{args.format}'. "
                      f"Available: {', '.join(sorted(exporters))}"),
              file=sys.stderr)
        sys.exit(1)
    if not args.output:
        print("Error: the following arguments are required: output", file=sys.stderr)
        sys.exit(1)

    exporter_mod = exporters[args.format]["module"]

    include_notes = not getattr(args, "no_notes", False)
    include_archived = getattr(args, "include_archived", False)
    include_sensitive = getattr(args, "include_sensitive", False)
    include_host_paths = getattr(args, "include_host_paths", False)

    owner = getattr(args, "owner", None)

    with _open_db(args) as db:
        if getattr(exporter_mod, "READS_DATABASE", False):
            # The exporter reads the database itself (a consistent snapshot),
            # so loading every conversation here would be wasted work.
            try:
                count = exporter_mod.export(
                    [], args.output,
                    db_path=db.db_path,
                    db=db,
                    include_notes=include_notes,
                    include_archived=include_archived,
                    include_sensitive=include_sensitive,
                    include_host_paths=include_host_paths,
                    owner=owner,
                )
            except ValueError as e:
                print(display(f"Error: {e}"), file=sys.stderr)
                sys.exit(1)
            print(display(f"Exported {count} conversation(s) to {args.output}"))
            return

        # An exporter that takes a list (every built-in one reads the
        # database itself; this is for user exporters in ~/.memex/exporters).
        # Privacy contract: soft-deleted (archived) conversations must not
        # travel in a bundle by default, so archived=False unless the caller
        # opts in with --include-archived.
        query_archived = None if include_archived else False
        convs = []
        cursor = None
        while True:
            result = db.query_conversations(
                limit=100, cursor=cursor, archived=query_archived
            )
            for item in result["items"]:
                conv = db.load_conversation(item["id"])
                if conv is not None:
                    convs.append(conv)
            if not result["has_more"]:
                break
            cursor = result["next_cursor"]
        try:
            exporter_mod.export(
                convs, args.output,
                db_path=db.db_path,
                db=db,
                include_notes=include_notes,
                include_archived=include_archived,
                include_sensitive=include_sensitive,
            )
        except ValueError as e:
            print(display(f"Error: {e}"), file=sys.stderr)
            sys.exit(1)
        print(display(f"Exported {len(convs)} conversation(s) to {args.output}"))


def _cmd_run(args, remaining):
    from llm_memex.scripts import discover_scripts, load_script

    if args.list or not args.name:
        scripts = discover_scripts()
        if not scripts:
            print("No scripts available.")
            return
        print("Available scripts:\n")
        for name, info in sorted(scripts.items()):
            print(display(f"  {name:20s}  {info['description']}"))
        print("\nUsage: llm-memex run <name> [--apply] [script args...]")
        return

    try:
        mod = load_script(args.name)
    except ValueError as e:
        print(display(f"Error: {e}"), file=sys.stderr)
        sys.exit(1)

    # Build a sub-parser for the script's own arguments
    script_parser = _ArgumentParser(prog=display(f"llm-memex run {args.name}"))
    mod.register_args(script_parser)
    script_args = script_parser.parse_args(remaining)

    with _open_db(args, readonly=not args.apply) as db:
        result = mod.run(db, script_args, apply=args.apply)
        if args.verbose and result:
            print("\n" + display(f"Result: {result}"))
    # A script reports failure by raising SystemExit or by returning
    # {"error": ...}; the latter used to exit 0, so a cron job never knew.
    if isinstance(result, dict) and result.get("error"):
        print(display(f"Error: {result['error']}"), file=sys.stderr)
        sys.exit(1)


def _cmd_mcp(args):
    from llm_memex.mcp import main as mcp_main

    mcp_main()


if __name__ == "__main__":
    main()
