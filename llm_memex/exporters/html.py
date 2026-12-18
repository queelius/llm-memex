"""Export conversations as a self-contained HTML SPA directory."""
import contextlib
import os
import shutil
import sqlite3
from pathlib import Path
from typing import List

from llm_memex.exporters._snapshot import (
    check_destination,
    copy_retained_assets,
    gzip_file,
    publication_schema,
    report_left_out,
    take_snapshot,
)
from llm_memex.exporters.html_template import get_template
from llm_memex.models import Conversation


# The CLI must not load every conversation for this exporter: the bundle is
# a sanitized snapshot of the database, not the conversations passed in.
READS_DATABASE = True

_VENDORED_DIR = Path(__file__).parent / "vendored"
_SQL_JS_FILES = ("sql-wasm.js", "sql-wasm.wasm")
_DB_FILES = ("conversations.db", "conversations.db.gz")
# Every name an HTML export writes into its destination. assets/ is
# replaced wholesale.
_BUNDLE_NAMES = frozenset(("index.html", "assets", *_SQL_JS_FILES, *_DB_FILES))
# Strings in the index.html of every llm-memex HTML export, from the first
# template on, which together tell its viewer apart from another page.
_VIEWER_SIGNATURE = ("<title>memex</title>", "initSqlJs", "conversations.db")


def _is_viewer_page(path: Path) -> bool:
    """True when *path* is a regular file holding the llm-memex viewer."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return all(marker in text for marker in _VIEWER_SIGNATURE)


def check_bundle_destination(out_dir: Path) -> None:
    """Refuse a destination that holds anything but an llm-memex HTML export.

    An export rewrites ``index.html``, the sql.js files and the database
    and replaces ``assets/`` wholesale, so it may only write into a missing
    or empty folder or over a previous export: its viewer page beside a
    ``conversations.db(.gz)`` (other files, such as a CNAME, stay), or a
    failed export holding only the export's own names. Exports made before
    this check carry no marker, so the viewer page itself is the signature.
    No name the export writes may be a symbolic link. Called before any
    file is touched; raises ``ValueError``.
    """
    out_dir = Path(out_dir)
    if not out_dir.exists() and not out_dir.is_symlink():
        return
    if not out_dir.is_dir():
        raise ValueError(f"{out_dir} exists and is not a folder")
    entries = list(out_dir.iterdir())
    if not entries:
        return
    for name in sorted(_BUNDLE_NAMES):
        if (out_dir / name).is_symlink():
            raise ValueError(
                f"{out_dir / name} is a symbolic link; refusing to write through it"
            )
    if _is_viewer_page(out_dir / "index.html") and (
        any((out_dir / name).is_file() for name in _DB_FILES)
        or all(entry.name in _BUNDLE_NAMES for entry in entries)
    ):
        return
    raise ValueError(
        f"{out_dir} is not empty and does not hold an llm-memex HTML export; "
        "refusing to overwrite its index.html or replace its assets/. "
        "Export to a new or empty folder."
    )


def export(conversations: List[Conversation], path: str, **kwargs) -> int:
    """Export as HTML SPA directory; return how many conversations the
    bundle's database holds (0 without a source database).

    Emitted files:
    - ``index.html``                     the single-page application
    - ``sql-wasm.js``, ``sql-wasm.wasm`` vendored sql.js (no CDN dependency)
    - ``conversations.db.gz``            gzipped published projection of the
      source database (if ``db_path`` provided; see
      ``_snapshot.take_snapshot``). The SPA fetches this
      transparently and decompresses via ``DecompressionStream('gzip')``
      — no library dependency on the reader side.
    - ``assets/``                        media referenced by retained messages

    Parameters
    ----------
    conversations : list[Conversation]
        Not used directly (the DB copy carries all data), but accepted for
        exporter API compatibility.
    path : str
        Destination directory: missing, empty, or a previous HTML export
        (see :func:`check_bundle_destination`).
    **kwargs :
        db_path : str, optional
            Path to the source conversations.db file.  When provided (and not
            ``":memory:"``), take a consistent SQLite snapshot and copy only
            referenced assets from its sibling ``assets/`` directory.
        compress_db : bool, optional
            Whether to gzip the exported DB (default True). Set False for
            tooling that needs the raw .db file inline.
        include_notes : bool, optional
            Keep notes (default True).
        include_archived : bool, optional
            Keep archived conversations (default False).
        include_sensitive : bool, optional
            Keep conversations and messages marked sensitive (default False).
            How many were left out is printed to stderr.
        include_host_paths : bool, optional
            Keep provenance source paths and the stored metadata (cwd,
            workspace URIs, ...) in the database (default False).
    """
    out_dir = Path(path)
    db_path = kwargs.get("db_path")
    has_db = db_path and db_path != ":memory:" and os.path.exists(db_path)
    if has_db:
        source_db = Path(db_path).resolve()
        target_db = out_dir / "conversations.db"
        aliases_db = target_db.resolve() == source_db or (
            target_db.exists() and target_db.samefile(source_db)
        )
        if aliases_db:
            raise ValueError("Export destination must not overwrite the source database or assets")
        check_destination(Path(db_path), out_dir)
    check_bundle_destination(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    compress_db = kwargs.get("compress_db", True)
    # The CLI passes include_notes=False for `--no-notes`. The DB copy is
    # what carries all SPA data, so honoring the flag means emptying the
    # notes table in that copy (the json/markdown exporters honor it by
    # filtering their record stream; this exporter must do it at the DB).
    include_notes = kwargs.get("include_notes", True)
    # Privacy default: soft-deleted conversations never travel in a published
    # bundle unless the caller explicitly opts in.
    include_archived = kwargs.get("include_archived", False)
    # Same for conversations (and messages) the user marked sensitive.
    include_sensitive = kwargs.get("include_sensitive", False)
    # And for paths and workspace details from the owner's machine.
    include_host_paths = kwargs.get("include_host_paths", False)

    # Build the published database first: the librarian's schema text
    # describes it, never the source (which may hold other tables).
    schema_ddl = ""
    count = 0
    if has_db:
        dest_db = out_dir / "conversations.db"
        report = take_snapshot(
            Path(db_path), dest_db, include_notes=include_notes,
            include_archived=include_archived, include_sensitive=include_sensitive,
            include_host_paths=include_host_paths,
        )
        report_left_out(report)
        schema_ddl = publication_schema(dest_db)
        with contextlib.closing(sqlite3.connect(dest_db)) as conn:
            count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]

    # Write index.html (utf-8 explicit: the template contains non-ASCII, so a
    # non-UTF-8 default locale would otherwise raise UnicodeEncodeError).
    (out_dir / "index.html").write_text(
        get_template(schema_ddl=schema_ddl), encoding="utf-8"
    )

    # Vendor sql.js (no CDN dependency)
    for filename in _SQL_JS_FILES:
        src = _VENDORED_DIR / filename
        if src.exists():
            shutil.copy2(src, out_dir / filename)

    # Copy the media the published messages reference, then gzip the DB.
    if has_db:
        copy_retained_assets(dest_db, Path(db_path).parent / "assets", out_dir / "assets")
        if compress_db:
            gzip_file(dest_db, out_dir / "conversations.db.gz")
        else:
            # The browser tries gzip first; an older bundle must not mask the
            # new snapshot or keep excluded data available beside it.
            (out_dir / "conversations.db.gz").unlink(missing_ok=True)
    return count
