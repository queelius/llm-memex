# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Ecosystem Context

This repo (`llm-memex/`) is one archive in the `*-memex` ecosystem at `~/github/memex/` (see `../CLAUDE.md`). It covers **AI chat conversations** (ChatGPT, Claude, Gemini, Claude Code, Codex, Antigravity CLI, GitHub Copilot Chat). The README opens with why the archive exists; keep that section in step with what the code does. Trails and cross-archive features have moved to `memex/`. This archive is domain-focused: store, index, and expose conversations.

## Commands

```bash
# Install in development mode. The live runtime is the shared ~/.venvs/memex
# (see ../CLAUDE.md); after adding a dependency, reinstall there too:
#   VIRTUAL_ENV=~/.venvs/memex uv pip install -e .
# ~/.venvs/memex has no pytest. Never install dev tools into it; test from a
# separate dev venv (e.g. ~/.venvs/memex-dev with this checkout and ".[dev]").
pip install -e ".[dev]"

# Run tests (pytest.ini already adds -v and --cov=llm_memex --cov-report=term-missing).
# `python -m pytest` from the repo root puts this checkout first on sys.path.
# 1766 passed on 2026-12-18 (memex-dev venv).
python -m pytest -q -p no:cacheprovider

# Run a single test file or test (add --no-cov to skip the coverage report)
python -m pytest tests/llm_memex/test_db.py
python -m pytest tests/llm_memex/test_db.py::TestDatabase::test_save_and_load --no-cov

# CLI
llm-memex import conversations.json                   # auto-detect format
llm-memex import chatgpt-export-data.zip              # ChatGPT export: zip or its unpacked folder
llm-memex import ~/.claude/projects/ -r               # recursive directory import
llm-memex import ~/.codex                             # Codex CLI: its sessions/ and archived_sessions/ trees (threads assembled across files; autodetect picks codex_full)
llm-memex import ~/.codex/sessions/                   # or one tree (each thread still assembled from both)
llm-memex import ~/.claude/history.jsonl              # Claude Code prompt history (user side only)
llm-memex import ~/.config/Code/User                  # VS Code Copilot Chat sessions
llm-memex import file.json --format openai            # force format
llm-memex show                                        # list conversations
llm-memex show <id>                                   # view conversation
llm-memex show --search "topic"                       # FTS search
llm-memex export output.md --format markdown
llm-memex export ./site --format html                 # self-contained SPA directory
llm-memex export ./archive --format longecho --owner "Name"   # longecho archive folder (README, data/, text/, site/)
llm-memex export ./archive --format arkiv             # JSONL + schema.yaml
llm-memex import --list-formats                       # discover importers
llm-memex export --list-formats                       # discover exporters
llm-memex migrate --db <name> --dry-run               # pending heavy migrations (v8 -> v9) and the space they need
llm-memex migrate --db <name>                         # snapshot to <db>/backups/, then migrate; never from cron

# Scripts
llm-memex run --list
llm-memex run redact --words "word1,word2" --level word --apply
llm-memex run redact --pattern-file api_keys.txt --level word --apply
llm-memex run enrich_trivial --apply
llm-memex run note add --conv <id> "annotation text" --apply
llm-memex run note list --conv <id>
llm-memex run note search "query"

# MCP server
llm-memex mcp

# Daily agent backup (PROPOSED, not installed; the cron job still runs
# ~/.memex/backup-claude-code.sh). With no overrides it reads the real
# ~/.claude, ~/.codex and ~/.gemini and WRITES THE LIVE ~/.memex databases.
# To try it, point HOME at a scratch directory first: give it a
# .memex/config.yaml whose database paths lie inside it and small copied
# sources, as tests/llm_memex/test_backup_script.py does (and unset any
# CODEX_HOME/CLAUDE_HOME/AGY_HOME/COPILOT_SRC your shell exports):
scratch=$(mktemp -d)   # then fill $scratch/.memex/config.yaml and sources
HOME=$scratch MEMEX_CONFIG=$scratch/.memex/config.yaml TMPDIR=$scratch \
  LLM_MEMEX=/path/to/llm-memex-of-this-checkout scripts/backup-agents.sh
```

## Architecture

**Package structure:**
```
llm_memex/
  __init__.py          # version (single source of truth; pyproject.toml reads it dynamically)
  __main__.py          # python -m llm_memex
  models.py            # ContentBlock, Message, Conversation (tree)
  db.py                # Database (raw sqlite3, WAL, FTS5, migrations, schema v9; opening migrates to v8)
  ingest.py            # Import policy: unchanged checks, skip before parse, folds, parent rules, ownership (C21)
  config.py            # YAML config, DatabaseRegistry (multi-database support)
  mcp.py               # MCP server on the official SDK (20 tools, 21 with sql_write; 2 resources): argument checks and error mapping
  read.py              # Read-side queries behind the MCP tools (search, context, list_conversations, stats, import status, cursors)
  records.py           # Record kinds (RECORD_KINDS) and URI resolution across databases (get_record, resolve/write order)
  schema_info.py       # get_schema (C14): DDL and columns from the database, meanings from COLUMN_NOTES/TABLE_NOTES
  marginalia.py        # Notes as records (llm-memex://marginalia/<id>): archive/restore, hard delete with tombstones, export payload, merge_notes
  assets.py            # Asset resolution, copying, media markdown rendering
  cli.py               # argparse CLI (import, export, show, mcp, run, migrate)
  scripts/
    __init__.py          # Discovery + runner utilities
    enrich_trivial.py    # Bulk-enrich trivial conversations
    redact.py            # Content redaction (word/message/conversation level)
    note.py              # Marginalia: add/list/search/archive/restore/delete notes (delete: marginalia.hard_delete, --force for replies)
    patterns/            # Built-in regex pattern files
  importers/           # Convention-based: detect() + import_path(); optional iter_items() (see Gotchas)
    _claude_code_common.py  # Shared helpers for Claude Code importers
    agy.py                  # Antigravity CLI transcripts (full fidelity; agy-transcript-full/1 and agy-transcript/1)
    openai.py, anthropic.py, gemini.py
    claude_code.py          # Claude Code JSONL (conversation_only mode)
    claude_code_full.py     # Claude Code JSONL (full fidelity: tool_use, thinking, tool_result)
    codex.py                # Codex CLI rollout JSONL (conversation_only; layouts codex-rollout/1 and /2)
    codex_full.py           # Codex CLI, full fidelity (codex.import_path(full=True): tool calls, reasoning summaries, agent messages)
    claude_code_history.py  # ~/.claude/history.jsonl prompts (prompt_history; claude-code-history/1 and /2)
    copilot_chat.py         # VS Code Copilot Chat sessions (conversation_only; vscode-chat-session/1 and /2)
    arkiv.py                # llm-memex arkiv bundles (round-trip from the SPA's "download arkiv"; `--merge`; REPLACES_EXISTING = False)
  exporters/           # Convention-based: export()
    markdown.py, json_export.py, arkiv_export.py
    html.py              # HTML SPA exporter (directory: index.html + DB + assets); READS_DATABASE
    html_template.py     # Assembles the viewer from spa/ and inlines it into index.html (get_template)
    spa/                 # Viewer source as package data: variables/layout/components .css, structure.html, core/ui/notes/chat/settings/viewer_helpers .js
    _snapshot.py         # Publication: take_snapshot (fresh DB from the PUBLICATION_SCHEMA allowlist), check_destination, copy_retained_assets, gzip_file
    longecho.py          # longecho archive exporter (README, SHA256SUMS, data/, text/, site/); READS_DATABASE
    _longecho_text.py    # Per-conversation Markdown (text/) and index.md
    _longecho_site.py    # file://-safe viewer: sql.js and DB chunks as script files
    _longecho_docs.py    # README rendering, SHA256SUMS, safe re-export (ownership stamp)
scripts/backup-agents.sh # (repo root) proposed daily backup of every agent source; see its header
```

**Key design decisions:**
- Raw sqlite3 (no ORM): WAL mode, FTS5, PRAGMA query_only for read-only
- Content blocks as plain dicts with "type" key, not classes
- Conversation trees: Dict[str, Message] with parent_id links, _children index
- Convention-based plugins: importers have `detect()` + `import_path()`, exporters have `export()`, scripts have `register_args()` + `run()`. User overrides in `~/.memex/{importers,exporters,scripts}/`. Built-in importers and exporters are imported by module name (`importlib.import_module`), user plugins from their files; a module that fails to load is reported on stderr (`Warning: could not load plugin <path>: <error>`) and skipped. A script that returns `{"error": ...}` makes `run` exit 1
- Official MCP Python SDK (`mcp>=1.10,<2`, `mcp.server.fastmcp`) with a lifespan for the DB lifecycle; `arkiv>=0.4.2` (`arkiv.kit` for bounded read-only SQL, FTS literals and URIs). The wire format keeps fastmcp 2's shape (one JSON text block plus `structuredContent`, boxed `{"result": ...}` where a tool returns object-or-text)
- Cursor-based keyset pagination (base64-encoded updated_at + id)
- Schema versioning: `schema_version` table. `MIGRATIONS` (cheap, run on open, up to `OPEN_SCHEMA_VERSION` = 8) and `EXPLICIT_MIGRATIONS` (heavy, run only by `llm-memex migrate`, up to `SCHEMA_VERSION` = 9). A fresh database starts at v9. Code works on v8 and v9 (`Database.schema_version` picks the FTS delete path). Cheap additive steps (`_ADDITIVE_COLUMNS`, `_ADDITIVE_SQL`: ADD COLUMN, CREATE INDEX/TABLE IF NOT EXISTS) run on every writable open; a read-only open works without them
- Multi-database YAML config (`~/.memex/config.yaml`). `execute_sql` is always read-only. `sql_write: true` (or `MEMEX_SQL_WRITE=true`) registers a separate `execute_sql_write` tool; a per-database `readonly: true` disables every write, structured tools included. The structured write tools are `update_conversations`, `append_message`, `add_marginalia` (alias `add_note`), `update_marginalia`, `archive_record` and `restore_record`. Other config keys the server reads: `resolve_order` (where `get_record` looks first), `write_order` (where a new note goes) and `sql_limits` (`default_limit`, `max_limit`, `max_bytes`, `deadline_s` for `execute_sql`)
- pyproject.toml version is dynamic from `llm_memex.__version__`

## Database Schema (v9)

Schema migrations: v1→v2 (enrichments, provenance) → v3 (parent_conversation_id) → v4 (notes, notes_fts) → v5 (edges, marginalia v2) → v6 (drop trails, moved to memex federation layer) → v7 (drop edges, also moved to memex federation layer) → v8 (`provenance.source_format`) → v9 (explicit: index `messages_fts_content_ids` on the FTS5 content table's id columns, backfill `modified_at` from `updated_at`).

`llm-memex migrate --db X` reads the schema version through a `mode=ro` connection (`peek_schema_version`), checks free space (snapshot size + a quarter + 100 MiB), writes a backup-API snapshot through a read-only connection (`snapshot_file`) before anything opens the database writable (a writable open already adds the additive columns and, on a database older than v8, runs the implicit steps), then to `<db>/backups/conversations-pre-v9-<UTC stamp>.db` (`journal_mode=DELETE`, `quick_check`ed, renamed into place), opens it, runs each step in one transaction and checkpoints the WAL. `--dry-run` lists the steps and never opens the database writable, `--backup-dir` moves the snapshot, `--no-backup` skips it. Run it by hand, outside the backup cron.

**Core tables:**
- `conversations`: PK `id`, boolean timestamps `starred_at`/`pinned_at`/`archived_at` (NULL=false, DATETIME=true), self-referential `parent_conversation_id`. Authored state a re-import keeps (additive columns): `title_user`, `metadata_user` (JSON), `tags_removed` (JSON list). `modified_at` (C17 form, UTC, indexed): last local change, the C16 change cursor
- `tombstones`: `(uri PK, kind, deleted_at)`, one row per hard-deleted conversation or note (`llm-memex://conversation/<id>`, `llm-memex://marginalia/<id>`; `%` and `#` escaped). Every writable open creates the table. `Database.delete_conversation`/`delete_note` and `marginalia.hard_delete` (which also deletes replies, each with its own tombstone) write it in the delete's transaction
- `messages`: composite PK `(conversation_id, id)`, tree via `parent_id`, content as JSON array of content blocks
- `tags`: PK `(conversation_id, tag)`
- `enrichments`: PK `(conversation_id, type, value)`, types: summary|topic|importance|excerpt, sources: user|claude|heuristic
- `provenance`: PK `(conversation_id, source_type)`, tracks import origin: `source_file`, `source_id`, `importer_version` (`<importer>@<IMPORTER_REVISION>`), `source_format` (the on-disk layout parsed, e.g. `claude-code-jsonl/1`, `codex-rollout/2`), `source_hash`, `source_fingerprint` (additive: `stat1:<sha256>` of the source files' path, size and mtime)
- `notes` (marginalia): record kind `marginalia` (`llm-memex://marginalia/<id>`; alias kind `note`). Polymorphic `target_kind` ('message' or 'conversation'), FK with `ON DELETE SET NULL` (orphan survival). Marginalia v2 fields: `kind` (default 'freeform'), `anchor_start`/`anchor_end` (character offsets), `anchor_hash` (drift detection), `parent_note_id` (threaded replies, CASCADE delete). `archived_at` (C17 form, UTC; the soft delete) is not in `SCHEMA_SQL`: `marginalia.ensure_archived_column` adds it when the MCP server starts on a writable database, or when a merge brings an archived note; every note read tolerates its absence. `updated_at` is the notes' change cursor

**FTS5 virtual tables:**
- `messages_fts`: columns `conversation_id` (UNINDEXED), `message_id` (UNINDEXED), `text`. Porter + unicode61 tokenizer. FTS5 stores the ids in `messages_fts_content` (`id`, `c0`, `c1`, `c2`); v9 indexes `(c0, c1)` there, so deleting a conversation's rows looks the rowids up by key instead of scanning the table. FTS5 maintains the index; dropping `messages_fts` drops it
- `notes_fts`: columns `note_id` (UNINDEXED), `conversation_id` (UNINDEXED), `message_id` (UNINDEXED), `text`

## MCP Tools

`llm-memex mcp` serves the memex contract v2 surface (`memex/docs/contract.md`); the README lists every tool with its bounds. In short:

- Read: `get_schema` (C14, `schema_info.describe`), `get_record(uri)` (across every database; `#msg=` and `#msg-a-b` fragments add a `segment`), `get_record_kinds` (C11, from `records.RECORD_KINDS`, with each kind's `updated_column`), `execute_sql` (read-only, `arkiv.kit.sql.run_readonly`), `search` (bm25, ANDed literal words with an OR fallback, `raw_fts=true` for FTS5 syntax), `get_context`, `list_conversations`, `get_conversation` (paged reader), `list_marginalia`, `get_stats`, `get_import_status`, `list_changes` (C16; wraps `Database.list_changes`)
- Write (refused on a `readonly: true` database): `update_conversations`, `append_message`, `add_marginalia`, `update_marginalia`, `archive_record`/`restore_record` (soft delete of conversations and notes), and `execute_sql_write` only with `sql_write`
- Deprecated aliases, kept for one release: `get_conversations` (use `list_conversations` or `search`) and `add_note` (use `add_marginalia`)
- Hard delete over MCP: notes only, and only when the server runs with `LLM_MEMEX_MCP_HARD_DELETE=1` (`archive_record(uri, hard=true)`); otherwise the error names the CLI command (`llm-memex run note delete <id> --db <name> --apply`). Conversations are never hard-deleted over MCP

**Resources:** `llm-memex://schema` (DDL text from `Database.get_schema`, relationships, FTS5 and time docs), `llm-memex://databases` (per database `Database.get_statistics()` plus `primary`)

Every tool except `get_record_kinds` accepts an optional `db` parameter for multi-database targeting.

### Reading notes via execute_sql

```sql
-- Notes for a conversation
SELECT id, target_kind, message_id, text, kind, created_at FROM notes
WHERE conversation_id = ? ORDER BY created_at

-- FTS search across notes
SELECT n.* FROM notes_fts f JOIN notes n ON n.id = f.note_id
WHERE notes_fts MATCH 'query'
```

## Testing

- Tests in `tests/llm_memex/`, one `test_<module>.py` per module (`test_ingest.py`: skip before parse, one transaction per conversation, FTS v9 and `migrate` (snapshot order, dry run), ownership and pre-mark redactions, the `import --merge` note rules, tombstones, `list_changes`, UTC and `utc_since`, the publication leak guard `TestAuthoredStateInPublications`), `test_mcp_contract.py` (the contract v2 surface over the wire), `test_note_roundtrip.py` (`marginalia.merge_notes`), `test_publication_sentinels.py` (nothing unlisted reaches a publication), plus `test_integration.py`, `test_arkiv_roundtrip.py` (export → SPA-shaped arkiv → `--merge`), `test_html_snapshot.py` (published-snapshot privacy) and `test_backup_script.py` (runs `scripts/backup-agents.sh` against a scratch HOME)
- `conftest.py` has an autouse fixture (`_isolated_home`) that points `HOME` and `MEMEX_CONFIG` at an empty scratch directory for every test, so nothing reads the live `~/.memex/config.yaml` or executes `~/.memex/importers`; subprocesses inherit it
- `test_cli.py` runs the CLI in-process through `_run_cli` (a `subprocess.run` look-alike that captures stdout, stderr and importer log lines), so coverage sees `_cmd_import`
- `pytest.ini` takes precedence over `[tool.pytest.ini_options]` in `pyproject.toml`, so pytest ignores the pyproject section (including its `asyncio_mode`). Change test config in `pytest.ini`
- `conftest.py` also provides the `tmp_db_path` fixture
- Server tests build `create_server(db=..., sql_write=..., registry=...)`: `db` for one database, `registry` for several; `sql_write` only adds `execute_sql_write`. Structured write tools work on any writable `Database`; test their refusal path with `Database(path, readonly=True)`
- `test_mcp.py`'s `_get_tool_fn(server, name)` takes a tool's function from the SDK's tool manager (`server._tool_manager._tools[name].fn`) for direct calls; `test_mcp_contract.py`'s `one(server, name, args)` and `fails(...)` go through the wire format instead
- Coverage is enabled by default in `pytest.ini`

## HTML SPA Export

The HTML exporter outputs a self-contained directory (`index.html` + `conversations.db[.gz]` + `assets/`):

- **Publication pipeline** (helpers in `exporters/_snapshot.py`, used by `html.py` and `longecho.py`): `take_snapshot` builds a fresh database holding exactly `PUBLICATION_SCHEMA` (an allowlist of tables and columns, contract C20), filled from one read transaction over a `mode=ro` connection to the live file (consistent while an import writes; the user's connection is never touched or checkpointed). Nothing is copied and then deleted, so a table, column or metadata key the exporter does not name never travels: no FTS5 tables, tombstones, `tags_removed`, `title_user`/`metadata_user` (their values are already in `title`/`metadata`), `modified_at`, import fingerprints or `provenance.source_file`. It leaves out archived conversations and notes (unless `include_archived`), sensitive conversations and their descendants, the content of sensitive messages and the notes on them (unless `include_sensitive`), the redact script's `original_content` enrichments, and metadata keys outside `PUBLIC_CONVERSATION_METADATA`/`PUBLIC_MESSAGE_METADATA` (unless `include_host_paths`); `--no-notes` empties (does not drop) `notes`; `journal_mode=DELETE` → `copy_retained_assets` copies only the media referenced by the retained messages (walking nested content blocks, confined to `assets/`), never the whole sibling directory → optional gzip. Export refuses a destination that aliases the source DB or overlaps its `assets/`, and html refuses a non-empty folder that is not an earlier llm-memex HTML export. `TestAuthoredStateInPublications` (`test_ingest.py`) and `test_publication_sentinels.py` plant private values and check that none arrives

- **longecho export** (`--format longecho`, `exporters/longecho.py`): a longecho-compliant folder from one database (`README.md`, `SHA256SUMS`, `data/{conversations.db,arkiv/,assets/}`, `text/` Markdown per conversation plus `index.md`, `site/` viewer). Every part is built from the same projected snapshot as the HTML export, one conversation at a time, so privacy filters (archived, sensitive, `--no-notes`) hold everywhere and memory stays bounded. The viewer opens from `file://`: sql.js and the DB (gzipped, split into 16 MiB chunks) are loaded as script files rather than `fetch`ed, under a stricter CSP (`file:` allowed in `img-src`/`media-src` for local media; remote media becomes links, no network). An archive whose projected DB exceeds 1 GiB gets `data/` and `text/` but no DB chunks. Re-export safety: both READMEs carry `generator: llm-memex longecho <version>`; a folder without the stamp is refused, and only files the previous export listed in `SHA256SUMS` are replaced or removed (hand-added files survive, except under `data/arkiv/` and `data/assets/`, which are rewritten whole: unlisted content there is refused). Build then swap: every refusal (stamp, foreign content, planted symlinks, a new file landing on an unlisted one) is decided before anything is deleted; the new export is built whole in `<dest>/.llm-memex-staging-*` (inside the destination, so moves are same-filesystem renames), and only then `clear_destination` removes the old listed files (keeping the old stamped README) and the new files are renamed in, README first, `SHA256SUMS` last. A failed build leaves the previous export byte for byte (a failed first export leaves no folder). A failure during the swap lists what was moved in `SHA256SUMS` before re-raising, so the next run replaces it; only a hard kill in that seconds-long window leaves a stamped README without `SHA256SUMS` (refused as interrupted). A killed build leaves a staging folder, which the next run removes (and which does not make an empty destination look foreign). Free space needed: about 3x the database (temp snapshot in `$TMPDIR` + the new `data/` + `text/`) plus the previous export, which stays until the swap
- **Template architecture**: the viewer's source is package data in `exporters/spa/` (`variables.css`, `layout.css`, `components.css`, `structure.html`, `core.js`, `ui.js`, `notes.js`, `chat.js`, `settings.js`, `viewer_helpers.js`). `get_template(schema_ddl)` reads each once and inlines it through `_css_variables()`, `_css_layout()`, `_css_components()`, `_html_structure()`, `_js_core()`, `_js_ui()`, `_js_notes()`, `_js_chat(schema_ddl)`, `_js_settings()`; a `/*@spa:<name>@*/` marker in a file takes an option-dependent fragment, and a marker set that does not match raises
- **Light/dark mode**: `data-theme` attribute on `<html>`, defaults to OS preference, manual toggle saved to localStorage
- **Librarian chat**: agentic tool-use loop (streaming first round, non-streaming for tool rounds, max 5 rounds). SQL guard rejects non-SELECT/EXPLAIN + `getRowsModified` runtime check
- **Notes UI**: pencil icons on messages/headers, inline composer, edit/delete, persisted in sql.js in-memory DB. Delete archives the row (`archived_at`, `updated_at` set), so the arkiv download carries the deletion and `import --merge` archives the stored note. Pre-v4 archives work: `ensureNotesTable()` creates a missing `notes` table and adds a missing `archived_at`
- **`?db=`**: the viewer loads a `?db=` URL only when it resolves to the page's own origin (for a `file://` page, the same folder tree), so a crafted link cannot feed it a foreign database on the origin where the reader's API key lives
- **Security**: a restrictive `Content-Security-Policy` meta tag (`object-src 'none'`, `base-uri 'none'`, `frame-ancestors 'none'`, `form-action 'none'`; it intentionally omits `script-src` so the vendored offline `file://` bundle still loads `sql-wasm.js`), `escAttr()` for attribute escaping, `safeMediaUrl()` allowlist (blocks javascript:/vbscript:), URL validation in renderMarkdown, and `rel="noopener noreferrer"` on outbound links
- **Chat config (no default endpoint)**: ships with no API endpoint configured; chat is disabled until the reader sets an endpoint and key in Settings (`isChatConfigured()` requires a non-empty `llm_memex_endpoint` in localStorage). With chat off, the librarian input is inert and a conversation-mode composer saves its text as a marginalia note instead of calling an LLM. The reader supplies their own key (sent as `x-api-key` for Anthropic or `Authorization: Bearer` for OpenAI-compatible); nothing is injected server-side. This is the C6e / convention #9 security-by-default contract.

## Gotchas

- `Database(path)` takes a **directory** path (creates `conversations.db` inside it), except for `:memory:`
- `READS_DATABASE`: an exporter module may set `READS_DATABASE = True` (html and longecho do). `_cmd_export` then skips loading conversations and calls `export([], path, db_path=..., db=..., include_notes=..., include_archived=..., include_sensitive=..., owner=...)`, printing the returned count (the conversations in the published snapshot). A `ValueError` from any exporter is shown as `Error: <message>` with exit 1. `--owner` is only used by longecho
- `Database(path, readonly=True)` installs a sqlite3 **authorizer** (`_authorize`, gated by `_WRITE_ACTIONS`) in addition to `PRAGMA query_only`. The authorizer denies all write actions, `ATTACH`/`DETACH` (so agent SQL cannot reach sibling DB files), and any attempt to flip `query_only` back off. This is strictly stronger than `query_only` alone, which agent-supplied SQL can otherwise turn off to regain write access. Writes on a readonly connection raise `sqlite3.DatabaseError: not authorized`
- MCP `execute_sql` runs `arkiv.kit.sql.run_readonly` on the database file through its own read-only connection, never on `self.conn`, so agent SQL cannot change connection state the structured writes rely on (`PRAGMA foreign_keys=OFF`). It refuses writes, `ATTACH`, setting PRAGMAs and `PRAGMA database_list` (the kit refuses that pragma from its D3 fix on; with an older kit `mcp.py` refuses it itself, by name outside literals and comments). `execute_sql_write` (only with `sql_write`) goes through `Database.execute_agent_sql(..., allow_writes=True)`. An in-memory `Database` cannot be reopened read-only, so agent SQL on a writable `:memory:` DB raises `ValueError`
- `_auto_import` prefers `claude_code_full` over `claude_code`, and `codex_full` over `codex`, when both detect the same file
- `get_all_paths()` is iterative (not recursive) to handle 1000+ message chains. `Conversation.add_message` keeps membership sets beside `root_ids` and `_children` (O(1) per message); reset a conversation's tree with `clear_messages()`, not by assigning the private fields
- FTS queries sanitize via `_sanitize_fts_query()` (strips quotes, OR-joins tokens); LIKE fallback uses `_escape_like()`. Raw FTS5 (agent `execute_sql`) is different: `MATCH 'a b'` is an implicit AND; the schema resource says so
- FTS conversation filters (`query_conversations`, the deprecated `get_conversations` MCP tool, which quotes each word as a literal with `arkiv.kit.fts.fts_literal`) match via a correlated subquery (`c.id IN (SELECT DISTINCT conversation_id FROM messages_fts WHERE messages_fts MATCH ?)`) rather than materializing a capped id list. This avoids both the old silent `LIMIT 1000` truncation (newest matches were being dropped) and the host-parameter explosion of an `IN (?, ?, ...)` list
- `execute_sql` is bounded (contract C12, the `arkiv.kit` defaults): 500 rows by default, at most 5000 (`limit`), 256 KiB of result, 5 s; the result says `truncated` and `reason` instead of failing. A `sql_limits` mapping in the config changes the bounds. BLOBs come back as `{"$blob": <length>}`. `execute_sql_write` keeps the older bounds: `_SQL_WRITE_TIMEOUT_SECONDS` (30 s; a SQLite progress handler interrupts the statement and an interrupted write is rolled back) and `_SQL_WRITE_MAX_BYTES` (4 MiB of estimated JSON), raising `QueryLimitError`, reported as a ToolError. A tool call runs on the server's event loop, so without the deadline one recursive CTE froze every tool
- `Database.get_schema()` (the `llm-memex://schema` resource) filters out FTS5 shadow tables (and their indexes, such as `messages_fts_content_ids`) and `schema_version`. The `get_schema` tool is `schema_info.describe`: also derived from `sqlite_master`, with each column's zone, soft-delete and change-cursor marks from `COLUMN_NOTES`; a column it documents must exist (`test_read.py`), and a set time's zone follows `schema_version.utc_since`
- `save_conversation` upserts the row in place (`INSERT ... ON CONFLICT(id) DO UPDATE`), then rewrites the messages and their `messages_fts` rows. Enrichments are left alone; of provenance it replaces only the row for this import's `source_type` (other sources' rows keep their data, with `source_hash`/`source_fingerprint` cleared so they re-read). Tags are not cleared (importer tags are added with `INSERT OR IGNORE`, except those in `tags_removed`), and user-owned columns are kept when the importer supplies NULL (`starred_at`, `pinned_at`, `archived_at` via COALESCE; `sensitive` via MAX, so a re-import never clears it); a stored `summary` wins over an importer's. It deliberately avoids `INSERT OR REPLACE`, which deletes-then-reinserts the conversation row and so would fire `ON DELETE SET NULL`/CASCADE on anything referencing it (notes, and the self-referential `parent_conversation_id`). Notes are never deleted here and survive via `ON DELETE SET NULL`
- **Authored data survives re-import (C21, `ingest.py` `OwnedState`/`apply_owned_state`, applied inside `save_conversation` so every path keeps it):** a title or metadata keys set through `update_conversation` (also stored in `title_user`/`metadata_user`) win over the importer's; importer tags the user removed stay removed; a message the user appended (`metadata.origin = "user"`, also set on messages the arkiv/SPA `--merge` adds to an existing conversation; a platform importer's `--merge` does not mark them) is kept when the source lacks it; a message whose content was replaced (`update_message_content`: edits and `run redact`, `metadata.content_edited_at`) keeps that content, so the FTS index never sees the source text again. Redactions from before these marks count too: a message named by an `original_content` enrichment (the redact script's undo copy) is treated as edited, and a stored title containing `[REDACTED]` as the user's. `update_conversation` no longer touches `updated_at` (the source's last activity); it sets `modified_at`
- **Hard deletes leave tombstones (C16).** `delete_conversation` and `delete_note` write a `tombstones` row. An import skips a tombstoned conversation and says so on stderr; `--force` brings it back and clears the tombstone. `Database.list_changes(since, limit, cursor)` returns `{upserts, tombstones, next_cursor, has_more}` ordered by (time, uri), `limit` clamped to 1..5000; marginalia are not listed yet (their `updated_at` is the legacy form). On a database without the cursor (a read-only open of one no writable connection of this version has opened) it raises `ChangesUnavailable`: fall back to full discovery (C16). The MCP `list_changes` tool wraps it and reports `ChangesUnavailable` as a tool error
- **Times are UTC.** Every time llm-memex sets is UTC: `_utcnow()` for the legacy `YYYY-MM-DD HH:MM:SS` columns (flags, notes, enrichments, `imported_at`), `utc_stamp()` for C17 `YYYY-MM-DDTHH:MM:SS.ffffffZ` (`modified_at`, `deleted_at`; `marginalia.utc_now()` for `notes.archived_at`). `_fmt_dt` converts an aware time to UTC first. Rows written before this change hold local times (converting them is open question Q12). The first writable open by this version stamps `schema_version.utc_since` (C17 form, once), and `get_schema` quotes it as the boundary between the two. Importers fall back to message times, then `utc_now()`, for a conversation without times (`settle_times`), so re-imports are stable
- Importers set `conv.metadata["_provenance"]`. CLI pops it before save, writes to provenance table after (CASCADE-safe). Keys it reads but never stores: `keep_missing_messages`, `copy_assets`, and `unreadable_parts` (`{message id: n}`: parts the importer could not read because their side source is gone; `claude_code_history` sets it for pastes whose `paste-cache` file was cleaned, and `_save_convs` then keeps the stored blocks when they are the incoming blocks plus at most *n* more, in order)
- The arkiv importer carries notes on side channels (`msg.metadata["_arkiv_notes"]`, `conv.metadata["_arkiv_conversation_notes"]`). `ingest.take_arkiv_notes` pops them before any save or merge, keeping every note field the bundle carries (`NOTE_FIELDS` = `marginalia.EXPORT_FIELDS`: times, kind, anchors, `parent_note_id`, `archived_at`), and `ingest.merge_arkiv_notes` writes them after, in every mode, in the conversation's transaction, so no stored metadata key starts with `_arkiv`. `merge_arkiv_notes` is the one path from an import to `notes`; it calls `marginalia.merge_notes` (C21; `Database.merge_notes` delegates to it too): a new note keeps every field (times normalized to the legacy form, UTC, whole seconds; parents before replies; a reply whose parent is nowhere is kept top-level), a known note changes only for a later `updated_at`, an incoming `archived_at` archives the note when it wins (a new note that arrives archived is stored archived, or skipped if the column cannot be added, never live), nothing is restored, and a tombstoned note stays deleted. Inside `Database.transaction()` marginalia commits nothing itself and caches the `notes.archived_at` column only outside a transaction (a rolled-back import also rolls back the `ALTER`)
- **Lossy importers never replace silently.** An importer module may set `REPLACES_EXISTING = False` and `LOSSY_COPY` (what the copy lacks; arkiv: text only, no tool calls, media, enrichments or provenance). Without `--merge` or `--force`, `refuse_lossy_overwrite` raises `ImportRefused` before writing anything when any of its conversations already exist; `import -r` skips that file with a warning and exits 1. arkiv honors a record's `metadata.parent_id` (null for a root) when present, else chains records in time order; times keep their offsets
- **`--db` resolution** (`_resolve_db_path`, `_db_path`): a config name, else a path. A bare name (no separator, not starting with `~` or `.`) that is neither configured nor an existing directory is an error, not a new database in the cwd (under cron with a broken config the backup would have written to `$HOME/<name>/`). The default (no `--db`) is the config's primary, else `MEMEX_DATABASE_PATH`, else `~/.memex/default`; those last two are always paths. `_load_cli_config` caches per (path, mtime)
- **Unknown CLI arguments are errors** for every command except `run`: `main()` keeps `parse_known_args` so `run <script> ... --apply --db X` works (leftovers go to the script's own parser), but any other command with leftovers exits 2. `_cmd_import` discovers importers once and passes the table down (`_auto_import_with_module(..., importers=...)`)
- **Skip before parse; one conversation at a time.** An importer may define `iter_items(path)` yielding `Item(id, load, source_type, fingerprint, parent_id)` (`codex`, `codex_full`, `claude_code`, `claude_code_full`, `agy`; helpers `stat_fingerprint`, `parents_first`, `link_batch_parents`, `load_all` in `importers/__init__.py`). `ingest.import_items` skips an item whose stored `provenance.source_fingerprint` and `importer_version` match without calling `load()` ("N unchanged source(s) skipped without parsing"), loads and saves the rest one at a time, and links subagents to parents stored earlier (`link_existing_parent`, with a cycle guard). Each conversation is saved in its own transaction (`Database.transaction()` nests; `import_session()` sets `synchronous=NORMAL`, `busy_timeout=60000`, `wal_autocheckpoint=10000` for the import). `--force` re-reads everything. Synthetic 3,300 Claude Code sessions: first import 76 s / 263 MB peak RSS before, 37 s / 34 MB after; unchanged re-run 4.6 s / 263 MB before, under 1 s / 32 MB after
- **Importer revisions and source hashes.** Every built-in importer declares an integer `IMPORTER_REVISION`; `_run_import_path` stamps `importer_version = "<name>@<rev>"` into provenance. `Database.conversation_unchanged` treats a stored older revision (or NULL, from before v8) or a differing `provenance.source_hash` (when supplied by the importer) as changed, so bumping the constant or editing a source file in place with the same size/timestamp triggers a re-import. When an importer sets `_provenance["keep_missing_messages"]` (`openai`, `agy`, `claude_code_full`, `codex_full`), `_keep_missing_messages` preserves stored messages absent from shorter snapshots, prevents truncated reads from downgrading untruncated stored messages, and keeps conversation timestamps monotonic. Parents (`_keep_stored_parent`): the incoming parent wins when it and the stored parent are both in the incoming read (so an importer fix can correct the tree, and a parent change counts as a change); the stored parent stays when the incoming parent is None or absent (truncated snapshot) or the stored parent is a message the source no longer delivers (openai layout /2 re-links around omitted nodes). A mix that would close a cycle reverts the incoming parents on that loop to the stored ones (`_undo_parent_cycles`, linear in the thread length). A user plugin with no `IMPORTER_REVISION` keeps the plain timestamp/message-count check
- `agy` reads Antigravity CLI transcripts under `<root>/brain/<uuid>/.system_generated/logs/{transcript_full.jsonl,transcript.jsonl}` (accepting root, `brain`, session/logs dirs, or a single transcript file; preferring `transcript_full.jsonl` and never importing both for one UUID). Reads optional `<root>/conversation_summaries.db` strictly read-only for titles, parent links (`metadata.parent_conversation_id` always kept; `parent_conversation_id` FK set when parent is present, parents ordered first), `agent_name`, `nesting_depth`, `project_id`, `workspace_uris`, and `step_count`. Preserves every valid line in original file order with stable unique IDs (disambiguating repeated/out-of-order `step_index` with `~N`), tool call arguments, media URIs (without fetching or copying assets), thinking, token counts, timestamps, source/type/status, and unknown fields (`metadata.extra`). Logs only counts, never payloads
- **Source layouts are recognized by structure, never by client version.** An importer that reads several on-disk layouts picks the parser from the records' shape and records the layout in `_provenance["source_format"]`. Within a layout, unknown record types are counted and skipped, never fatal, so a client update adds a count to the import summary instead of breaking the daily backup
- Claude Code conversations carry session context in metadata: `cwd` and `git_branch` (first seen: where the session started), `client_version` (last seen). Query with `json_extract(metadata, '$.cwd')`
- Two Claude Code importers share `_claude_code_common.py`: `claude_code` (conversation_only, strips tool use/thinking) and `claude_code_full` (full fidelity). Both use `source="claude_code"`, differentiated by `importer_mode` metadata and provenance `source_type`
- `codex_full` is `codex.import_path(path, full=True)`: same threads, ids and branches (the conversation-only messages are a subset), plus one message per record for `function_call`/`custom_tool_call` (assistant `tool_use`, id = `call_id`, `namespace` kept, string arguments parsed to a dict or kept as `{"arguments": raw}`, custom-tool text as `{"input": ...}`), their outputs (user-role `tool_result`), readable `reasoning` summaries (`thinking`; encrypted-only reasoning, ~99% of it, is counted) and `agent_message` (user-role, `metadata.agent_author`/`agent_recipient`; always inbound on record). Assistant messages keep `metadata.phase`. Agent messages never become the title. The daily backup imports it into `~/.memex/codex_full` (about 20 GB for about 3,200 threads in 2026-12, once `.jsonl.zst` segments were read). Through `iter_items` it loads and saves one thread at a time (it used to hold the whole import; system memory rose by about 20 GB during the codex_full phase of the 2026-12 daily runs). Lines are decoded with one module-level `JSONDecoder(strict=False)`; a `.jsonl.zst` header read while grouping rollouts is reused by `_load_segments`, so each compressed file spawns `zstd` twice (header, body)
- `codex` imports only `response_item` messages (user/assistant). `event_msg` is a UI event stream that repeats the transcript (read only for its record of submitted user messages), and `developer` messages are instructions. A user text part is client-generated context when it has the block shape (optional heading line, `<name ...>` + newline, balanced `</name>` at the end: covers environment, AGENTS.md, plugin hints) AND, where the segment has a UI user stream, it is absent from it (so wrapped answers to agent questions stay). Records are streamed: rollout files reach 2 GB
- `codex` split threads: a thread spanning several rollout files is one conversation. A later file's opening `session_meta` ordinal is a fork point (its records reuse ordinals with different content), so it becomes a branch parented on the last message before the fork; message ids are `<thread>:<segment session_meta timestamp>:o<ordinal>` (or `l<line>` without ordinals). Importing the Codex home reads exactly its `sessions/` and `archived_sessions/` trees; importing one file or a subdirectory still assembles each thread from every segment under the Codex home, so a partial import never replaces a thread with part of itself. One failing thread is logged and skipped, never fatal to the batch. `save_conversation` keeps an existing `parent_conversation_id` when the importer supplies NULL (parent file pruned). Subagent threads link to their parent via `parent_conversation_id` only when the parent is in the same import (FK); `metadata.parent_thread_id` always records it. Titles: `session_index.jsonl` name, else first human message, else `Subagent <nickname> (<role>)`
- `openai` reads two layouts, told apart by structure: `openai-export/1` (one `conversations.json`, media as loose files) and `openai-export/2` (`export_manifest.json`, `conversations-NNN.json` shards, media as `<id>.dat` with original names in `conversation_asset_file_names.json`). Layout `/2` omits `system` and `tool` nodes and re-links the tree around them, so the importer sets `_provenance["keep_missing_messages"]`: `_save_convs` folds the stored copy in first, keeping stored messages the export lacks, their parents, and any content whose media was already copied. Without that a re-import deletes those messages (24,471 of them on the 2026-10 export). A platform export's `.zip` is unpacked to a temp dir by `_cmd_import`; arkiv bundles read their own zips
- `claude_code_history` reads the prompt log Claude Code never prunes, so it is the only record of sessions whose transcripts are gone. User messages only. Entries carry `sessionId` from about 2025-11 (layout `/2`, grouped per session, id `history:<sessionId>`); older entries (layout `/1`) are grouped by project and UTC day (id `history:<sha256(project)[:12]>:<date>`). The `history:` prefix keeps these from ever replacing a transcript conversation, whose id is the bare session id; `metadata.session_id` links them. Pasted text follows `display` as extra text blocks, inline or from `paste-cache/<contentHash>.txt` (missing cache files are counted). Several history files in one directory import as a union with exact-duplicate entries dropped (so a backup copy beside the live file cannot overwrite it). Detection looks at the first 10 records, not just the first, and for a directory checks only its top level, so pointing at `~/.claude` does not scan every transcript
- `copilot_chat` reads VS Code's `chatSessions/` and `emptyWindowChatSessions/` dirs (a directory import looks only inside those, since `workspaceStorage` holds other large JSON). Layout `/1` is a `.json` snapshot; `/2` is a `.jsonl` operation log replayed with VS Code's own rules (0 snapshot, 1 set, 2 push with optional truncate `i`, 3 delete); an unknown op kind or a corrupt middle line rejects that session only, a torn last line is dropped. One session can exist as both `<id>.json` and `<id>.jsonl` (and as migrated copies), so sessions are deduplicated by id: latest `lastMessageDate` wins, then the most recently written file (never "most requests": a deleted turn must stay deleted). Importing part of the storage (one file, one workspace) also reads every copy of its sessions under the VS Code `User` dir, like Codex thread assembly. The replay follows JS semantics (`"0"` indexes an array, setting past the end grows it, a truncation length must be a non-negative integer). Response parts: markdown, `inlineReference` (rendered as `` `name` ``) and `markdownVuln` are inline text; any other part is counted and becomes a paragraph break. Workspace comes from the sibling `workspace.json` (`metadata.workspace` URI, plus `cwd` for a local folder). Model is the request's `modelId`, absent before late 2025
- `claude_code_full` imports subagent files from `subagents/` directories with `parent_conversation_id` links; subagent IDs are `{sessionId}:{agentId}` (deterministic); `conversation_only` skips subagents entirely
- FTS5 is NOT trigger-maintained: `messages_fts` is manually updated in `save_conversation`, `append_message`, `update_message_content`, `delete_conversation` (through `_fts_insert`/`_fts_delete`: on v9 by rowid via the ids index, on v8 by column). `notes_fts` is maintained by `add_note`, `update_note`, `delete_note`, and `delete_conversation` (which re-syncs the shadow rows of notes orphaned by `ON DELETE SET NULL` so they no longer point at the deleted conversation)
- HTML SPA search uses `LIKE '%term%'` on raw `messages.content` JSON (no FTS5 in sql.js)
- Redact script scans only `type="text"` content blocks; tool_use/thinking blocks in full-fidelity imports are not scanned
- MCP lifespan resolution: `MEMEX_CONFIG` env var, then `~/.memex/config.yaml`, then fallback to `~/.memex/default`
- The repo's `.mcp.json` registers `llm-memex-lab-rat`: this working tree's code (via the `~/.venvs/memex` editable install) serving the user's **live** `~/.memex/config.yaml` databases. It is how to exercise uncommitted MCP changes against real data, and its structured write tools write to the real archive
- `dev/` (gitignored) holds real ChatGPT/Claude platform exports used as importer sample data. It is private: never commit it, quote it in fixtures, or hand it to an external reviewer
- Enrichment type `original_content` used by redact script is not validated by MCP (DB layer has no type constraints)
- `update_conversations` fails fast on readonly databases before entering the bulk loop
- **`archived_at` is a visible user flag here, not a default read filter (intentional C1 deviation).** Like `starred_at` and `pinned_at`, it is a boolean timestamp (NULL=false, DATETIME=true) the user toggles for organization. Default local reads (`query_conversations`, the `get_conversations` MCP tool, `show`) intentionally include archived conversations so the user can still see and manage them. The soft-delete privacy guarantee is enforced on the *publish/export* paths instead: the HTML and arkiv exporters default to `include_archived=False`, so archived conversations never travel in a published bundle unless the caller explicitly opts in. If a future change wants archived hidden from default reads too, add an `include_archived` flag rather than silently flipping the default.
