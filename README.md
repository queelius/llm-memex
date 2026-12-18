# llm-memex

llm-memex keeps your conversations with AI assistants in one SQLite database on your own disk. It imports ChatGPT, Claude, Gemini, Claude Code, Codex, Antigravity CLI and GitHub Copilot Chat, and serves the archive to LLM agents over MCP.

## Why this exists

A lot of real thinking now happens in these conversations: problems worked through late at night, designs argued over in Claude Code, research threads in ChatGPT. The transcripts sit with several vendors, each with its own export format and retention rule. Claude Code deletes local session files after 30 days unless you change its settings. Vendor "memory" is built from your chats, but it does not show which chat a memory came from, and deleting the chat does not delete the memory.

llm-memex copies those transcripts into a file you own. Each source can be imported again and again: a re-import adds what is new, keeps branches (and, with the full-fidelity importers, tool calls and thinking), and keeps what you changed: titles, tags, edits and redactions. A source that prunes its own files does not take conversations out of the archive. You, or an agent, can then search the archive, read a conversation, and write notes in its margin. The exports (arkiv JSONL, an offline HTML viewer, a longecho folder) are there so the record outlives this tool.

It is one archive in the memex family. It stores and serves conversations only. Links between archives, trails and embeddings belong to the memex federation layer, which reads this archive through the same MCP tools an agent uses. Saving chat logs is not new: SpecStory writes coding-agent sessions to Markdown, and Simon Willison's `llm` CLI logs prompts to SQLite. What this archive adds is a place for those conversations next to your mail, books and notes, under one shared contract.

## Install

```bash
pip install llm-memex
```

For development:
```bash
git clone https://github.com/queelius/llm-memex
cd llm-memex
pip install -e ".[dev]"
```

## Quick Start

**Import conversations:**
```bash
llm-memex import conversations.json          # auto-detects format
llm-memex import ~/.claude/projects/          # directory of Claude Code sessions
llm-memex import ~/.codex                     # Codex CLI sessions and archived sessions
llm-memex import ~/.gemini/antigravity-cli --format agy --db ~/.memex/agy
llm-memex import ~/.claude/history.jsonl      # Claude Code prompt history (survives transcript pruning)
llm-memex import ~/.config/Code/User          # VS Code Copilot Chat sessions
llm-memex import export.json --format openai  # force format
```

**Browse and search:**
```bash
llm-memex show                               # list conversations
llm-memex show <id>                          # view a conversation
llm-memex show --search "topic"              # full-text search
```

**Query the database:** use the MCP server (for LLM agents) or `sqlite3` directly:
```bash
sqlite3 ~/.memex/conversations/conversations.db "SELECT count(*) FROM conversations"
```

**Export:**
```bash
llm-memex export output.md --format markdown
llm-memex export output.json --format json
llm-memex export ./archive --format arkiv    # universal archive format
llm-memex export ./site --format html        # self-contained HTML SPA
llm-memex export ./archive --format longecho --owner "Your Name"   # resilient archive folder
```

**MCP server** (for Claude Desktop, agent SDKs, etc.):
```bash
llm-memex mcp
```

The server never creates a database. If the primary one does not exist yet, `llm-memex mcp` prints one line naming it and the import that creates it, and exits with status 1; import something first. With no config at all, that line also says no config was found and names the fallback, `~/.memex/default`.

**Scripts:**
```bash
llm-memex run --list                                           # available scripts
llm-memex run redact --words "secret" --level word --apply
llm-memex run redact --pattern-file api_keys.txt --apply
llm-memex run enrich_trivial --apply
```

## Supported Formats

| Format                | Import | Export | Notes |
|-----------------------|--------|--------|-------|
| OpenAI (ChatGPT)      | Yes    | -      | JSON export |
| Anthropic (Claude)    | Yes    | -      | JSON export |
| Gemini                | Yes    | -      | JSON export |
| Claude Code           | Yes    | -      | JSONL, conversation-only mode |
| Claude Code (full)    | Yes    | -      | Full fidelity: tool_use, thinking, subagents |
| Codex CLI             | Yes    | -      | Rollout JSONL and JSONL.zst (requires zstd for compressed files). Split threads become branches. Use `codex_full` for tool calls and agent messages. |
| Antigravity CLI (agy) | Yes    | -      | Prefers the full transcript per conversation. Keeps step order, repeated indices, tool arguments and parent references. |
| Claude Code history   | Yes    | -      | `~/.claude/history.jsonl`: the user's prompts only, grouped by session (or project and day before session ids existed) |
| GitHub Copilot Chat   | Yes    | -      | VS Code chat sessions (JSON snapshots and JSONL operation logs), conversation-only |
| Markdown              | -      | Yes    | Branches: the first path whole, then each later branch's new messages after the message it continues from. Written one conversation at a time |
| JSON                  | -      | Yes    | One array, written one conversation at a time |
| HTML (SPA)            | -      | Yes    | Self-contained, light/dark, librarian chat |
| Arkiv                 | Yes    | Yes    | Universal record format (JSONL + schema.yaml). Text-only interchange, written one conversation at a time (a `.zip`/`.tar.gz` is packed from a temporary folder in `$TMPDIR`); re-import with `--merge` (see below). A plain import refuses to replace conversations the database already has |
| longecho              | -      | Yes    | Self-explaining folder: README, data, Markdown text, offline viewer |

### Repeating an agent import

Use the same destination and format on each run. Keep conversation-only and full
imports in separate databases because they use the same conversation IDs.

For agy, pass the CLI data directory, its brain subdirectory, or a single
transcript. The importer consults conversation_summaries.db in read-only mode
when available. Media references stay local and are never fetched. Conversations
with no transcript cannot be reconstructed from a summary. Preserve the native
files separately if you need a restorable archive.

For Codex, import the Codex home (`~/.codex`): that reads its `sessions` and
`archived_sessions` trees, so archived-only threads are included
(`scripts/backup-agents.sh`, a proposed daily backup of every agent source,
does this). A partial import also looks for sibling segments of selected
threads in both session trees.

Claude Code, Codex and agy imports read and save one conversation at a time,
and skip a source file whose path, size and modification time match the last
import without reading it ("N unchanged source(s) skipped without parsing").
`--force` reads everything again.

Re-imports keep what you changed: a title or metadata you set, tags you
removed, messages you appended, and message text you edited or redacted
(redactions made by earlier versions included). A
conversation you deleted is not brought back by a later import (it says how
many it skipped); `--force` brings it back.

### Upgrading a database

Opening a database applies only cheap changes. The full-text index upgrade
(schema v9, which also fills the change times of older conversations and
notes) runs by hand, after a snapshot taken before anything else touches
the database (`--dry-run` changes nothing):

```bash
llm-memex migrate --db ~/.memex/conversations --dry-run   # steps and space needed
llm-memex migrate --db ~/.memex/conversations             # backup to <db>/backups/, then migrate
```

Until then everything works on the older schema, only slower when
re-importing or deleting conversations.

## Arkiv round trip

An arkiv bundle (from `export --format arkiv`, or the HTML viewer's "download archive" button) keeps only the text of each message, as a linear chain. It has no tool calls, thinking, media, branches, flags or provenance. (The importer keeps branches when a record names its parent in `metadata.parent_id`, but neither the exporter nor the viewer writes that field yet, so importing a bundle into a new database flattens each branched conversation. A merge leaves the messages a database already holds, and their parents, as they were.) To bring notes and new messages from a bundle back into a database that already holds those conversations, always merge:

```bash
llm-memex import llm-memex-2026-12-17.jsonl.gz --merge
```

`--merge` adds what is new and leaves everything the database already holds in place, except a note edited in the bundle after its stored copy (a later `updated_at`): the newer edit wins, and a note deleted in the viewer after its stored copy is archived here. A merge never restores an archived note, and a note deleted from the database stays deleted. The bundle's own `README.md` says the same. Without `--merge`, the import refuses before writing anything when any of the bundle's conversations already exist; `--force` replaces them with the bundle's text-only copy on purpose.

## HTML Export

The HTML exporter builds a self-contained single-page app that loads the SQLite database client-side via sql.js (Wasm). Features:

- **Light/dark mode**: follows OS preference with a manual toggle
- **Full browser UI**: conversation list, search, filter by source/tag
- **Librarian chat**: ask questions about your archive; an LLM queries the database through tool use. Chat is off until the reader enters an endpoint and API key in Settings. The page ships no default endpoint and never authenticates on the author's behalf.
- **Per-conversation resume chat**: continue an existing conversation (same Settings gate)
- **Marginalia**: annotate messages and conversations with free-form notes, inline in the browser

Treat an exported bundle as public. Its database is built fresh from an allowlist of tables, columns and metadata keys, so nothing the exporter does not name travels (no search index, tombstones, private tables or added columns). By default it leaves out archived conversations and archived notes (`--include-archived` keeps them); conversations marked sensitive and their subagent threads; the subagent threads of a conversation that holds a message marked sensitive; the content of messages marked sensitive and the notes on them; redaction-undo copies; and host details: `provenance.source_file` and every metadata key outside the published list (cwd, git branch, workspace URIs, source file lists, raw tool results). `--no-notes` empties the notes table. The export prints how many sensitive rows it left out; `--include-sensitive` keeps them, and `--include-host-paths` keeps the stored metadata and source paths.

The destination must be missing, empty, or a previous HTML export (its viewer page beside `conversations.db.gz`). Anything else is refused before a file is written, so an export cannot overwrite a site's `index.html` or replace its `assets/`. Files you add beside an export, such as a `CNAME`, are kept.

The viewer honors `?db=<path>` only for a database on its own origin (or, opened from disk, another local file).

## longecho archive

`--format longecho` writes a folder meant to outlast the tools that made it. It is one database exported as a [longecho](https://github.com/queelius/longecho) archive:

```bash
llm-memex export ./archive --format longecho --owner "Your Name"
```

The folder holds:

- `README.md`: explains the archive to a reader with no context, including how to open each part with the plainest tool. `--owner` sets the name shown there.
- `SHA256SUMS`: checksums of everything the export wrote (`sha256sum -c SHA256SUMS`).
- `data/`: the SQLite database (`conversations.db`), the arkiv JSONL records (`arkiv/`), and the media (`assets/`).
- `text/`: every conversation as a Markdown file, plus an `index.md`.
- `site/`: the viewer. Double-click `site/index.html` to open it; it needs no server and no network. Media that lives on the web is shown as a link, not loaded.

The viewer loads the whole database into the browser, so it is limited to archives whose database is at most 1 GiB. A larger archive still gets `data/` and `text/`, just no viewer database.

The folder is a publication, like the HTML bundle: archived conversations and notes (unless `--include-archived`), conversations marked sensitive (with their subagent threads, and the subagent threads of a conversation that holds a sensitive message), the content of messages marked sensitive and the notes on them, host paths and unlisted metadata (unless `--include-host-paths`), and notes (under `--no-notes`) are left out of every part (`--include-sensitive` keeps the sensitive rows). The README in the folder says what was left out. For a private copy, copy the database (everything) or use `--format arkiv` (message text and notes, sensitive rows kept).

Exporting again into the same folder is safe. Only the files the previous export listed in `SHA256SUMS` are replaced or removed; files you added by hand are kept, except under `data/arkiv/` and `data/assets/`, which the export rewrites whole: there it stops before changing anything and asks you to move them out. A folder that this command did not write (no `generator: llm-memex longecho` stamp in its `README.md`) is refused and left untouched. Every refusal happens before anything is deleted, so the previous export stays as it was. If an export fails partway (a full disk, Ctrl-C), run it again: it replaces what the failed run left.

The export needs free space of about three times the database: a temporary snapshot in `$TMPDIR`, then `data/` and `text/` in the destination. Point `TMPDIR` at another disk if the default one is short of space (`TMPDIR=/mnt/big llm-memex export ...`).

## Notes (Marginalia)

Annotate messages and conversations with free-form text notes. Notes are stored in a dedicated `notes` table with FTS5 search, and appear across all surfaces (CLI, MCP, HTML SPA, exporters).

```bash
llm-memex run note add --conv <id> "this was a turning point" --apply
llm-memex run note add --conv <id> --msg <id> "key insight here" --apply
llm-memex run note list --conv <id>
llm-memex run note search "turning point"
llm-memex run note archive <note_id> --apply   # reversible; `note restore` undoes it
llm-memex run note delete <note_id> --apply    # for good, with a tombstone
```

`note list` and `note search` print full note ids, which `note archive`, `note restore` and `note delete` take; `note list` marks archived notes. `note delete` refuses a note with replies unless you pass `--force`, which deletes the replies too. The script exits with status 2 for a missing argument and 1 when a conversation, message or note does not exist.

Notes are included in exports by default, archived notes only with `--include-archived` (in every format). Use `--no-notes` to strip them:

```bash
llm-memex export ./public --format html              # includes notes
llm-memex export ./public --format html --no-notes   # strips notes
```

A `--no-notes` bundle keeps an empty notes table, so its readers can still add notes. In the HTML SPA, click the pencil icon on any message or conversation header to add a note inline. Notes persist in the browser's sql.js copy and are included when you download the DB or the arkiv archive. Deleting a note in the viewer archives it rather than dropping the row, and the arkiv download carries every note field, including `updated_at` and, for a deleted note, `archived_at`, so edits and deletions made in a copy can be told apart from the original.

## Multi-Database Config

llm-memex supports multiple named databases via `~/.memex/config.yaml`:

```yaml
primary: conversations
databases:
  conversations:
    path: ~/.memex/conversations
  claude_code_full:
    path: ~/.memex/claude_code_full
  sandbox:
    path: ~/.memex/sandbox
```

Every CLI command except `mcp`, and every MCP tool except `get_record_kinds`, accepts `--db <name>` (CLI) or `db=<name>` (MCP) to target a specific database. The `primary` database is used when no name is specified. On the CLI, `--db` also takes a directory path; a bare name that is neither in the config nor an existing directory is an error (write `./name` to create a database in the current directory).

Other keys the MCP server reads:

- `readonly: true` on a database refuses every write to it, the structured write tools included.
- `sql_write: true` (or `MEMEX_SQL_WRITE=true`) registers the `execute_sql_write` tool.
- `sql_limits` (`default_limit`, `max_limit`, `max_bytes`, `deadline_s`) changes the bounds of `execute_sql`.
- `resolve_order` sets where `get_record` looks first; `write_order` sets where a new note goes.

The config file is `$MEMEX_CONFIG` if set, else `~/.memex/config.yaml`. Without a config file, the CLI and the server use `$MEMEX_DATABASE_PATH`, else `~/.memex/default`. `LLM_MEMEX_MCP_HARD_DELETE=1` lets `archive_record(uri, hard=true)` delete a note for good over MCP.

## MCP Tools

`llm-memex mcp` serves the memex contract v2 surface over stdio (official MCP Python SDK). Records are `llm-memex://conversation/<id>` and `llm-memex://marginalia/<note id>`. A message is a position in its conversation, not a record: `#msg=<message id>` names one message, and `#msg-<a>-<b>` names messages a..b (1-based) of the default branch, the path every exporter shows.

Read tools:

- `get_schema`: tables (FTS shadow and legacy tables left out) with DDL and columns, each with its time zone (`utc-naive`, `local-naive` or `utc`), soft-delete and change-cursor marks, and what it means. Times llm-memex sets itself (flags, notes, enrichments, import times) are `utc-naive` once `schema_version.utc_since` records when a version that writes UTC first opened the database, and the note quotes that time; note times are always read as UTC. Read it before writing SQL.
- `get_record(uri)`: one record by URI, archived ones included. It looks in every configured database in order, full-fidelity copies (`<name>_full`) before their indexes, unless the config sets `resolve_order` or the call passes `db`; `db` and `also_in` say where it was found. A `#msg=` or `#msg-a-b` fragment is echoed and adds a `segment` (at most 50 messages). Missing: `{"status": "not_found", "uri"}`.
- `get_record_kinds`: `conversation` and `marginalia`, for the federation, each with its change cursor as `updated_column` when the database has one: `modified_at` (when this database last changed the row) for both, once a writable open has added the column. A note's `updated_at` is its own edit time, which a merge keeps from the bundle, so it is not the cursor.
- `execute_sql(sql, params, limit)`: one read-only statement on a separate read-only connection. Returns `{columns, rows, row_count, truncated, reason}`: 500 rows by default, at most 5000, 256 KiB, 5 s (a `sql_limits` mapping in the config changes these). BLOBs come back as `{"$blob": <length>}`. Writes, `ATTACH`, setting PRAGMAs and `PRAGMA database_list` are refused.
- `search(query, ...)`: ranked message search (bm25) with snippets. Every word must match, each taken literally; if nothing does, the words are retried with OR and the result says `"fallback": "or"`. `raw_fts=true` passes FTS5 syntax through. Filters: conversation, role, source, date range, archived. Pages of at most 100 hits with `next_cursor`.
- `get_context(uri)`: the messages before and after one message, as text with tool calls summarized.
- `list_conversations(...)`: newest first, filtered by source, model, tag, title, words, flags, and created or updated date ranges; pages of at most 200 with `next_cursor`.
- `get_conversation(id, ...)`: one conversation's paths, a path's messages (pages of 200 by default, at most 1000, with `has_more` and `next_offset`), or the whole conversation as markdown (each later path shows only its new messages; `path_index` gives one path whole) or json.
- `list_marginalia(target_uri, since, limit, offset)`: notes, oldest first, archived ones only with `include_archived`.
- `get_stats` and `get_import_status`: counts per database, and per importer the import times, importer revisions and how many conversations a newer importer would re-read. A configured database that does not exist yet is skipped, not created, and listed under `missing`.
- `list_changes(since, limit, cursor)`: what changed since a time (contract C16), for incremental sync: `{upserts, tombstones, next_cursor, has_more}`, ordered by time and URI, pages of 500 by default and at most 5000. Upserts are conversations and notes (`kind` says which, with `archived_at`); tombstones are hard deletes of either. It wraps `Database.list_changes`; a database without the change cursors yet (`conversations.modified_at` and `notes.modified_at`, added by the first writable open) is an error, and the caller falls back to full discovery.

Write tools (refused on a database configured `readonly: true`):

- `update_conversations`: titles, summaries, flags, tags, metadata and enrichments, in bulk.
- `append_message`: add a message to a conversation tree.
- `add_marginalia(target_uris, body)` and `update_marginalia(id_or_uri, body)`: notes on a conversation or one message (`#msg=`), replies through `parent_uri`. A new note goes to one database that holds its conversation: the primary if it does, else the first other one in configured order, and a `<name>_full` copy only when nothing else holds the conversation, because those copies are rebuilt from raw sources and left out of backups. A `write_order` list in the config changes the order, and `db` pins one database. The result's `db` says where the note went; `get_record` and `list_marginalia` find notes in every database.
- `archive_record(uri)` and `restore_record(uri)`: the reversible soft delete, for conversations and notes. `hard=true` deletes a note for good and records a tombstone, but only when the server runs with `LLM_MEMEX_MCP_HARD_DELETE=1`; otherwise the error names the CLI command, `llm-memex run note delete <note id> --db <name> --apply`, with placeholders, and says which database holds the note. Conversations are never hard-deleted over MCP.
- `execute_sql_write`: raw SQL that may write. It exists only when the config sets `sql_write: true` (or `MEMEX_SQL_WRITE=true`); `execute_sql` stays read-only either way.

Deprecated aliases, kept for one release: `get_conversations` (use `list_conversations` or `search`; its `search` words are now ANDed literals, as in `search`) and `add_note` (use `add_marginalia`).

Every tool states `readOnlyHint` and `destructiveHint`, `serverInfo.version` is the package version, and errors never include host paths. Conversation text and notes are untrusted content: the server's instructions tell agents so.

The wire format is the one the earlier fastmcp 2 server had: a result is one compact JSON text block (a string as itself) plus `structuredContent`, as each tool's `outputSchema` declares. `get_conversation` returns an object or text, so its structured result is boxed as `{"result": ...}`. Schemas carry no pydantic `title` fields. A tool's own error, or a bad argument, comes back as its message; any other failure reads `Error calling tool '<name>': <message>`. The server logs warnings only on stderr; `FASTMCP_LOG_LEVEL=INFO` (or `DEBUG`) shows more.

Resources, kept as they were: `llm-memex://schema` (DDL text) and `llm-memex://databases` (per database, `Database.get_statistics()` plus `primary`; the `get_stats` tool is the bounded, cached form).

## Development

```bash
python -m pytest tests/llm_memex/ -v      # run tests from the repo root (1794 passed on 2026-12-18)
python -m pytest tests/llm_memex/ --cov=llm_memex    # with coverage
```

## License

MIT
