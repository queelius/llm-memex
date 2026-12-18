# llm-memex

Personal conversation knowledge base. Import, search, and analyze conversations from ChatGPT, Claude, Gemini, Claude Code, Codex, Antigravity CLI, and GitHub Copilot Chat. MCP-first for LLM agent access.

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
| Markdown              | -      | Yes    | |
| JSON                  | -      | Yes    | |
| HTML (SPA)            | -      | Yes    | Self-contained, light/dark, librarian chat |
| Arkiv                 | Yes    | Yes    | Universal record format (JSONL + schema.yaml). Text-only interchange; re-import with `--merge` (see below). A plain import refuses to replace conversations the database already has |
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
(schema v9) runs by hand, after a snapshot taken before anything else touches
the database (`--dry-run` changes nothing):

```bash
llm-memex migrate --db ~/.memex/conversations --dry-run   # steps and space needed
llm-memex migrate --db ~/.memex/conversations             # backup to <db>/backups/, then migrate
```

Until then everything works on the older schema, only slower when
re-importing or deleting conversations.

## Arkiv round trip

An arkiv bundle (from `export --format arkiv`, or the HTML viewer's "download archive" button) keeps only the text of each message, as a linear chain. It has no tool calls, thinking, media, branches, flags or provenance. (The importer keeps branches when a record names its parent in `metadata.parent_id`.) To bring notes and new messages from a bundle back into a database that already holds those conversations, always merge:

```bash
llm-memex import llm-memex-2026-12-17.jsonl.gz --merge
```

`--merge` adds what is new and leaves everything the database already holds in place, except a note edited in the bundle after its stored copy (a later `updated_at`): the newer edit wins. A note deleted from the database stays deleted. The bundle's own `README.md` says the same. Without `--merge`, the import refuses before writing anything when any of the bundle's conversations already exist; `--force` replaces them with the bundle's text-only copy on purpose.

## HTML Export

The HTML exporter builds a self-contained single-page app that loads the SQLite database client-side via sql.js (Wasm). Features:

- **Light/dark mode**: follows OS preference with a manual toggle
- **Full browser UI**: conversation list, search, filter by source/tag
- **Librarian chat**: ask questions about your archive; an LLM queries the database through tool use. Chat is off until the reader enters an endpoint and API key in Settings. The page ships no default endpoint and never authenticates on the author's behalf.
- **Per-conversation resume chat**: continue an existing conversation (same Settings gate)
- **Marginalia**: annotate messages and conversations with free-form notes, inline in the browser

Treat an exported bundle as public. By default it leaves out archived conversations (`--include-archived` keeps them), conversations marked sensitive and their subagent threads, the content of messages marked sensitive and the notes on them, redaction-undo copies and the search index; `--no-notes` empties the notes table. The export prints how many sensitive rows it left out; `--include-sensitive` keeps them.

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

Archived conversations (unless `--include-archived`), conversations marked sensitive (with their subagent threads), the content of messages marked sensitive and the notes on them, and notes (under `--no-notes`) are left out of every part (`--include-sensitive` keeps the sensitive rows). The README in the folder says what was left out.

Exporting again into the same folder is safe. Only the files the previous export listed in `SHA256SUMS` are replaced or removed; files you added by hand are kept, except under `data/arkiv/` and `data/assets/`, which the export rewrites whole: there it stops before changing anything and asks you to move them out. A folder that this command did not write (no `generator: llm-memex longecho` stamp in its `README.md`) is refused and left untouched. Every refusal happens before anything is deleted, so the previous export stays as it was. If an export fails partway (a full disk, Ctrl-C), run it again: it replaces what the failed run left.

The export needs free space of about three times the database: a temporary snapshot in `$TMPDIR`, then `data/` and `text/` in the destination. Point `TMPDIR` at another disk if the default one is short of space (`TMPDIR=/mnt/big llm-memex export ...`).

## Notes (Marginalia)

Annotate messages and conversations with free-form text notes. Notes are stored in a dedicated `notes` table with FTS5 search, and appear across all surfaces (CLI, MCP, HTML SPA, exporters).

```bash
llm-memex run note add --conv <id> "this was a turning point" --apply
llm-memex run note add --conv <id> --msg <id> "key insight here" --apply
llm-memex run note list --conv <id>
llm-memex run note search "turning point"
llm-memex run note delete <note_id> --apply
```

`note list` and `note search` print full note ids, which `note delete` takes. The script exits with status 2 for a missing argument and 1 when a conversation, message or note does not exist.

Notes are included in exports by default. Use `--no-notes` to strip them:

```bash
llm-memex export ./public --format html              # includes notes
llm-memex export ./public --format html --no-notes   # strips notes
```

A `--no-notes` bundle keeps an empty notes table, so its readers can still add notes. In the HTML SPA, click the pencil icon on any message or conversation header to add a note inline. Notes persist in the browser's sql.js copy and are included when you download the DB or the arkiv archive.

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

All CLI commands and MCP tools accept `--db <name>` (CLI) or `db=<name>` (MCP) to target a specific database. The `primary` database is used when no name is specified. On the CLI, `--db` also takes a directory path; a bare name that is neither in the config nor an existing directory is an error (write `./name` to create a database in the current directory).

## MCP Tools

When running as an MCP server, llm-memex exposes 7 tools:

- `get_record_kinds`: The record kinds this archive resolves (`llm-memex://conversation/<id>`), for the memex federation.
- `execute_sql`: Primary read interface. All queries via SQL (read-only by default). At most 10,000 rows and about 4 MB per result, and a query is stopped after 30 s; BLOB values come back as `{"$blob": <length>}`.
- `get_conversation`: Tree-aware retrieval + export (metadata, messages along a path with `offset`/`limit`, `format` = `markdown` or `json`).
- `get_conversations`: Bulk retrieval with filters (tag, source, model, search, ids, starred, pinned) and optional full messages. Returns a page, `{conversations, has_more, next_offset}`: `limit` defaults to the number of `ids` (else 20) and is clamped to 1..200 (1..20 with `include_messages`); pass `offset=next_offset` for the next page. With `include_messages`, each conversation carries at most 200 messages and 256 KiB of message content; `messages_truncated` marks a cut, and `get_conversation` reads the rest.
- `update_conversations`: Modify properties, tags, and enrichments (bulk).
- `append_message`: Add messages to conversation trees (role `user`, `assistant`, `system` or `tool`; content a list of typed blocks).
- `add_note`: Annotate a message or conversation with a free-form text note.

Every tool carries `readOnlyHint`, `destructiveHint` and `openWorldHint` annotations, and errors never include host paths.

Resources: `llm-memex://schema` (DDL + query patterns), `llm-memex://databases` (multi-db discovery + stats).

## Development

```bash
pytest tests/llm_memex/ -v             # run tests
pytest tests/llm_memex/ --cov=llm_memex    # with coverage
```

## License

MIT
