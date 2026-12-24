# CLAUDE.md

Developer guide for `llm-memex` — the SQLite + FTS5 archive and MCP server for AI conversations (ChatGPT, Claude, Gemini, Claude Code, Codex, Antigravity, Copilot).

## Ecosystem

Part of the `*-memex` archive family (see `../CLAUDE.md` and `../memex/docs/contract.md`).
- **URIs:** `llm-memex://conversation/<id>` (`#msg=<id>` or `#msg-<a>-<b>` fragments) and `llm-memex://marginalia/<id>`.
- **Runtime venv:** `~/.venvs/memex`. After dependency changes: `VIRTUAL_ENV=~/.venvs/memex uv pip install -e .`

## Commands

```bash
# Tests
/home/spinoza/.venvs/memex/bin/pytest tests/llm_memex/

# CLI
llm-memex import <path> --db <name> [--format <fmt>] [--merge] [--force]
llm-memex export <output> --db <name> --format html|arkiv|markdown|json|longecho
llm-memex migrate --db <name> [--no-backup]
llm-memex mcp
llm-memex run note ... --db <name> --apply
llm-memex run redact ... --db <name> --apply
```

## Architecture

- `llm_memex/models.py`: Tree-structured `Conversation` and `Message` dataclasses with typed content blocks (`text`, `thinking`, `tool_use`, `tool_result`, `image`, `document`, `audio`, `video`).
- `llm_memex/db.py`: SQLite schema v10 (WAL, contentless-delete FTS5 `messages_fts` + `messages_fts_map`, deduplicated zlib `content_blobs` for >=4 KiB `tool_result` blocks, `notes_fts`, `provenance`, `enrichments`, `tombstones`). Dedicated read-only `_agent_conn` with authorizer for agent SQL.
- `llm_memex/config.py`: Multi-database registry (`~/.memex/config.yaml` or `$MEMEX_CONFIG`). `get_record` searches across configured DBs (full-fidelity copies first unless `resolve_order` overrides); writes default to primary unless `write_order` or `db=` is set.
- `llm_memex/ingest.py`: Import/merge policy preserving local titles, flags, tags, enrichments, redactions, and notes across re-imports. Every importer declares `IMPORTER_REVISION`.
- `llm_memex/importers/`: `openai`, `anthropic`, `gemini`, `claude_code`, `claude_code_full`, `claude_code_history`, `codex`, `codex_full`, `agy`, `copilot`, `arkiv`.
- `llm_memex/exporters/`: `arkiv_export` (uses `arkiv>=0.4.2`), `html` + `spa/` (vendored `sql.js`, gzipped DB, hash routing), `longecho`, `markdown`, `json_export`, `_snapshot` (allowlist publication projection).
- `llm_memex/read.py`, `records.py`, `marginalia.py`, `schema_info.py`: Read-side queries, cross-DB URI resolution, notes CRUD, and schema introspection.
- `llm_memex/mcp.py`: Official MCP SDK (`mcp.server.fastmcp`) stdio server exposing contract v2 tools only (no deprecated aliases).

## Key Invariants

- **Privacy / publication:** `html`, `longecho`, and default `arkiv` exports are allowlist publications — archived conversations/notes, `sensitive` messages (and subagent trees of conversations holding one), and host paths (unless `--include-host-paths`) stay out.
- **SQL safety:** `execute_sql` is always read-only on a separate connection via `arkiv.kit.sql.run_readonly` (500 rows default, 5000 max, 256 KiB, 5s deadline, no `PRAGMA database_list`). `execute_sql_write` is registered only when `sql_write: true`.
- **D12 / D15:** `llm-memex mcp` exits 1 without creating missing DBs. Human CLI output sanitizes control characters via `llm_memex._display.display`; piped machine output stays byte-exact.
- **No trails or embeddings here:** Cross-archive trails, edges, and embeddings live in `../memex/`.
