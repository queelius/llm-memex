"""HTML SPA template for self-contained memex conversation browser.

The template references sql.js (Wasm) as sibling files (sql-wasm.js and
sql-wasm.wasm) shipped alongside index.html by the exporter, for true
self-containment with no CDN dependency. All CSS and JS are inlined
into index.html; their source is the files in ``exporters/spa/`` (package
data), with markers where the options below or the schema text go.

``get_template`` also takes viewer options for the longecho ``site/`` folder,
which must open from ``file://`` (no ``fetch``): the wasm and the gzipped DB
arrive as ``<script src>`` payloads (see ``_longecho_site``), media live
under a different base, and remote media can be turned into plain links.
With the default options the page is byte-identical to the ``--format html``
output (guarded by a golden-file test), so every option-dependent piece of
JS below is emitted only when ``_ViewerOptions.is_default`` is false.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from importlib import resources


@dataclass(frozen=True)
class _ViewerOptions:
    """Validated viewer options; the defaults are the ``--format html`` page."""

    media_base: str = "assets/"
    strict_network: bool = False
    db_chunks: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.media_base, str) or not self.media_base.endswith("/"):
            raise ValueError(f"media_base must be a path ending in '/', got {self.media_base!r}")
        if not isinstance(self.strict_network, bool):
            raise TypeError(f"strict_network must be a bool, got {self.strict_network!r}")
        if self.db_chunks is not None:
            if isinstance(self.db_chunks, bool) or not isinstance(self.db_chunks, int):
                raise TypeError(f"db_chunks must be an int or None, got {self.db_chunks!r}")
            if self.db_chunks < 0:
                raise ValueError(f"db_chunks must be >= 0, got {self.db_chunks}")

    @property
    def is_default(self) -> bool:
        return self == _ViewerOptions()


def _js_literal(value) -> str:
    """A JSON value as a JS literal that cannot close the inline <script>."""
    return json.dumps(value).replace("<", "\\u003c")


# Directives the page always carries. script-src is intentionally NOT
# restricted: the bundle opens offline via file://, where an opaque origin
# would not match 'self', so the sibling sql-wasm.js, inline scripts, and wasm
# would all be blocked. We instead lock down the vectors that touch no
# resource the app loads: plugins, base-tag hijacking, framing, and form
# submission.
_CSP_BASE = ("object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'",
             "form-action 'none'")
# strict_network: images and media only from the page's own files or inline
# data. 'self' may not match a file: page in Chrome, hence the explicit file:.
_CSP_STRICT = ("img-src 'self' file: data: blob:", "media-src 'self' file: data: blob:")


def _csp_meta(opts: _ViewerOptions) -> str:
    directives = _CSP_BASE + (_CSP_STRICT if opts.strict_network else ())
    return ('<meta http-equiv="Content-Security-Policy" '
            'content="' + "; ".join(directives) + '">\n')


def _head_scripts(opts: _ViewerOptions) -> str:
    """Script tags that run before the inline app script."""
    tags = '<script src="sql-wasm.js"></script>\n'
    if opts.db_chunks is not None:
        # Sets window.LLM_MEMEX_WASM_B64 so sql.js never fetches the wasm.
        tags += '<script src="sql-wasm-binary.js"></script>\n'
    return tags


def get_template(
    schema_ddl: str = "",
    *,
    media_base: str = "assets/",
    strict_network: bool = False,
    db_chunks: int | None = None,
) -> str:
    """Return the complete HTML5 SPA document as a string.

    Assembles the page from composable parts: CSS variables, layout,
    components, HTML structure, and JS modules.

    Parameters
    ----------
    schema_ddl : str
        Database schema DDL, embedded into the librarian chat system prompt.
    media_base : str
        Where the page finds media stored as ``assets/...`` in the DB; such
        URLs are rewritten to ``media_base + rest``. Must end in ``/``.
    strict_network : bool
        Render remote (``http(s)``) media and markdown images as links instead
        of loading them, and restrict ``img-src``/``media-src`` in the CSP.
    db_chunks : int or None
        ``None`` loads the DB with the fetch cascade (``?db=``,
        ``conversations.db.gz``, ``conversations.db``, file picker).
        ``n > 0`` loads ``db/000.js`` ... ``db/<n-1>.js`` chunk scripts and the
        wasm from ``sql-wasm-binary.js``, which works from ``file://``. ``0``
        means the archive was too large to ship: the page opens the file
        picker with a notice pointing at ``text/`` and ``data/``.
    """
    opts = _ViewerOptions(media_base, strict_network, db_chunks)
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        + _csp_meta(opts)
        + '<title>memex</title>\n'
        '<style>\n'
        + _css_variables()
        + _css_layout()
        + _css_components()
        + '</style>\n</head>\n<body>\n'
        + _html_structure()
        + _head_scripts(opts)
        + '<script>\n'
        + _js_viewer_options(opts)
        + _js_core(opts)
        + _js_ui(opts)
        + _js_notes()
        + _js_chat(schema_ddl)
        + _js_settings()
        + '</script>\n</body>\n</html>'
    )


# -- static parts -------------------------------------------------------------
#
# The page's CSS, DOM skeleton and JavaScript live as plain files in
# ``exporters/spa/`` (package data), read once and inlined. A file holds a
# marker ``/*@spa:<name>@*/`` where an option-dependent fragment (below) or
# the schema text goes; ``_fill`` swaps every marker in one pass, so text a
# fragment brings in is never scanned for markers itself.

_SPA_PACKAGE = "llm_memex.exporters"
_MARKER = re.compile(r"/\*@spa:([a-z_]+)@\*/")


# Parts followed by a blank line on the page. The files end in exactly one
# newline (so they stay clean text files); the separator is added here.
_BLANK_AFTER = frozenset({
    "variables.css", "layout.css", "structure.html", "viewer_helpers.js",
    "core.js", "ui.js", "notes.js", "chat.js",
})


@functools.lru_cache(maxsize=None)
def _asset(name: str) -> str:
    """The text of ``spa/<name>`` (bytes decoded as UTF-8, newlines as
    stored), plus the blank line that follows it on the page."""
    text = (resources.files(_SPA_PACKAGE) / "spa" / name).read_bytes().decode("utf-8")
    return text + "\n" if name in _BLANK_AFTER else text


def _fill(name: str, **fragments: str) -> str:
    """``spa/<name>`` with each marker replaced by its fragment; every marker
    must have a fragment and every fragment a marker."""
    text = _asset(name)
    found = _MARKER.findall(text)
    if sorted(found) != sorted(fragments):
        raise RuntimeError(f"spa/{name}: markers {found} do not match {sorted(fragments)}")
    return _MARKER.sub(lambda m: fragments[m.group(1)], text)


def _css_variables() -> str:
    """CSS custom properties for dark (default) and light themes."""
    return _asset("variables.css")


def _css_layout() -> str:
    """Single-column layout: sticky top bar (brand + search + filters) then centered main."""
    return _asset("layout.css")


def _css_components() -> str:
    """CSS for messages, badges, filters, settings, input, buttons, etc."""
    return _asset("components.css")


def _html_structure() -> str:
    """The DOM skeleton: sidebar, main, timeline, settings, drop zone."""
    return _asset("structure.html")


def _js_core(opts: _ViewerOptions = _ViewerOptions()) -> str:
    """DB loading, query helpers, state management."""
    return _fill("core.js", init_sql=_js_init_sql(opts))


def _js_ui(opts: _ViewerOptions = _ViewerOptions()) -> str:
    """Rendering, filters, conversation display, timeline."""
    return _fill(
        "ui.js",
        safe_local_media=_js_safe_local_media(opts),
        strict_remote_media=_js_strict_remote_media(opts),
        markdown_image_body=_js_markdown_image_body(opts),
    )


def _js_notes() -> str:
    """Notes (marginalia) support: load, render, create, edit, delete."""
    return _asset("notes.js")


def _js_chat(schema_ddl: str = "") -> str:
    """Chat functionality: librarian agentic loop and resume-conversation chat."""
    # Escape schema_ddl for embedding in JS string. The string-literal escapes
    # (backslash, backtick, $, quote, CR, LF) are not enough on their own: this
    # value lands inside an inline <script>, and the HTML tokenizer terminates a
    # <script> at the first literal </script> regardless of JS quoting. Escaping
    # the slash in any "</" (harmless in JS) prevents a schema_ddl carrying
    # </script> (a view/trigger/index name or body) from breaking out into live
    # markup (EXP-1).
    escaped_ddl = (
        schema_ddl
        .replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("$", "\\$")
        .replace("'", "\\'")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("</", "<\\/")
    )
    return _fill("chat.js", schema_ddl=escaped_ddl)


def _js_settings() -> str:
    """Settings overlay, localStorage, boot."""
    return _asset("settings.js")


# -- option-dependent fragments -------------------------------------------------


def _js_viewer_options(opts: _ViewerOptions) -> str:
    """Option globals and the helpers that read them; empty for the default
    page so ``--format html`` output does not change."""
    if opts.is_default:
        return ""
    return (
        '/* -- viewer options (set by the exporter) -------------------------- */\n'
        f'var MEDIA_BASE = {_js_literal(opts.media_base)};\n'
        f'var STRICT_NETWORK = {_js_literal(opts.strict_network)};\n'
        f'var DB_CHUNKS = {_js_literal(opts.db_chunks)};\n'
        + _asset("viewer_helpers.js")
    )


def _js_safe_local_media(opts: _ViewerOptions) -> str:
    """The ``safeMediaUrl`` lines that accept local media paths."""
    if opts.is_default:
        return '  if (/^assets\\//i.test(url)) return url;\n'
    return (
        '  if (/^assets\\//i.test(url)) return localMediaUrl(url.slice(7));\n'
        '  if (url.slice(0, MEDIA_BASE.length) === MEDIA_BASE) return localMediaUrl(url.slice(MEDIA_BASE.length));\n'
    )


def _js_strict_remote_media(opts: _ViewerOptions) -> str:
    """``renderMedia``: under STRICT_NETWORK, remote media become links."""
    if opts.is_default:
        return ''
    return (
        '  /* STRICT_NETWORK: never load remote media; offer a link instead */\n'
        '  if (STRICT_NETWORK && /^https?:/i.test(safeUrl)) {\n'
        '    return \'<a href="\' + escAttr(safeUrl) + \'" target="_blank" rel="noopener noreferrer">\' + esc(fname || safeUrl) + "</a>";\n'
        '  }\n'
        '\n'
    )


def _js_markdown_image_body(opts: _ViewerOptions) -> str:
    """Body of the markdown ``![alt](url)`` replacer (``url`` and ``alt`` are
    already HTML-escaped by ``renderMarkdown``). Generated tags go through
    ``keepTag`` so later passes never see their attributes."""
    if opts.is_default:
        return (
            '    if (/^(https?:|data:image\\/|assets\\/)/.test(url) && urlOk(url)) return keepTag(\'<img src="\' + escAttr(url) + \'" alt="\' + escAttr(alt) + \'" loading="lazy">\');\n'
            '    return m;\n'
        )
    return (
        '    if (!urlOk(url)) return m;\n'
        '    var src = "";\n'
        '    if (/^https?:/.test(url)) {\n'
        '      if (STRICT_NETWORK) return keepTag(\'<a href="\' + escAttr(url) + \'" target="_blank" rel="noopener noreferrer">\') + (alt || url) + \'</a>\';\n'
        '      src = url;\n'
        '    } else if (/^data:image\\//.test(url)) {\n'
        '      src = url;\n'
        '    } else if (/^assets\\//.test(url)) {\n'
        '      src = localMediaUrl(url.slice(7));\n'
        '    }\n'
        '    if (src) return keepTag(\'<img src="\' + escAttr(src) + \'" alt="\' + escAttr(alt) + \'" loading="lazy">\');\n'
        '    return m;\n'
    )


def _js_init_sql(opts: _ViewerOptions) -> str:
    """The start of ``initApp``: initialize sql.js (and, for a site/ page,
    take the chunk-script path instead of the fetch cascade)."""
    if opts.is_default:
        return (
            '  var SQL = await initSqlJs({\n'
            '    locateFile: function() { return WASM_URL; }\n'
            '  });\n'
            '\n'
        )
    return (
        '  var SQL = await initSqlJs(sqlJsConfig());\n'
        '\n'
        '  // 0. A site/ page ships the DB as db/NNN.js chunk scripts (file:// safe)\n'
        '  if (DB_CHUNKS !== null) {\n'
        '    await openChunkedDb(SQL);\n'
        '    return;\n'
        '  }\n'
        '\n'
    )
