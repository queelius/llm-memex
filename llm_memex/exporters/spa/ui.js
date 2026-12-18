/* -- app lifecycle --------------------------------------------------- */
var chatMode = "librarian";

/** Called after a database is successfully loaded. */
function onDbLoaded() {
  var loading = document.getElementById("loading");

  var countRow = query("SELECT count(*) AS n FROM conversations");
  totalConvCount = countRow.length > 0 ? countRow[0].n : 0;
  loading.classList.add("hidden");
  chatMode = "librarian";

  /* Wire the top search box exactly once. openSearchResults handles
     push-vs-replace routing itself (replace when already in search mode). */
  if (!searchWired) {
    var searchBox = document.getElementById("search-box");
    searchBox.addEventListener("input", function() {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(function() {
        var q = searchBox.value.trim();
        if (q.length >= 2) openSearchResults(q);
        else if (chatMode !== "home") goHome();
      }, 200);
    });
    searchWired = true;
  }

  /* Listen for browser back/forward (or manual hash changes). */
  if (!hashWired) {
    window.addEventListener("hashchange", renderRoute);
    hashWired = true;
  }

  ensureNotesTable();
  wireNoteDelegation();

  /* Initial route: if URL has a hash, honor it; otherwise show home. */
  refreshChatUiState();
  loadSettings();
  renderRoute();
}

/** Sentinel element IDs in #messages that are preserved across mode changes. */
var MODE_SENTINELS = { welcome: 1, loading: 1, "home-recent": 1 };

/** Remove every child of #messages that is not a sentinel (welcome/loading/
  * home-recent). Each mode (home, conv, search, marginalia) calls this before
  * injecting its own content. Sentinels are reused across modes via hide/show. */
function clearModeContent() {
  var container = document.getElementById("messages");
  var children = Array.from(container.children);
  for (var i = 0; i < children.length; i++) {
    if (!MODE_SENTINELS[children[i].id]) container.removeChild(children[i]);
  }
  return container;
}

/** Show or hide the home sentinels (welcome hero + recent list) in one call. */
function setHomeSentinelsVisible(visible) {
  var welcome = document.getElementById("welcome");
  var homeRecent = document.getElementById("home-recent");
  var method = visible ? "remove" : "add";
  if (welcome) welcome.classList[method]("hidden");
  if (homeRecent) homeRecent.classList[method]("hidden");
}

/** Render the single-column home: welcome hero + filter chips + recent. */
function renderHome() {
  streamEpoch++;
  chatMode = "home";
  activeConvId = null;
  setTopBarMode(null);
  clearModeContent();
  setHomeSentinelsVisible(true);
  renderWelcomeStats();
  renderFilters();
  loadConversations();
  refreshChatUiState();
}

/** Show/hide the back chevron + mode label in the top bar. */
function setTopBarMode(label) {
  var chevron = document.getElementById("back-chevron");
  var modeLabel = document.getElementById("mode-label");
  if (!chevron || !modeLabel) return;
  if (label) {
    chevron.classList.remove("hidden");
    modeLabel.classList.remove("hidden");
    modeLabel.textContent = label;
  } else {
    chevron.classList.add("hidden");
    modeLabel.classList.add("hidden");
    modeLabel.textContent = "";
  }
}

/* -- hash router ----------------------------------------------------- */
/* Routes: (empty) home | #/conv/:id | #/search/:query | #/marginalia.
   Mode entry-points update location.hash (pushing history). Browser
   back/forward fires hashchange which routes back to the matching state. */

/* While true, mode entry-points are running because of a route change,
   so they should NOT update the hash (would cause loops). */
var routingFromHash = false;

/** decodeURIComponent but fall back to the raw string on malformed input. */
function safeDecode(s) {
  try { return decodeURIComponent(s); } catch (e) { return s; }
}

/** Parse location.hash into a route descriptor. */
function parseRoute() {
  var h = (location.hash || "").replace(/^#\/?/, "");
  if (!h) return { mode: "home" };
  var slash = h.indexOf("/");
  var head = slash === -1 ? h : h.substring(0, slash);
  var tail = slash === -1 ? "" : h.substring(slash + 1);
  if (head === "conv" && tail) return { mode: "conv", id: safeDecode(tail) };
  if (head === "search") return { mode: "search", query: tail ? safeDecode(tail) : "" };
  if (head === "marginalia") return { mode: "marginalia" };
  if (head === "chat") return { mode: "chat" };
  return { mode: "home" };
}

/** Build a route string from a descriptor. */
function buildRoute(r) {
  if (!r || r.mode === "home") return "";
  if (r.mode === "conv") return "#/conv/" + encodeURIComponent(r.id);
  if (r.mode === "search") return "#/search/" + encodeURIComponent(r.query || "");
  if (r.mode === "marginalia") return "#/marginalia";
  if (r.mode === "chat") return "#/chat";
  return "";
}

/** Change location.hash to reflect the given route. Push by default;
   replace when the new route is a same-mode refinement (e.g. typing in
   search while already in search). Returns true if the URL actually
   changed (so the caller can decide whether to render manually or wait
   for hashchange). No-op when we are routing from hash. */
function setRoute(r, opts) {
  if (routingFromHash) return false;
  opts = opts || {};
  var target = buildRoute(r);
  var current = location.hash || "";
  if (current === target) return false;
  if (opts.replace) {
    /* replaceState preserves forward history; URL path stays the same */
    var base = location.pathname + location.search;
    history.replaceState(null, "", base + target);
  } else {
    location.hash = target;
  }
  return true;
}

/** Route to whatever location.hash currently says, without pushing. */
function renderRoute() {
  if (!db) return;  /* renderRoute re-fires once DB is loaded */
  routingFromHash = true;
  try {
    var r = parseRoute();
    if (r.mode === "conv") {
      openConversation(r.id);
    } else if (r.mode === "search") {
      var sb = document.getElementById("search-box");
      if (sb) sb.value = r.query || "";
      if ((r.query || "").length >= 2) openSearchResults(r.query);
      else renderHome();
    } else if (r.mode === "marginalia") {
      openMarginalia();
    } else if (r.mode === "chat") {
      openChat();
    } else {
      var sb2 = document.getElementById("search-box");
      if (sb2) sb2.value = "";
      renderHome();
    }
  } finally {
    routingFromHash = false;
  }
}

/** Populate the welcome hero stats tiles + per-source breakdown. */
function renderWelcomeStats() {
  var stats = document.getElementById("welcome-stats");
  var sources = document.getElementById("welcome-sources");
  if (!stats || !sources) return;
  stats.textContent = "";
  sources.textContent = "";

  function card(value, label) {
    var el = document.createElement("div");
    el.className = "welcome-stat";
    var v = document.createElement("div");
    v.className = "welcome-stat-value";
    v.textContent = value;
    var l = document.createElement("div");
    l.className = "welcome-stat-label";
    l.textContent = label;
    el.appendChild(v); el.appendChild(l);
    return el;
  }
  function fmt(n) { return Number(n).toLocaleString(); }
  function yearSpan(min, max) {
    var a = (min || "").slice(0, 4); var b = (max || "").slice(0, 4);
    if (!a) return "—"; if (a === b) return a; return a + "\u2013" + b;
  }

  var total = query("SELECT COUNT(*) AS n FROM conversations")[0].n;
  var msgs = query("SELECT COUNT(*) AS n FROM messages")[0].n;
  var notes = 0;
  try { notes = query("SELECT COUNT(*) AS n FROM notes WHERE archived_at IS NULL")[0].n; } catch (e) {}
  var span = query("SELECT MIN(created_at) AS a, MAX(updated_at) AS b FROM conversations")[0];

  stats.appendChild(card(fmt(total), "conversations"));
  stats.appendChild(card(fmt(msgs), "messages"));
  stats.appendChild(card(fmt(notes), "notes"));
  stats.appendChild(card(yearSpan(span.a, span.b), "years"));

  /* Source breakdown pills */
  var srcRows = query(
    "SELECT source, COUNT(*) AS n FROM conversations "
    + "WHERE source IS NOT NULL AND source != '' "
    + "GROUP BY source ORDER BY n DESC"
  );
  for (var i = 0; i < srcRows.length; i++) {
    var row = srcRows[i];
    var item = document.createElement("span");
    item.className = "welcome-source-item";
    var dot = document.createElement("span");
    dot.className = "source-dot source-" + (row.source || "other");
    item.appendChild(dot);
    item.appendChild(document.createTextNode(row.source + " " + fmt(row.n)));
    sources.appendChild(item);
  }
}

/**
 * Render source chips, tag chips (top 10), and starred toggle.
 * Click toggles activeFilters and reloads the conversation list.
 *
 * All user-provided strings are escaped via esc() before insertion
 * to prevent XSS. The esc() function uses textContent assignment
 * on a detached element, which is a standard safe escaping pattern.
 */
function renderFilters() {
  var container = document.getElementById("filters");
  var chips = [];

  /* Source chips */
  var sources = query("SELECT DISTINCT source FROM conversations WHERE source IS NOT NULL AND source != '' ORDER BY source");
  for (var i = 0; i < sources.length; i++) {
    var src = sources[i].source;
    var cls = activeFilters.source === src ? "filter-chip active" : "filter-chip";
    chips.push({cls: cls, filter: "source", value: src, label: src});
  }

  /* Tag chips (top 10 by frequency) */
  var tags = query("SELECT tag, count(*) AS n FROM tags GROUP BY tag ORDER BY n DESC LIMIT 10");
  for (var j = 0; j < tags.length; j++) {
    var tag = tags[j].tag;
    var cls2 = activeFilters.tag === tag ? "filter-chip active" : "filter-chip";
    chips.push({cls: cls2, filter: "tag", value: tag, label: "#" + tag});
  }

  /* Starred toggle */
  var starCls = activeFilters.starred ? "filter-chip active" : "filter-chip";
  chips.push({cls: starCls, filter: "starred", value: "", label: "starred"});

  /* Build DOM safely */
  container.textContent = "";
  for (var k = 0; k < chips.length; k++) {
    var chip = chips[k];
    var span = document.createElement("span");
    span.className = chip.cls;
    span.setAttribute("data-filter", chip.filter);
    span.setAttribute("data-value", chip.value);
    span.textContent = chip.label;
    span.addEventListener("click", function() {
      var filterType = this.getAttribute("data-filter");
      var filterValue = this.getAttribute("data-value");
      if (filterType === "source") {
        activeFilters.source = activeFilters.source === filterValue ? null : filterValue;
      } else if (filterType === "tag") {
        activeFilters.tag = activeFilters.tag === filterValue ? null : filterValue;
      } else if (filterType === "starred") {
        activeFilters.starred = !activeFilters.starred;
      }
      renderFilters();
      loadConversations();
    });
    container.appendChild(span);
  }
}

/**
 * Load the conversation list into the sidebar.
 *
 * Builds SQL dynamically based on search term and active filters.
 * All user-provided strings are escaped via esc() before insertion
 * to prevent XSS. Uses parameterized queries for SQL injection safety.
 */
function loadConversations() {
  var searchBox = document.getElementById("search-box");
  var searchTerm = searchBox ? searchBox.value.trim() : "";
  var convList = document.getElementById("conv-list");

  var sql, params = [];

  var notesCol = ", (SELECT COUNT(*) FROM notes n WHERE n.conversation_id = c.id AND n.archived_at IS NULL) AS note_count";
  if (searchTerm) {
    sql = "SELECT DISTINCT c.id, c.title, c.source, c.model, c.message_count, c.updated_at, c.starred_at" + notesCol + " FROM conversations c JOIN messages m ON m.conversation_id = c.id WHERE m.content LIKE '%' || ? || '%'";
    params.push(searchTerm);
  } else {
    sql = "SELECT c.id, c.title, c.source, c.model, c.message_count, c.updated_at, c.starred_at" + notesCol + " FROM conversations c WHERE 1=1";
  }

  /* Apply filters */
  if (activeFilters.source) {
    sql += " AND c.source = ?";
    params.push(activeFilters.source);
  }
  if (activeFilters.tag) {
    sql += " AND EXISTS (SELECT 1 FROM tags t WHERE t.conversation_id = c.id AND t.tag = ?)";
    params.push(activeFilters.tag);
  }
  if (activeFilters.starred) {
    sql += " AND c.starred_at IS NOT NULL";
  }
  if (activeFilters.dateFrom) {
    sql += " AND c.updated_at >= ?";
    params.push(activeFilters.dateFrom);
  }
  if (activeFilters.dateTo) {
    sql += " AND c.updated_at <= ?";
    params.push(activeFilters.dateTo);
  }

  sql += " ORDER BY c.updated_at DESC LIMIT 500";

  var rows;
  try {
    rows = query(sql, params.length > 0 ? params : undefined);
  } catch (e) {
    console.error("loadConversations query error:", e);
    rows = [];
  }

  /* Build DOM safely using createElement + textContent */
  convList.textContent = "";
  for (var i = 0; i < rows.length; i++) {
    var r = rows[i];
    var title = r.title || "Untitled";

    var item = document.createElement("div");
    item.className = "conv-item";
    item.setAttribute("data-id", r.id);

    var titleDiv = document.createElement("div");
    titleDiv.className = "conv-item-title";
    titleDiv.textContent = (r.starred_at ? "\u2605 " : "") + title;
    if (r.note_count && r.note_count > 0) {
      var badge = document.createElement("span");
      badge.className = "conv-item-note-badge";
      badge.textContent = " \u270e" + (r.note_count > 1 ? r.note_count : "");
      badge.title = r.note_count + " note" + (r.note_count !== 1 ? "s" : "");
      titleDiv.appendChild(badge);
    }
    item.appendChild(titleDiv);

    var metaDiv = document.createElement("div");
    metaDiv.className = "conv-item-meta";
    /* Source dot + label */
    if (r.source) {
      var dot = document.createElement("span");
      dot.className = "source-dot source-" + r.source;
      metaDiv.appendChild(dot);
      metaDiv.appendChild(document.createTextNode(r.source));
    }
    if (r.message_count != null) {
      var sep1 = document.createElement("span");
      sep1.textContent = "\u00b7";
      sep1.style.color = "var(--text-subtle)";
      metaDiv.appendChild(sep1);
      metaDiv.appendChild(document.createTextNode(r.message_count + " msgs"));
    }
    if (r.updated_at) {
      var sep2 = document.createElement("span");
      sep2.textContent = "\u00b7";
      sep2.style.color = "var(--text-subtle)";
      metaDiv.appendChild(sep2);
      metaDiv.appendChild(document.createTextNode(fmtDate(r.updated_at)));
    }
    item.appendChild(metaDiv);

    (function(convId) {
      item.addEventListener("click", function() { openConversation(convId); });
    })(r.id);

    convList.appendChild(item);
  }

  if (rows.length === 0) {
    var empty = document.createElement("div");
    empty.style.cssText = "padding: var(--gap); color: var(--text-muted); font-size: var(--font-size-sm);";
    empty.textContent = "no conversations found";
    convList.appendChild(empty);
  }

  /* Update footer count (uses cached totalConvCount from onDbLoaded) */
  var status = document.getElementById("db-status");
  if (status) {
    if (searchTerm || activeFilters.source || activeFilters.tag || activeFilters.starred) {
      status.textContent = rows.length + " / " + totalConvCount + " conversations";
    } else {
      status.textContent = totalConvCount + " conversation" + (totalConvCount !== 1 ? "s" : "");
    }
  }
}

/**
 * Open a conversation by ID and render it in the main panel.
 * @param {string} convId - Conversation ID
 */
function openConversation(convId) {
  setRoute({ mode: "conv", id: convId });
  /* Invalidate any in-flight stream from a previous conversation. */
  streamEpoch++;
  activeConvId = convId;
  chatMode = "conversation";
  refreshChatUiState();
  setHomeSentinelsVisible(false);
  setTopBarMode("conversation");
  /* Scroll to top for a fresh read */
  window.scrollTo({ top: 0, behavior: "instant" });

  /* Query conversation metadata */
  var convRows = query("SELECT * FROM conversations WHERE id = ?", [convId]);
  if (convRows.length === 0) return;
  var conv = convRows[0];

  /* Query messages ordered by created_at */
  var messages = query(
    "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
    [convId]
  );

  /* Query tags */
  var tagRows = query("SELECT tag FROM tags WHERE conversation_id = ?", [convId]);
  var tags = [];
  for (var t = 0; t < tagRows.length; t++) tags.push(tagRows[t].tag);

  renderConversation(conv, messages, tags);
}

/**
 * Render conversation header, messages, and input area.
 * @param {Object} conv - Conversation row
 * @param {Array} messages - Message rows
 * @param {Array<string>} tags - Tag strings
 */
function renderConversation(conv, messages, tags) {
  var container = document.getElementById("messages");
  var inputArea = document.getElementById("input-area");

  /* Load notes for this conversation */
  loadNotesForConversation(conv.id);

  /* Build messages HTML */
  var html = "";

  /* Conversation header block */
  html += '<div class="conv-header">';
  html += "<h2>" + esc(conv.title || "Untitled") + "</h2>";
  var meta = [];
  if (conv.source) meta.push(esc(conv.source));
  if (conv.model) meta.push(esc(conv.model));
  meta.push(messages.length + " messages");
  if (conv.created_at) meta.push(fmtDate(conv.created_at));
  html += '<div class="conv-header-meta">' + meta.join(" &middot; ") + "</div>";
  if (tags.length > 0) {
    html += '<div class="conv-header-tags">';
    for (var t = 0; t < tags.length; t++) {
      html += '<span class="conv-tag">' + esc(tags[t]) + "</span>";
    }
    html += "</div>";
  }
  html += addNoteBtn("conversation", conv.id, null);
  html += "</div>";

  /* Render each message (skipping those with no visible content) */
  for (var i = 0; i < messages.length; i++) {
    var msg = messages[i];
    var role = msg.role || "unknown";
    var roleCls = (role === "user" || role === "assistant" || role === "system") ? role : "";

    /* Parse content blocks from JSON */
    var blocks = [];
    try {
      var parsed = JSON.parse(msg.content);
      if (Array.isArray(parsed)) {
        blocks = parsed;
      } else if (typeof parsed === "string") {
        blocks = [{ type: "text", text: parsed }];
      } else {
        blocks = [parsed];
      }
    } catch (e) {
      /* If not JSON, treat as plain text */
      blocks = [{ type: "text", text: String(msg.content || "") }];
    }

    /* Skip messages whose content is entirely empty (e.g. empty system prompts) */
    var hasVisible = false;
    for (var b = 0; b < blocks.length; b++) {
      var blk = blocks[b] || {};
      if (blk.type === "text" && blk.text && String(blk.text).trim()) { hasVisible = true; break; }
      if (blk.type && blk.type !== "text") { hasVisible = true; break; }
    }
    if (!hasVisible) continue;

    html += '<div class="message ' + roleCls + '" data-msg-id="' + escAttr(msg.id) + '">';
    html += '<div class="message-role">' + esc(role) + "</div>";
    html += '<div class="message-content">';

    html += renderContent(blocks);
    html += "</div>";
    html += addNoteBtn("message", conv.id, msg.id);
    html += "</div>";
  }

  /* Clear previous mode content and hide sentinels (openConversation
     already hid them; this is idempotent for direct callers).
     The conv-view wrapper lets goHome cleanly tear down without
     wiping the sentinel elements. */
  clearModeContent();
  setHomeSentinelsVisible(false);
  var convWrap = document.createElement("div");
  convWrap.className = "conv-view";
  convWrap.innerHTML = html;
  container.appendChild(convWrap);

  /* Render conversation-level notes after header */
  var headerEl = container.querySelector(".conv-header");
  if (headerEl) renderConversationNotes(headerEl, conv.id);

  /* Render message-level notes */
  var msgDivs = container.querySelectorAll(".message[data-msg-id]");
  for (var j = 0; j < msgDivs.length; j++) {
    var msgDiv = msgDivs[j];
    var msgId = msgDiv.getAttribute("data-msg-id");
    renderNotesForMessage(msgDiv, conv.id, msgId);
  }

  /* Show input area */
  inputArea.classList.remove("hidden");
}

/**
 * Render an array of content blocks to HTML.
 * @param {Array<Object>} blocks - Content blocks
 * @returns {string} HTML string
 */
function renderContent(blocks) {
  var parts = [];
  for (var i = 0; i < blocks.length; i++) {
    var b = blocks[i];
    var btype = b.type || "";
    if (btype === "text" && b.text) {
      parts.push(renderMarkdown(b.text));
    } else if (btype === "media") {
      parts.push(renderMedia(b));
    }
    /* Skip tool_use, tool_result, thinking */
  }
  return parts.join("");
}

/**
 * Render a media content block to HTML.
 * @param {Object} block - Media block with media_type, url, data, filename
 * @returns {string} HTML string
 */
/**
 * Return url if it uses an allowed scheme, else "".
 * Allowed: https?:, data:(image|audio|video)/..., assets/..., mailto:
 */
function safeMediaUrl(url) {
  if (!url) return "";
  /* Reject URLs containing HTML-dangerous characters. Stops attribute
     escape via crafted filenames like foo" onerror="alert(1)".png even
     though escAttr quotes attributes — defense in depth. */
  if (/["\'<>`\s]/.test(url)) return "";
  if (/^https?:/i.test(url)) return url;
  if (/^data:(image|audio|video)\//i.test(url)) return url;
/*@spa:safe_local_media@*/  if (/^mailto:/i.test(url)) return url;
  return "";
}

function renderMedia(block) {
  var mt = block.media_type || "";
  var url = block.url || "";
  var data = block.data || "";
  var fname = block.filename || "";

  /* Build data URI if we have base64 data and no url */
  if (!url && data && mt) {
    url = "data:" + mt + ";base64," + data;
  }

  /* Reject any URL that is not in the safe allowlist */
  var safeUrl = safeMediaUrl(url);
  if (!safeUrl) {
    var kind = mt.split("/")[0] || "attachment";
    var label = fname || (kind + " not available");
    return '<span class="media-missing" title="Original URL: ' + escAttr(url) + '">\u{1F5BC} ' + esc(label) + '</span>';
  }

/*@spa:strict_remote_media@*/  if (mt.startsWith("image/")) {
    return '<img src="' + escAttr(safeUrl) + '" alt="' + escAttr(fname || "image") + '" loading="lazy">';
  }
  if (mt.startsWith("audio/")) {
    return '<audio controls src="' + escAttr(safeUrl) + '"></audio>';
  }
  if (mt.startsWith("video/")) {
    return '<video controls src="' + escAttr(safeUrl) + '"></video>';
  }
  return '<a href="' + escAttr(safeUrl) + '" target="_blank" rel="noopener noreferrer">' + esc(fname || "attachment") + "</a>";
}

/**
 * Lightweight markdown-to-HTML renderer.
 * Handles fenced code blocks, inline code, headings, bold, italic,
 * images, links, horizontal rules, unordered lists, and paragraphs.
 * @param {string} text - Raw markdown text
 * @returns {string} HTML string
 */
function renderMarkdown(text) {
  if (!text) return "";

  /* NUL delimits the placeholders below; drop any in the input so it
     cannot forge one. */
  text = text.replace(/\x00/g, "");

  /* Escape HTML entities first */
  text = text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  /* Extract fenced code blocks and replace with placeholders */
  var codeBlocks = [];
  text = text.replace(/```(\w*)\n([\s\S]*?)```/g, function(m, lang, code) {
    var idx = codeBlocks.length;
    var cls = lang ? ' class="language-' + lang + '"' : "";
    codeBlocks.push("<pre><code" + cls + ">" + code + "</code></pre>");
    return "\x00CB" + idx + "\x00";
  });

  /* Extract inline code and replace with placeholders */
  var inlineCodes = [];
  text = text.replace(/`([^`\n]+)`/g, function(m, code) {
    var idx = inlineCodes.length;
    inlineCodes.push("<code>" + code + "</code>");
    return "\x00IC" + idx + "\x00";
  });

  /* Headings */
  text = text.replace(/^#### (.+)$/gm, "<h4>$1</h4>");
  text = text.replace(/^### (.+)$/gm, "<h3>$1</h3>");
  text = text.replace(/^## (.+)$/gm, "<h2>$1</h2>");
  text = text.replace(/^# (.+)$/gm, "<h1>$1</h1>");

  /* Horizontal rules */
  text = text.replace(/^---+$/gm, "<hr>");

  /* Unordered lists */
  text = text.replace(/^[*-] (.+)$/gm, "<li>$1</li>");
  text = text.replace(/((?:<li>.*<\/li>\n?)+)/g, "<ul>$1</ul>");

  /* Generated tags that carry attributes (img, a) are parked in
     placeholders and restored last, so no later pass (links, emphasis)
     can rewrite text inside an attribute value. */
  var tags = [];
  var keepTag = function(html) {
    tags.push(html);
    return "\x00TG" + (tags.length - 1) + "\x00";
  };
  /* Quotes, whitespace, square and angle brackets, backticks, and
     placeholders never belong in a link or image URL: leave it as text. */
  var urlOk = function(url) { return !/["\'\s\[\]<>`\x00]/.test(url); };

  /* Images: ![alt](url) */
  text = text.replace(/!\[([^\]]*)]\(((?:[^()]|\([^()]*\))+)\)/g, function(m, alt, url) {
/*@spa:markdown_image_body@*/  });

  /* Links: [text](url) */
  text = text.replace(/\[([^\]]+)]\(((?:[^()]|\([^()]*\))+)\)/g, function(m, text2, url) {
    if (/^(https?:|mailto:|#)/.test(url) && urlOk(url)) return keepTag('<a href="' + escAttr(url) + '" target="_blank" rel="noopener noreferrer">') + text2 + '</a>';
    return m;
  });

  /* Bold+italic: ***text*** */
  text = text.replace(/\*\*\*(.+?)\*\*\*/g, "<strong><em>$1</em></strong>");

  /* Bold: **text** */
  text = text.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");

  /* Italic: *text* */
  text = text.replace(/\*(.+?)\*/g, "<em>$1</em>");

  /* Paragraph breaks: double newline */
  text = text.replace(/\n\n+/g, "</p><p>");

  /* Single newlines to <br> (but not inside block elements) */
  text = text.replace(/\n/g, "<br>");

  /* Wrap in paragraph if not starting with block element */
  if (!/^\s*<(h[1-4]|pre|ul|hr|p)/.test(text)) {
    text = "<p>" + text + "</p>";
  }

  /* Restore inline code placeholders */
  text = text.replace(/\x00IC(\d+)\x00/g, function(m, idx) {
    return inlineCodes[parseInt(idx)];
  });

  /* Restore code block placeholders */
  text = text.replace(/\x00CB(\d+)\x00/g, function(m, idx) {
    return codeBlocks[parseInt(idx)];
  });

  /* Restore generated tags last: nothing rewrites them after this */
  text = text.replace(/\x00TG(\d+)\x00/g, function(m, idx) {
    return tags[parseInt(idx)];
  });

  return text;
}

/* (Timeline removed with the single-column refresh.) */

/** Browse all marginalia (notes) across the archive. */
/** Librarian chat: the model can query the whole archive via SQL tool-use.
  * Lives in the main panel with a chat-style input at the bottom. */
function openChat() {
  if (!db) return;
  setRoute({ mode: "chat" });
  streamEpoch++;
  activeConvId = null;
  chatMode = "librarian";
  librarianMessages = [];
  var container = document.getElementById("messages");
  var titleEl = document.getElementById("conv-title");

  setHomeSentinelsVisible(false);
  setTopBarMode("chat");
  refreshChatUiState();
  window.scrollTo({ top: 0, behavior: "instant" });
  clearModeContent();

  /* Build the chat welcome (what the librarian can do). */
  var wrap = document.createElement("div");
  wrap.className = "chat-view";
  var intro = document.createElement("div");
  intro.className = "chat-intro";
  var h = document.createElement("h2");
  h.className = "chat-intro-title";
  h.textContent = "Ask the librarian";
  intro.appendChild(h);
  var p = document.createElement("p");
  p.className = "chat-intro-body";
  p.textContent = "I can search your archive, surface conversations by topic, summarize threads, or count things. I query the SQLite database via tool-use; you\u2019ll see the SQL as I run it. Ask in your own words.";
  intro.appendChild(p);
  var notConfigured = !isChatConfigured();
  if (notConfigured) {
    var warn = document.createElement("p");
    warn.className = "chat-intro-body";
    warn.style.color = "var(--warning)";
    warn.textContent = "Chat is disabled. Open Settings (\u2699) to add an API endpoint and key.";
    intro.appendChild(warn);
  } else if ((localStorage.getItem("llm_memex_provider") || "anthropic") !== "anthropic") {
    var toolNote = document.createElement("p");
    toolNote.className = "chat-intro-body";
    toolNote.style.color = "var(--warning)";
    toolNote.textContent = "Librarian tool-use currently requires the Anthropic provider. Change it in Settings (\u2699) to ask questions that need SQL queries; OpenAI-compatible endpoints can still chat but cannot run queries.";
    intro.appendChild(toolNote);
  }
  wrap.appendChild(intro);
  var chatLog = document.createElement("div");
  chatLog.id = "librarian-log";
  chatLog.className = "chat-log";
  wrap.appendChild(chatLog);
  container.appendChild(wrap);
}

function openMarginalia() {
  if (!db) return;
  setRoute({ mode: "marginalia" });
  streamEpoch++;
  activeConvId = null;
  chatMode = "marginalia";

  setHomeSentinelsVisible(false);
  setTopBarMode("marginalia");
  refreshChatUiState();
  window.scrollTo({ top: 0, behavior: "instant" });

  /* Query all notes with conversation context */
  var rows = query(
    "SELECT n.id, n.conversation_id, n.message_id, n.target_kind, n.text, n.kind, n.created_at, "
    + "c.title as conv_title, c.source as conv_source "
    + "FROM notes n LEFT JOIN conversations c ON c.id = n.conversation_id "
    + "WHERE n.archived_at IS NULL ORDER BY n.created_at DESC"
  );

  var container = clearModeContent();
  var header = document.createElement("div");
  header.className = "marginalia-header";
  header.textContent = rows.length + " note" + (rows.length !== 1 ? "s" : "") + " across the archive";
  container.appendChild(header);

  if (rows.length === 0) {
    var empty = document.createElement("div");
    empty.className = "marginalia-empty";
    empty.textContent = "No notes yet. Open a conversation and click the pencil icon to annotate a message or the conversation itself.";
    container.appendChild(empty);
    return;
  }

  /* Optional client-side filter */
  var filterBox = document.createElement("input");
  filterBox.type = "text";
  filterBox.className = "marginalia-filter";
  filterBox.placeholder = "filter notes by text or conversation title...";
  container.appendChild(filterBox);

  var listEl = document.createElement("div");
  listEl.className = "marginalia-list";
  container.appendChild(listEl);

  function renderList(searchTerm) {
    listEl.textContent = "";
    var term = (searchTerm || "").toLowerCase();
    for (var i = 0; i < rows.length; i++) {
      var n = rows[i];
      var title = n.conv_title || "(unknown conversation)";
      if (term) {
        var hay = (n.text || "").toLowerCase() + " " + title.toLowerCase();
        if (hay.indexOf(term) === -1) continue;
      }
      var card = document.createElement("div");
      card.className = "marginalia-card";
      var noteText = document.createElement("div");
      noteText.className = "marginalia-card-text";
      noteText.textContent = n.text || "";
      card.appendChild(noteText);

      var meta = document.createElement("div");
      meta.className = "marginalia-card-meta";
      var titleLink = document.createElement("a");
      titleLink.className = "marginalia-card-title";
      titleLink.href = "#";
      titleLink.textContent = title;
      (function(cid) {
        titleLink.addEventListener("click", function(ev) {
          ev.preventDefault();
          openConversation(cid);
        });
      })(n.conversation_id);
      meta.appendChild(titleLink);

      var scope = document.createElement("span");
      scope.className = "marginalia-card-scope";
      scope.textContent = n.target_kind === "message" ? "on message" : "on conversation";
      meta.appendChild(scope);

      if (n.conv_source) {
        var src = document.createElement("span");
        src.className = "marginalia-card-source";
        src.textContent = n.conv_source;
        meta.appendChild(src);
      }

      var date = document.createElement("span");
      date.className = "marginalia-card-date";
      date.textContent = fmtDate(n.created_at);
      meta.appendChild(date);

      card.appendChild(meta);
      listEl.appendChild(card);
    }
    if (listEl.children.length === 0 && term) {
      var none = document.createElement("div");
      none.className = "marginalia-empty";
      none.textContent = "No notes match \"" + searchTerm + "\".";
      listEl.appendChild(none);
    }
  }

  filterBox.addEventListener("input", function() { renderList(filterBox.value.trim()); });
  renderList("");
}

/** Full-archive search with ranked snippets.
  * Ranking: message_count DESC (total matches per conv), then updated_at DESC.
  * Snippet: 80 chars before and after the first match in each top-ranked message. */
function openSearchResults(initialTerm) {
  if (!db) return;
  /* Same-mode refinement (typing within search) replaces history.
     Transition from another mode pushes a new history entry. */
  var sameMode = chatMode === "search";
  setRoute({ mode: "search", query: initialTerm || "" }, sameMode ? { replace: true } : {});
  if (!sameMode) streamEpoch++;
  activeConvId = null;
  chatMode = "search";

  setHomeSentinelsVisible(false);
  setTopBarMode("search");
  refreshChatUiState();

  var container = clearModeContent();

  var status = document.createElement("div");
  status.className = "search-results-status";
  status.textContent = "searching\u2026";
  container.appendChild(status);

  var listEl = document.createElement("div");
  listEl.className = "search-results-list";
  container.appendChild(listEl);

  function runSearch(term) {
    term = (term || "").trim();
    listEl.textContent = "";
    if (term.length < 2) {
      status.textContent = "Enter at least 2 characters to search.";
      return;
    }
    status.textContent = "searching...";
    /* Rank by per-conversation match count */
    var ranked;
    try {
      ranked = query(
        "SELECT c.id, c.title, c.source, c.updated_at, COUNT(*) AS match_count "
        + "FROM messages m JOIN conversations c ON c.id = m.conversation_id "
        + "WHERE m.content LIKE ? "
        + "GROUP BY c.id ORDER BY match_count DESC, c.updated_at DESC LIMIT 40",
        ["%" + term + "%"]
      );
    } catch (e) {
      status.textContent = "search failed: " + e.message;
      return;
    }
    if (ranked.length === 0) {
      status.textContent = "No conversations match \"" + term + "\".";
      return;
    }
    status.textContent = ranked.length + " conversation" + (ranked.length !== 1 ? "s" : "") + " match \"" + term + "\"";

    for (var i = 0; i < ranked.length; i++) {
      var r = ranked[i];
      var card = document.createElement("div");
      card.className = "search-result-card";

      /* Clickable title */
      var title = document.createElement("a");
      title.href = "#";
      title.className = "search-result-title";
      title.textContent = r.title || "(untitled)";
      (function(cid) {
        title.addEventListener("click", function(ev) { ev.preventDefault(); openConversation(cid); });
      })(r.id);
      card.appendChild(title);

      var meta = document.createElement("div");
      meta.className = "search-result-meta";
      var mm = r.match_count + " match" + (r.match_count !== 1 ? "es" : "");
      meta.textContent = mm + " \u00b7 " + (r.source || "") + " \u00b7 " + fmtDate(r.updated_at);
      card.appendChild(meta);

      /* Get 1-3 snippet rows with the match context */
      var snippets;
      try {
        snippets = query(
          "SELECT content FROM messages WHERE conversation_id = ? AND content LIKE ? LIMIT 3",
          [r.id, "%" + term + "%"]
        );
      } catch (e) { snippets = []; }
      for (var s = 0; s < snippets.length; s++) {
        var snippetText = extractSnippet(snippets[s].content, term);
        if (!snippetText) continue;
        var sn = document.createElement("div");
        sn.className = "search-result-snippet";
        appendHighlightedText(sn, snippetText, term);
        card.appendChild(sn);
      }
      listEl.appendChild(card);
    }
  }

  /* Use the query passed in (driven by the top search box). */
  runSearch(initialTerm);
}

/** Extract a snippet of ~160 chars around the first match in a message's
  * content JSON. Strips non-text blocks. */
function extractSnippet(contentJson, term) {
  var text;
  try {
    var parsed = JSON.parse(contentJson);
    if (Array.isArray(parsed)) {
      text = parsed.filter(function(b) { return b && b.type === "text"; })
                   .map(function(b) { return b.text || ""; })
                   .join(" ");
    } else if (typeof parsed === "string") {
      text = parsed;
    } else {
      text = String(contentJson || "");
    }
  } catch (e) { text = String(contentJson || ""); }
  if (!text) return "";
  var idx = text.toLowerCase().indexOf(term.toLowerCase());
  if (idx === -1) return "";
  var start = Math.max(0, idx - 80);
  var end = Math.min(text.length, idx + term.length + 80);
  var snippet = text.substring(start, end);
  if (start > 0) snippet = "\u2026" + snippet;
  if (end < text.length) snippet = snippet + "\u2026";
  return snippet;
}

/** Append `text` to `el`, with case-insensitive matches of `term` wrapped
  * in <mark> tags. Uses DOM nodes (no innerHTML) so untrusted text is safe. */
function appendHighlightedText(el, text, term) {
  if (!term) { el.appendChild(document.createTextNode(text)); return; }
  var lowText = text.toLowerCase();
  var lowTerm = term.toLowerCase();
  var i = 0;
  while (i < text.length) {
    var hit = lowText.indexOf(lowTerm, i);
    if (hit === -1) {
      el.appendChild(document.createTextNode(text.substring(i)));
      return;
    }
    if (hit > i) el.appendChild(document.createTextNode(text.substring(i, hit)));
    var mark = document.createElement("mark");
    mark.textContent = text.substring(hit, hit + lowTerm.length);
    el.appendChild(mark);
    i = hit + lowTerm.length;
  }
}

/** Return to librarian welcome state. */
function goHome() {
  var changed = setRoute({ mode: "home" });
  var searchBox = document.getElementById("search-box");
  if (searchBox) searchBox.value = "";
  librarianMessages = [];
  /* If setRoute changed the hash, the hashchange handler will render
     home via renderRoute. Only render manually if we were already at
     home (no URL change, no hashchange). Avoids the double-render. */
  if (!changed) renderHome();
}

