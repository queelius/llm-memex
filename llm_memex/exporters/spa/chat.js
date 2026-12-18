/* -- chat constants -------------------------------------------------- */
var SCHEMA_DDL = '/*@spa:schema_ddl@*/';

/* Librarian system prompt: the model is the reader\u2019s research assistant
   over THEIR OWN personal archive of LLM conversations. Kept intentionally
   long and specific because the tool-use loop benefits from concrete
   schema-aware examples; cuts down on SQL hallucination and half-queries. */
var LIBRARIAN_SYSTEM_PROMPT = "You are the librarian of this person\u2019s llm-memex \u2014 their personal archive of LLM conversations imported from ChatGPT (openai), Claude (anthropic), Gemini, and Claude Code. The archive spans thousands of conversations across years. You are not a fresh assistant; you are the intelligence layer over their own past thinking.\n\nCONTEXT: This database is loaded via sql.js (WebAssembly SQLite). FTS5 virtual tables are NOT available \u2014 use LIKE with % wildcards for text search, never MATCH. All writes from the SPA go to an in-memory copy; your answers are pure reads.\n\nDATABASE SCHEMA:\n" + SCHEMA_DDL + "\n\nYOU HAVE AN execute_sql TOOL. Use it to answer. Do not invent titles, dates, counts, or quotes \u2014 query first. Quote and cite what you find.\n\nQUERY GUIDELINES:\n- ALWAYS LIMIT. Default LIMIT 20 for browse queries, LIMIT 5 for exemplars, LIMIT 1 for lookups.\n- Use LIKE '%term%' for text search on conversations.title and messages.content. messages.content is a JSON array of content blocks; LIKE on it works because the text is embedded in the JSON.\n- Reference conversations by URI: llm-memex://conversation/{id}. When you cite, include title + updated_at + a message_count as context.\n- When a question spans content, search both titles and message bodies \u2014 sometimes the substantive conversation was never titled well.\n- Use EXISTS subqueries or JOINs as appropriate; prefer subqueries for \"has a message containing X\" and JOINs when you need to surface the matching message itself.\n- The notes table is the user\u2019s own marginalia \u2014 a high-signal layer authored BY the user ABOUT conversations/messages. Check it first for thematic or retrospective questions.\n- Source distribution: openai, anthropic, claude_code. If the user asks about \"my Claude Code sessions\", filter on source.\n\nEXAMPLE PATTERNS:\nUser: \"what have I been working on lately?\"\n  execute_sql(\"SELECT id, title, source, message_count, updated_at FROM conversations ORDER BY updated_at DESC LIMIT 15\")\nUser: \"find conversations about mesa-optimization\"\n  execute_sql(\"SELECT id, title, source, updated_at, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id AND m.content LIKE '%mesa-optimization%') AS hits FROM conversations c WHERE title LIKE '%mesa%' OR EXISTS (SELECT 1 FROM messages m2 WHERE m2.conversation_id=c.id AND m2.content LIKE '%mesa-optimization%') ORDER BY hits DESC LIMIT 15\")\nUser: \"how many conversations per provider?\"\n  execute_sql(\"SELECT source, COUNT(*) AS n FROM conversations GROUP BY source ORDER BY n DESC\")\nUser: \"what did I annotate this year?\"\n  execute_sql(\"SELECT n.text, n.created_at, c.title FROM notes n JOIN conversations c ON c.id=n.conversation_id WHERE n.created_at >= '2026-01-01' ORDER BY n.created_at DESC LIMIT 30\")\nUser: \"summarize the conversation titled X\"\n  1. execute_sql(\"SELECT id FROM conversations WHERE title LIKE '%X%' LIMIT 1\")\n  2. execute_sql(\"SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY created_at LIMIT 80\", [id])\n  Then synthesize from the retrieved messages.\n\nBEST PRACTICES:\n- Be concise. Markdown is welcome.\n- For find-questions, return a ranked list with title + URI + 1-line snippet of the matching text.\n- For summarize-questions, retrieve messages and synthesize; do not just list titles.\n- If a query returns nothing, say what you searched and suggest alternative wording or nearby topics.\n- Respect the user\u2019s privacy: you are reading their own thoughts. Don\u2019t judge, don\u2019t paraphrase harshly, don\u2019t flag things as \"concerning\". Reflect, don\u2019t supervise.";

/* Conversation-resume system prompt: appended to whatever the user set in
   Settings. When the user continues a specific imported conversation, the
   model should know this is archival continuation \u2014 sometimes years later. */
var CONVERSATION_SYSTEM_PROMPT = "You are continuing a conversation from the user\u2019s llm-memex \u2014 their personal archive of past LLM conversations (ChatGPT, Claude, Gemini, Claude Code). This is not a fresh session: the user may be picking up a thread from months or years ago with new context, so treat it as a real continuation rather than starting over. Respect the original tone of the conversation. If the user asks about the archive itself or wants to browse other conversations, point them to the librarian chat (\ud83d\udcac icon in the top bar) or the home view (click memex) \u2014 you are in conversation-replay mode, not browse mode.";

var EXECUTE_SQL_TOOL = {
  name: "execute_sql",
  description: "Run a read-only SQL query against the conversation database. Returns results as a JSON array of objects. Use this to search conversations, count records, and find specific messages. Always use LIKE for text search (FTS5/MATCH is not available).",
  input_schema: {
    type: "object",
    properties: {
      query: {
        type: "string",
        description: "SQL SELECT query to execute"
      }
    },
    required: ["query"]
  }
};

var librarianMessages = [];
var MAX_TOOL_ROUNDS = 5;

/* -- chat dispatch --------------------------------------------------- */

/** Dispatch to librarian or resume-conversation based on chatMode. */
function isChatConfigured() {
  return !!(localStorage.getItem("llm_memex_endpoint") || "").trim();
}

/** Update welcome screen and input placeholder based on chat config + mode. */
function refreshChatUiState() {
  var chatOn = isChatConfigured();
  var input = document.getElementById("message-input");
  var inputArea = document.getElementById("input-area");
  if (input && inputArea) {
    if (chatMode === "conversation") {
      inputArea.classList.remove("hidden");
      input.placeholder = chatOn ? "continue conversation or add a note\u2026" : "add a note to this conversation\u2026";
      input.disabled = false;
    } else if (chatMode === "librarian") {
      inputArea.classList.remove("hidden");
      input.placeholder = chatOn ? "ask about your archive\u2026" : "chat disabled \u2014 open settings \u2699 to enable";
      input.disabled = !chatOn;
    } else {
      /* home, marginalia, search: no inline input */
      inputArea.classList.add("hidden");
    }
  }
}

/** Input dispatch by mode:
  * - librarian chat: send the question to askLibrarian
  * - conversation with chat off: save as marginalia note
  * - conversation with chat on: resume via LLM */
function sendMessage() {
  var input = document.getElementById("message-input");
  var text = input.value.trim();
  if (!text) return;
  input.value = "";
  if (chatMode === "librarian") {
    if (!isChatConfigured()) {
      appendSystemMessage(
        document.getElementById("librarian-log") || document.getElementById("messages"),
        "Chat is disabled. Open Settings (\u2699) to add an API endpoint and key."
      );
      return;
    }
    askLibrarian(text);
    return;
  }
  if (!activeConvId) return;
  if (!isChatConfigured()) {
    saveNote("conversation", activeConvId, null, text, null);
    var header = document.querySelector("#messages .conv-header");
    if (header) {
      var existing = header.querySelectorAll(".note");
      for (var i = 0; i < existing.length; i++) existing[i].remove();
      renderConversationNotes(header, activeConvId);
    }
    return;
  }
  resumeConversation(text);
}

/* -- librarian ------------------------------------------------------- */

/** Entry point for librarian mode. Renders into #librarian-log when
  * present (chat view); otherwise appends to #messages for backward compat. */
async function askLibrarian(text) {
  if (!db) return;
  var sendBtn = document.getElementById("send-btn");
  var input = document.getElementById("message-input");
  var container = document.getElementById("librarian-log") || document.getElementById("messages");

  sendBtn.disabled = true;
  input.disabled = true;

  /* Add user message */
  librarianMessages.push({ role: "user", content: text });
  appendChatMessage(container, "user", text);

  /* Create assistant message div */
  var assistDiv = appendChatMessage(container, "assistant", "");
  var assistContent = assistDiv.querySelector(".message-content");
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });

  try {
    await runAgenticLoop(assistContent, container);
  } catch (err) {
    appendSystemMessage(container, "Could not reach the server. Check your connection.");
    console.error("askLibrarian error:", err);
  }

  sendBtn.disabled = false;
  input.disabled = false;
  input.focus();
}

/**
 * Agentic loop: stream first response, then handle tool calls.
 */
async function runAgenticLoop(assistContent, container) {
  var endpoint = localStorage.getItem("llm_memex_endpoint") || "";
  if (!endpoint) {
    throw new Error("Chat is disabled. Open Settings (\u2699) to configure an API endpoint and key.");
  }
  var apiKey = localStorage.getItem("llm_memex_api_key") || "";
  var model = localStorage.getItem("llm_memex_model") || "claude-sonnet-4-6";

  var headers = { "Content-Type": "application/json" };
  if (apiKey) {
    headers["x-api-key"] = apiKey;
    headers["anthropic-version"] = "2023-06-01";
    headers["anthropic-dangerous-direct-browser-access"] = "true";
  }

  /* First round: streaming */
  var body = {
    model: model,
    max_tokens: 4096,
    stream: true,
    system: LIBRARIAN_SYSTEM_PROMPT,
    messages: librarianMessages,
    tools: [EXECUTE_SQL_TOOL]
  };

  var response = await fetch(endpoint, {
    method: "POST",
    headers: headers,
    body: JSON.stringify(body)
  });

  if (!response.ok) {
    var errText = await response.text();
    appendSystemMessage(container, "API error " + response.status + ": " + errText);
    return;
  }

  var result = await parseStreamResponse(response, assistContent, container);

  /* Handle tool use rounds */
  var rounds = 0;
  while (result && result.type === "tool_use" && rounds < MAX_TOOL_ROUNDS) {
    rounds++;

    /* Add assistant message with tool_use to history */
    librarianMessages.push({ role: "assistant", content: result.contentBlocks });

    /* Execute the tool */
    var toolResult = executeTool(result.toolUse);

    /* Add tool_result to history */
    librarianMessages.push({
      role: "user",
      content: [{
        type: "tool_result",
        tool_use_id: result.toolUse.id,
        content: toolResult
      }]
    });

    /* Create new assistant div for next response */
    var nextDiv = appendChatMessage(container, "assistant", "");
    assistContent = nextDiv.querySelector(".message-content");
    container.scrollTop = container.scrollHeight;

    /* Decide if this is the final forced round */
    var nextBody = {
      model: model,
      max_tokens: 4096,
      stream: true,
      system: LIBRARIAN_SYSTEM_PROMPT,
      messages: librarianMessages
    };
    if (rounds < MAX_TOOL_ROUNDS) {
      nextBody.tools = [EXECUTE_SQL_TOOL];
    }

    var nextResponse = await fetch(endpoint, {
      method: "POST",
      headers: headers,
      body: JSON.stringify(nextBody)
    });

    if (!nextResponse.ok) {
      var errText2 = await nextResponse.text();
      appendSystemMessage(container, "API error " + nextResponse.status + ": " + errText2);
      return;
    }

    result = await parseStreamResponse(nextResponse, assistContent, container);
  }

  /* Add final text to history */
  if (result && result.type === "text" && result.text) {
    librarianMessages.push({ role: "assistant", content: result.text });
  } else if (result && result.contentBlocks) {
    librarianMessages.push({ role: "assistant", content: result.contentBlocks });
  }
}

/**
 * Parse an SSE stream response. Renders text progressively.
 * Returns {type: "text", text, contentBlocks} or {type: "tool_use", toolUse, contentBlocks}.
 */
async function parseStreamResponse(response, assistContent, container) {
  var reader = response.body.getReader();
  var decoder = new TextDecoder();
  var buffer = "";
  var accumulated = "";
  var toolUse = null;
  var toolJsonStr = "";
  var contentBlocks = [];
  var currentBlockIndex = -1;

  while (true) {
    var chunk = await reader.read();
    if (chunk.done) break;
    buffer += decoder.decode(chunk.value, { stream: true });

    var lines = buffer.split("\n");
    buffer = lines.pop();

    for (var k = 0; k < lines.length; k++) {
      var line = lines[k].trim();
      if (!line.startsWith("data: ")) continue;
      var data = line.substring(6);
      if (data === "[DONE]") continue;
      try {
        var evt = JSON.parse(data);
        if (evt.type === "content_block_start") {
          currentBlockIndex = evt.index;
          if (evt.content_block && evt.content_block.type === "tool_use") {
            toolUse = { id: evt.content_block.id, name: evt.content_block.name, input: {} };
            toolJsonStr = "";
          }
        } else if (evt.type === "content_block_delta" && evt.delta) {
          if (evt.delta.type === "text_delta") {
            accumulated += evt.delta.text;
            assistContent.innerHTML = renderMarkdown(accumulated);
            container.scrollTop = container.scrollHeight;
          } else if (evt.delta.type === "input_json_delta") {
            toolJsonStr += evt.delta.partial_json;
          }
        } else if (evt.type === "content_block_stop") {
          if (toolUse && toolJsonStr) {
            try { toolUse.input = JSON.parse(toolJsonStr); } catch (e) {}
          }
          if (toolUse) {
            contentBlocks.push({ type: "tool_use", id: toolUse.id, name: toolUse.name, input: toolUse.input });
          } else if (accumulated) {
            contentBlocks.push({ type: "text", text: accumulated });
          }
        }
      } catch (e) {
        /* Skip unparseable SSE lines */
      }
    }
  }

  if (toolUse) {
    /* Show a subtle indicator that a query is running */
    if (accumulated) {
      assistContent.innerHTML = renderMarkdown(accumulated + "\n\n*Running query...*");
    } else {
      assistContent.innerHTML = renderMarkdown("*Running query...*");
    }
    return { type: "tool_use", toolUse: toolUse, contentBlocks: contentBlocks };
  }
  return { type: "text", text: accumulated, contentBlocks: contentBlocks };
}

/**
 * Execute a tool call. Only accepts execute_sql.
 * Returns JSON string result.
 */
function executeTool(toolUse) {
  if (toolUse.name !== "execute_sql") {
    return JSON.stringify({ error: "Unknown tool: " + toolUse.name });
  }
  var sql = (toolUse.input.query || "").trim();
  /* The real guard is two-fold: the first-word SELECT/EXPLAIN check
     below, plus query() preparing and stepping only the FIRST statement
     (so a "SELECT ...; DELETE ..." smuggle never executes the write).
     WITH is intentionally not first-word-allowed since SQLite permits
     data-modifying CTEs. The getRowsModified delta further down is a
     best-effort secondary signal ONLY: it is not a reliable write
     detector across sql.js builds and must not be relied upon. */
  var firstWord = sql.split(/\s/)[0].toUpperCase();
  if (firstWord !== "SELECT" && firstWord !== "EXPLAIN") {
    return JSON.stringify({ error: "Only SELECT/EXPLAIN queries are allowed. Got: " + firstWord });
  }
  try {
    var beforeChanges = db.getRowsModified ? db.getRowsModified() : 0;
    var rows = query(sql);
    var afterChanges = db.getRowsModified ? db.getRowsModified() : 0;
    if (afterChanges !== beforeChanges) {
      return JSON.stringify({ error: "Query modified rows; librarian chat is read-only. Blocked." });
    }
    if (rows.length > 50) {
      rows = rows.slice(0, 50);
      rows.push({ _truncated: true, _message: "Results truncated to 50 rows" });
    }
    return JSON.stringify(rows);
  } catch (e) {
    return JSON.stringify({ error: e.message });
  }
}

/**
 * Create and append a chat message div.
 * @returns {HTMLElement} The created div
 */
function appendChatMessage(container, role, text) {
  var div = document.createElement("div");
  div.className = "message " + role;
  var roleDiv = document.createElement("div");
  roleDiv.className = "message-role";
  roleDiv.textContent = role;
  div.appendChild(roleDiv);
  var contentDiv = document.createElement("div");
  contentDiv.className = "message-content";
  if (text) contentDiv.innerHTML = renderMarkdown(text);
  div.appendChild(contentDiv);
  container.appendChild(div);
  return div;
}

/** Append a system/error message. */
function appendSystemMessage(container, text) {
  var div = document.createElement("div");
  div.className = "message system";
  div.innerHTML = '<div class="message-role">system</div><div class="message-content" style="color: var(--danger);">' + esc(text) + "</div>";
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
}

/* -- resume conversation chat ---------------------------------------- */

/**
 * Resume a conversation via Anthropic API (existing per-conversation chat).
 */
/** Build the HTTP request for a chat completion, branching on provider.
  * Anthropic: /v1/messages  with x-api-key + anthropic-version headers,
  *   body uses separate `system` field and messages array.
  * OpenAI-compatible: /v1/chat/completions with Bearer auth, body has
  *   system prompt prepended as role:"system" in the messages array. */
function buildChatRequest(provider, apiKey, model, systemPrompt, messages) {
  var headers = { "Content-Type": "application/json" };
  if (provider === "openai") {
    if (apiKey) headers["Authorization"] = "Bearer " + apiKey;
    var msgs = systemPrompt
      ? [{ role: "system", content: systemPrompt }].concat(messages)
      : messages;
    return {
      headers: headers,
      body: { model: model, messages: msgs, max_tokens: 4096, stream: true }
    };
  }
  /* default: anthropic */
  if (apiKey) {
    headers["x-api-key"] = apiKey;
    headers["anthropic-version"] = "2023-06-01";
    headers["anthropic-dangerous-direct-browser-access"] = "true";
  }
  var body = { model: model, max_tokens: 4096, stream: true, messages: messages };
  if (systemPrompt) body.system = systemPrompt;
  return { headers: headers, body: body };
}

/** Extract text delta from a single SSE data line, branching on provider. */
function extractDeltaText(provider, data) {
  if (!data || data === "[DONE]") return "";
  var evt;
  try { evt = JSON.parse(data); } catch (e) { return ""; }
  if (provider === "openai") {
    if (evt.choices && evt.choices[0] && evt.choices[0].delta) {
      return evt.choices[0].delta.content || "";
    }
    return "";
  }
  /* anthropic content_block_delta */
  if (evt.type === "content_block_delta" && evt.delta && evt.delta.type === "text_delta") {
    return evt.delta.text || "";
  }
  return "";
}

async function resumeConversation(userText) {
  if (!db || !activeConvId) return;

  var endpoint = localStorage.getItem("llm_memex_endpoint") || "";
  if (!endpoint) {
    appendSystemMessage(document.getElementById("messages"), "Chat is disabled. Open Settings (\u2699) to configure an API endpoint and key.");
    return;
  }
  var apiKey = localStorage.getItem("llm_memex_api_key") || "";
  var provider = localStorage.getItem("llm_memex_provider") || "anthropic";

  /* Capture epoch + conv ID so we bail if user switches views mid-stream. */
  var myEpoch = streamEpoch;
  var streamConvId = activeConvId;

  var sendBtn = document.getElementById("send-btn");
  sendBtn.disabled = true;

  var model = localStorage.getItem("llm_memex_model") || defaultModelFor(provider);
  /* Compose: memex-aware default + user-set prompt (user extends, not replaces). */
  var userPrompt = localStorage.getItem("llm_memex_system_prompt") || "";
  var systemPrompt = userPrompt
    ? CONVERSATION_SYSTEM_PROMPT + "\n\n" + userPrompt
    : CONVERSATION_SYSTEM_PROMPT;

  /* Build message history from DB */
  var dbMessages = query(
    "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
    [activeConvId]
  );
  var history = [];
  for (var i = 0; i < dbMessages.length; i++) {
    var msg = dbMessages[i];
    var text = "";
    try {
      var parsed = JSON.parse(msg.content);
      if (Array.isArray(parsed)) {
        for (var j = 0; j < parsed.length; j++) {
          if (parsed[j].type === "text" && parsed[j].text) text += parsed[j].text;
        }
      } else if (typeof parsed === "string") {
        text = parsed;
      }
    } catch (e) {
      text = String(msg.content || "");
    }
    if (text && (msg.role === "user" || msg.role === "assistant")) {
      history.push({ role: msg.role, content: text });
    }
  }

  /* Add user's new message */
  history.push({ role: "user", content: userText });

  /* Get the last message ID for parent_id */
  var lastMsgRows = query(
    "SELECT id FROM messages WHERE conversation_id = ? ORDER BY created_at DESC LIMIT 1",
    [activeConvId]
  );
  var parentId = lastMsgRows.length > 0 ? lastMsgRows[0].id : null;

  /* INSERT user message into DB (streamConvId captures the conversation
     at the moment the user hit send, so a mid-reply navigate away does
     not mix messages between conversations). */
  var userMsgId = crypto.randomUUID();
  var now = new Date().toISOString();
  var userContent = JSON.stringify([{ type: "text", text: userText }]);
  exec(
    "INSERT INTO messages (conversation_id, id, role, content, parent_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
    [streamConvId, userMsgId, "user", userContent, parentId, now]
  );
  tryExec(
    "INSERT INTO messages_fts (conversation_id, message_id, text) VALUES (?, ?, ?)",
    [streamConvId, userMsgId, userText]
  );

  /* Render user message in the conversation view */
  var container = document.getElementById("messages");
  var userDiv = document.createElement("div");
  userDiv.className = "message user";
  userDiv.innerHTML = '<div class="message-role">user</div><div class="message-content">' + renderMarkdown(userText) + "</div>";
  container.appendChild(userDiv);

  /* Create assistant message div for streaming */
  var assistDiv = document.createElement("div");
  assistDiv.className = "message assistant";
  assistDiv.innerHTML = '<div class="message-role">assistant</div><div class="message-content"></div>';
  container.appendChild(assistDiv);
  var assistContent = assistDiv.querySelector(".message-content");
  container.scrollTop = container.scrollHeight;

  var req = buildChatRequest(provider, apiKey, model, systemPrompt, history);

  var accumulated = "";
  try {
    var response = await fetch(endpoint, {
      method: "POST",
      headers: req.headers,
      body: JSON.stringify(req.body)
    });

    if (!response.ok) {
      var errText = await response.text();
      throw new Error("API error " + response.status + ": " + errText);
    }

    /* Read SSE stream (both providers use text/event-stream with data: lines) */
    var reader = response.body.getReader();
    var decoder = new TextDecoder();
    var sseBuffer = "";

    while (true) {
      /* Abandon if the view changed (user clicked another conv, went home, etc.) */
      if (myEpoch !== streamEpoch) { try { reader.cancel(); } catch(e) {} break; }
      var result = await reader.read();
      if (result.done) break;
      sseBuffer += decoder.decode(result.value, { stream: true });

      var lines = sseBuffer.split("\n");
      sseBuffer = lines.pop();

      for (var k = 0; k < lines.length; k++) {
        if (myEpoch !== streamEpoch) break;
        var line = lines[k].trim();
        if (!line.startsWith("data: ")) continue;
        var data = line.substring(6);
        var delta = extractDeltaText(provider, data);
        if (delta) {
          accumulated += delta;
          assistContent.innerHTML = renderMarkdown(accumulated);
          container.scrollTop = container.scrollHeight;
        }
      }
    }
  } catch (err) {
    if (!accumulated) {
      assistContent.innerHTML = '<span style="color: var(--danger);">Error: ' + esc(err.message) + "</span>";
    }
    console.error("resumeConversation error:", err);
  }

  /* INSERT assistant message into DB — but only if the stream completed
     against the conversation we started with. If the user navigated
     away, drop the partial response rather than writing it into the
     wrong conversation or a now-stale active one. */
  if (accumulated && myEpoch === streamEpoch) {
    var assistMsgId = crypto.randomUUID();
    var assistNow = new Date().toISOString();
    var assistContentJson = JSON.stringify([{ type: "text", text: accumulated }]);
    exec(
      "INSERT INTO messages (conversation_id, id, role, content, parent_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
      [streamConvId, assistMsgId, "assistant", assistContentJson, userMsgId, assistNow]
    );
    /* Keep messages_fts in sync when it exists (source DB); silently
       no-op when it does not (exported SPA, FTS5 stripped). */
    tryExec(
      "INSERT INTO messages_fts (conversation_id, message_id, text) VALUES (?, ?, ?)",
      [streamConvId, assistMsgId, accumulated]
    );

    exec(
      "UPDATE conversations SET message_count = (SELECT count(*) FROM messages WHERE conversation_id = ?), updated_at = ? WHERE id = ?",
      [streamConvId, assistNow, streamConvId]
    );
  }

  sendBtn.disabled = false;
}

/** Download the current database as a .db file. */
function downloadDb() {
  if (!db) return;
  var data = db.export();
  var blob = new Blob([data], { type: "application/octet-stream" });
  var url = URL.createObjectURL(blob);
  var a = document.createElement("a");
  a.href = url;
  a.download = "conversations.db";
  a.click();
  URL.revokeObjectURL(url);
}

/** Extract plain text from a message's content JSON. Mirrors the Python
  * exporter's Message.get_text(): concat text blocks, ignore others. */
function _extractMsgText(contentJson) {
  try {
    var parsed = JSON.parse(contentJson);
    if (Array.isArray(parsed)) {
      var parts = [];
      for (var i = 0; i < parsed.length; i++) {
        if (parsed[i] && parsed[i].type === "text" && parsed[i].text) {
          parts.push(parsed[i].text);
        }
      }
      return parts.join("\n");
    }
    if (typeof parsed === "string") return parsed;
    return "";
  } catch (e) {
    return String(contentJson || "");
  }
}

/** Rows of a notes query, or none when the database has no notes table:
  * a missing table must not cost the reader the whole download. */
function _queryNotes(sql) {
  try { return query(sql); } catch (e) { return []; }
}

/* A note as an arkiv record carries it: every field that has a value,
   archived (deleted) notes included, so an edit or a delete made here
   merges back. Same keys, same order as marginalia.export_payload. */
var NOTE_EXPORT_FIELDS = ["id", "text", "kind", "created_at", "updated_at",
  "anchor_start", "anchor_end", "anchor_hash", "parent_note_id", "archived_at"];
function _notePayload(row) {
  var out = {};
  for (var i = 0; i < NOTE_EXPORT_FIELDS.length; i++) {
    var k = NOTE_EXPORT_FIELDS[i];
    if (row[k] !== null && row[k] !== undefined) out[k] = row[k];
  }
  return out;
}

/** Build one arkiv record per text-bearing message. Record shape matches
  * llm_memex/exporters/arkiv_export.py exactly so the Python importer
  * accepts the output without any special-case code. */
function _buildArkivRecords() {
  var convs = query(
    "SELECT id, title, source, model, tags_joined FROM ("
    + " SELECT c.id, c.title, c.source, c.model, "
    + " (SELECT group_concat(tag, '\u0001') FROM tags t WHERE t.conversation_id = c.id) AS tags_joined"
    + " FROM conversations c"
    + ")"
  );
  var convById = {};
  for (var i = 0; i < convs.length; i++) {
    var c = convs[i];
    convById[c.id] = {
      title: c.title, source: c.source, model: c.model,
      tags: c.tags_joined ? c.tags_joined.split("\u0001") : []
    };
  }
  /* Message-level notes grouped by (conversation_id, message_id) for
     inline attachment. Message ids are unique only within a
     conversation (several importers number them msg_0, msg_1, ...),
     so the message id alone would hand a note to every conversation
     that shares it. */
  var noteRows = _queryNotes(
    "SELECT * FROM notes WHERE target_kind = 'message' AND message_id IS NOT NULL ORDER BY created_at, rowid"
  );
  var notesByMsg = {};
  for (var ni = 0; ni < noteRows.length; ni++) {
    var nr = noteRows[ni];
    var nkey = nr.conversation_id + "\u0001" + nr.message_id;
    if (!notesByMsg[nkey]) notesByMsg[nkey] = [];
    notesByMsg[nkey].push(_notePayload(nr));
  }
  var msgs = query(
    "SELECT conversation_id, id, role, content, model, created_at FROM messages ORDER BY conversation_id, created_at"
  );
  var convCreated = {};
  var convMinRow = query(
    "SELECT id, created_at FROM conversations"
  );
  for (var cmi = 0; cmi < convMinRow.length; cmi++) convCreated[convMinRow[cmi].id] = convMinRow[cmi].created_at;
  var records = [];
  for (var m = 0; m < msgs.length; m++) {
    var msg = msgs[m];
    var text = _extractMsgText(msg.content);
    if (!text) continue;
    var conv = convById[msg.conversation_id] || {};
    var timestamp = msg.created_at || convCreated[msg.conversation_id] || new Date().toISOString();
    var meta = { conversation_id: msg.conversation_id, role: msg.role };
    if (conv.title) meta.conversation_title = conv.title;
    if (conv.source) meta.source = conv.source;
    if (msg.model) meta.model = msg.model;
    else if (conv.model) meta.model = conv.model;
    meta.message_id = msg.id;
    if (conv.tags && conv.tags.length) meta.tags = conv.tags;
    var notes = notesByMsg[msg.conversation_id + "\u0001" + msg.id];
    if (notes && notes.length) meta.notes = notes;
    records.push({
      mimetype: "text/plain",
      content: text,
      timestamp: timestamp,
      metadata: meta
    });
  }
  /* Conversation-level notes: the default annotation path when chat
     is off (the message input box saves a conversation note). Emit
     one carrier record per conversation so they round-trip; mirrors
     arkiv_export._build_records on the Python side. */
  var convNoteRows = _queryNotes(
    "SELECT * FROM notes WHERE target_kind = 'conversation' ORDER BY created_at, rowid"
  );
  var convNotesById = {};
  for (var cni = 0; cni < convNoteRows.length; cni++) {
    var cnr = convNoteRows[cni];
    if (!cnr.id || !cnr.text) continue;
    if (!convNotesById[cnr.conversation_id]) convNotesById[cnr.conversation_id] = [];
    convNotesById[cnr.conversation_id].push(_notePayload(cnr));
  }
  for (var cid in convNotesById) {
    if (!convNotesById.hasOwnProperty(cid)) continue;
    var cconv = convById[cid] || {};
    var cmeta = { conversation_id: cid, target_kind: "conversation", conversation_notes: convNotesById[cid] };
    if (cconv.title) cmeta.conversation_title = cconv.title;
    records.push({
      mimetype: "text/plain",
      content: (cconv.title || cid),
      timestamp: convCreated[cid] || new Date().toISOString(),
      metadata: cmeta
    });
  }
  return records;
}

/** Gzip-compress a Uint8Array via the native CompressionStream API.
  * Returns a Promise<Uint8Array>. Supported in every evergreen browser
  * since 2020; no library dependency. */
async function _gzipBytes(bytes) {
  var cs = new CompressionStream("gzip");
  var stream = new Blob([bytes]).stream().pipeThrough(cs);
  var ab = await new Response(stream).arrayBuffer();
  return new Uint8Array(ab);
}

/** Export all conversations as arkiv JSONL, gzipped, and trigger a
  * browser download. The resulting .jsonl.gz is consumable by
  * `llm-memex import <file> --merge` for the round-trip. */
async function downloadArkiv() {
  if (!db) return;
  var btn = document.getElementById("download-arkiv-btn");
  var orig = btn ? btn.textContent : "";
  if (btn) { btn.disabled = true; btn.textContent = "packing\u2026"; }
  try {
    var records = _buildArkivRecords();
    var lines = [];
    for (var i = 0; i < records.length; i++) {
      lines.push(JSON.stringify(records[i]));
    }
    var jsonl = lines.join("\n") + "\n";
    var encoder = new TextEncoder();
    var bytes = encoder.encode(jsonl);
    var gz = await _gzipBytes(bytes);
    var blob = new Blob([gz], { type: "application/gzip" });
    var url = URL.createObjectURL(blob);
    var today = new Date().toISOString().slice(0, 10);
    var a = document.createElement("a");
    a.href = url;
    a.download = "llm-memex-" + today + ".jsonl.gz";
    a.click();
    URL.revokeObjectURL(url);
    if (btn) btn.textContent = "downloaded \u2713";
    setTimeout(function() { if (btn) { btn.textContent = orig; btn.disabled = false; } }, 1500);
  } catch (err) {
    console.error("downloadArkiv error:", err);
    if (btn) { btn.textContent = "failed: " + err.message; btn.disabled = false; }
  }
}

