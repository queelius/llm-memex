/* -- notes (marginalia) ---------------------------------------------- */

/* Notes cache: { conversation_id: [note, ...] } */
var notesCache = {};

/** Make sure the loaded database has a notes table with archived_at,
  * so saving, deleting (archiving) a note and downloading arkiv work
  * on every archive: a --no-notes bundle from before notes were kept
  * as an empty table, a bundle from before notes could be archived, or
  * a pre-notes DB opened from disk. Only the in-memory copy changes. */
function ensureNotesTable() {
  try {
    db.run(
      "CREATE TABLE IF NOT EXISTS notes ("
      + " id TEXT PRIMARY KEY,"
      + " target_kind TEXT NOT NULL CHECK (target_kind IN ('message', 'conversation')),"
      + " conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,"
      + " message_id TEXT, text TEXT NOT NULL,"
      + " created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL,"
      + " kind TEXT NOT NULL DEFAULT 'freeform',"
      + " anchor_start INTEGER, anchor_end INTEGER, anchor_hash TEXT,"
      + " parent_note_id TEXT REFERENCES notes(id) ON DELETE CASCADE,"
      + " archived_at DATETIME)"
    );
  } catch (e) {
    console.warn("could not create the notes table:", e.message);
  }
  var hasArchived = false;
  try {
    var cols = query("SELECT name FROM pragma_table_info('notes')");
    for (var i = 0; i < cols.length; i++) if (cols[i].name === "archived_at") hasArchived = true;
    if (!hasArchived) db.run("ALTER TABLE notes ADD COLUMN archived_at DATETIME");
  } catch (e) {
    console.warn("could not add notes.archived_at:", e.message);
  }
}

function loadNotesForConversation(convId) {
  try {
    var rows = query("SELECT id, target_kind, conversation_id, message_id, text, created_at, updated_at FROM notes WHERE conversation_id = ? AND archived_at IS NULL", [convId]);
    notesCache[convId] = rows;
    return rows;
  } catch (e) {
    /* DB may lack notes table (pre-0.11.0 archives) */
    notesCache[convId] = [];
    return [];
  }
}

/** Append a list of note rows to `container` as .note divs. Shared between
  * message-scoped (renderNotesForMessage) and conversation-scoped
  * (renderConversationNotes) renderers since the card DOM is identical. */
function appendNoteCards(container, notes) {
  for (var i = 0; i < notes.length; i++) {
    var n = notes[i];
    var div = document.createElement("div");
    div.className = "note";
    div.setAttribute("data-note-id", n.id);
    div.innerHTML = '<span class="note-text">' + esc(n.text) + '</span>'
      + '<span class="note-meta">' + fmtDate(n.created_at) + '</span>'
      + '<span class="note-actions">'
      + '<button data-action="edit-note" title="edit">edit</button>'
      + '<button data-action="delete-note" title="delete">del</button>'
      + '</span>';
    container.appendChild(div);
  }
}

function renderNotesForMessage(container, convId, msgId) {
  var notes = (notesCache[convId] || []).filter(function(n) { return n.message_id === msgId; });
  appendNoteCards(container, notes);
}

function renderConversationNotes(container, convId) {
  var notes = (notesCache[convId] || []).filter(function(n) { return n.target_kind === "conversation"; });
  appendNoteCards(container, notes);
}

/** Build an add-note button markup. IDs go through escAttr so they cannot
  * break out of the attribute even when they contain quotes/backslashes.
  * The click is dispatched via delegated listener (see wireNoteDelegation). */
function addNoteBtn(targetKind, convId, msgId) {
  var attrs = 'class="add-note-btn" data-action="add-note"'
    + ' data-target-kind="' + escAttr(targetKind) + '"'
    + ' data-conv-id="' + escAttr(convId || "") + '"'
    + (msgId ? ' data-msg-id="' + escAttr(msgId) + '"' : "")
    + ' title="add note"';
  return '<button ' + attrs + '>&#9998;</button>';
}

/** Delegated listener: any click on a .add-note-btn reads data-* attrs and
  * calls openNoteComposer. Reads from DOM attributes, so no string interpolation
  * of user-controlled values into executable code. Wired once at startup. */
var noteDelegationWired = false;
function wireNoteDelegation() {
  if (noteDelegationWired) return;
  noteDelegationWired = true;
  document.addEventListener("click", function(ev) {
    var addBtn = ev.target.closest(".add-note-btn[data-action=\"add-note\"]");
    if (addBtn) {
      openNoteComposer(
        addBtn.getAttribute("data-target-kind"),
        addBtn.getAttribute("data-conv-id"),
        addBtn.getAttribute("data-msg-id") || null,
        addBtn
      );
      return;
    }
    var editBtn = ev.target.closest("[data-action=\"edit-note\"]");
    if (editBtn) {
      var ec = editBtn.closest(".note");
      if (ec) editNote(ec.getAttribute("data-note-id"), editBtn);
      return;
    }
    var delBtn = ev.target.closest("[data-action=\"delete-note\"]");
    if (delBtn) {
      var dc = delBtn.closest(".note");
      if (dc) deleteNoteUI(dc.getAttribute("data-note-id"), delBtn);
      return;
    }
  });
}

function openNoteComposer(targetKind, convId, msgId, btn) {
  var existing = btn.parentElement.querySelector(".note-composer");
  if (existing) { existing.remove(); return; }
  var composer = document.createElement("div");
  composer.className = "note-composer";
  var ta = document.createElement("textarea");
  ta.placeholder = "Write a note...";
  var saveBtn = document.createElement("button");
  saveBtn.className = "btn btn-primary";
  saveBtn.textContent = "Save";
  saveBtn.onclick = function() {
    var text = ta.value.trim();
    if (!text) return;
    saveNote(targetKind, convId, msgId, text);
    composer.remove();
    if (activeConvId) openConversation(activeConvId);
  };
  var cancelBtn = document.createElement("button");
  cancelBtn.className = "btn";
  cancelBtn.textContent = "Cancel";
  cancelBtn.onclick = function() { composer.remove(); };
  composer.appendChild(ta);
  composer.appendChild(saveBtn);
  composer.appendChild(cancelBtn);
  btn.parentElement.appendChild(composer);
  ta.focus();
}

/** Try a SQL statement; swallow errors from missing tables. FTS5 tables
  * are stripped on HTML export (sql.js has no FTS5), so note writes
  * must continue silently when notes_fts does not exist. */
function tryExec(sql, params) {
  try { db.run(sql, params || []); } catch (e) { /* tolerated */ }
}

function saveNote(targetKind, convId, msgId, text, noteId) {
  var id = noteId || crypto.randomUUID();
  var now = new Date().toISOString();
  if (noteId) {
    exec("UPDATE notes SET text = ?, updated_at = ? WHERE id = ?", [text, now, noteId]);
    tryExec("DELETE FROM notes_fts WHERE note_id = ?", [noteId]);
    tryExec("INSERT INTO notes_fts (note_id, conversation_id, message_id, text) VALUES (?, ?, ?, ?)",
      [noteId, convId, msgId, text]);
  } else {
    exec("INSERT INTO notes (id, target_kind, conversation_id, message_id, text, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
      [id, targetKind, convId, msgId, text, now, now]);
    tryExec("INSERT INTO notes_fts (note_id, conversation_id, message_id, text) VALUES (?, ?, ?, ?)",
      [id, convId, msgId, text]);
  }
}

/** Deleting a note archives it (soft delete): the row stays, with
  * archived_at and updated_at set, so the arkiv download carries the
  * deletion back to the owner's archive instead of losing it. */
function deleteNoteUI(noteId, btn) {
  if (!confirm("Delete this note?")) return;
  archiveNote(noteId);
  var noteDiv = btn.closest(".note");
  if (noteDiv) noteDiv.remove();
}

function archiveNote(noteId) {
  var now = new Date().toISOString();
  exec("UPDATE notes SET archived_at = ?, updated_at = ? WHERE id = ? AND archived_at IS NULL",
    [now, now, noteId]);
  tryExec("DELETE FROM notes_fts WHERE note_id = ?", [noteId]);
}

function editNote(noteId, btn) {
  var noteDiv = btn.closest(".note");
  var textSpan = noteDiv.querySelector(".note-text");
  var currentText = textSpan.textContent;
  var ta = document.createElement("textarea");
  ta.className = "note-composer";
  ta.style.width = "100%";
  ta.value = currentText;
  textSpan.replaceWith(ta);
  ta.focus();
  var actions = noteDiv.querySelector(".note-actions");
  if (actions) actions.style.display = "none";
  var meta = noteDiv.querySelector(".note-meta");
  function finishEdit() {
    var newText = ta.value.trim();
    if (newText && newText !== currentText) {
      /* Single SELECT — two separate queries race if the note is deleted
         mid-edit, and passing null for target_kind caused saveNote to
         silently reclassify the note in the FTS reindex path. */
      var rows = query(
        "SELECT target_kind, conversation_id, message_id FROM notes WHERE id = ?",
        [noteId]
      );
      if (rows.length) {
        var r = rows[0];
        saveNote(r.target_kind, r.conversation_id, r.message_id, newText, noteId);
      }
    }
    var span = document.createElement("span");
    span.className = "note-text";
    span.textContent = newText || currentText;
    ta.replaceWith(span);
    if (actions) actions.style.display = "";
  }
  ta.addEventListener("blur", finishEdit);
}

