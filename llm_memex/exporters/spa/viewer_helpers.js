
var TOO_LARGE_NOTICE = "This archive is too large for the browser viewer. " +
  "Read it from the text/ folder (Markdown) or the data/ folder " +
  "(conversations.db, a SQLite database, and the arkiv JSONL) next to this " +
  "site/ folder, or open a .db file here.";

/**
 * Decode a base64 string to bytes.
 * @param {string} b64
 * @returns {Uint8Array}
 */
function base64ToBytes(b64) {
  var bin = atob(b64);
  var out = new Uint8Array(bin.length);
  for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/**
 * sql.js config: the wasm bytes from sql-wasm-binary.js when that script
 * ran (no fetch, so it works from file://), else the sibling wasm file.
 */
function sqlJsConfig() {
  var b64 = window.LLM_MEMEX_WASM_B64;
  if (typeof b64 === "string" && b64.length > 0) {
    var bytes = base64ToBytes(b64);
    window.LLM_MEMEX_WASM_B64 = null;
    return { wasmBinary: bytes };
  }
  return { locateFile: function() { return WASM_URL; } };
}

/**
 * A media path under MEDIA_BASE, or "" when the path is absolute or has a
 * dot-dot segment (it would leave the media folder).
 * @param {string} rest - Path relative to the media folder
 * @returns {string}
 */
function localMediaUrl(rest) {
  if (/^[\/\\]/.test(rest)) return "";
  if (/(^|[\/\\])(\.|%2e){2}([\/\\]|$)/i.test(rest)) return "";
  return MEDIA_BASE + rest;
}

/** Path of DB chunk script i, e.g. db/000.js (matches _longecho_site). */
function dbChunkName(i) {
  var s = String(i);
  while (s.length < 3) s = "0" + s;
  return "db/" + s + ".js";
}

/**
 * Load db/000.js ... in order. Each script calls llmMemexDbChunk(i, b64).
 * Resolves with the decoded slices in index order; rejects naming the first
 * chunk file that failed to load or did not deliver its slice.
 * @returns {Promise<Array<Uint8Array>>}
 */
function loadDbChunks() {
  return new Promise(function(resolve, reject) {
    var slices = new Array(DB_CHUNKS);
    window.llmMemexDbChunk = function(index, b64) {
      if (index === Math.floor(index) && index >= 0 && index < DB_CHUNKS && !slices[index]) {
        slices[index] = base64ToBytes(b64);
      }
    };
    function loadChunk(i) {
      if (i >= DB_CHUNKS) {
        window.llmMemexDbChunk = undefined;
        resolve(slices);
        return;
      }
      var name = dbChunkName(i);
      var tag = document.createElement("script");
      tag.src = name;
      tag.onload = function() {
        tag.parentNode.removeChild(tag);
        if (!slices[i]) {
          reject(new Error(name + " did not deliver chunk " + i));
          return;
        }
        loadChunk(i + 1);
      };
      tag.onerror = function() {
        reject(new Error("could not load " + name));
      };
      document.head.appendChild(tag);
    }
    loadChunk(0);
  });
}

/**
 * Open the file picker with a message above its controls. The message is
 * shown there only; the loading line behind the picker is cleared.
 * @param {Object} SQL - Initialized sql.js module
 * @param {string} message
 */
function showPickerNotice(SQL, message) {
  showFilePicker(SQL);
  document.getElementById("loading").textContent = "";
  var inner = document.getElementById("drop-zone-inner");
  var note = document.getElementById("drop-zone-notice");
  if (!note) {
    note = document.createElement("p");
    note.id = "drop-zone-notice";
    note.style.fontSize = "var(--font-size-sm)";
    note.style.maxWidth = "36em";
    inner.insertBefore(note, inner.firstChild);
  }
  note.textContent = message;
}

/**
 * Load the DB from chunk scripts, gunzip it, and open it. DB_CHUNKS = 0
 * means the exporter left the DB out (too large): show the picker instead.
 * @param {Object} SQL - Initialized sql.js module
 */
async function openChunkedDb(SQL) {
  if (DB_CHUNKS === 0) {
    showPickerNotice(SQL, TOO_LARGE_NOTICE);
    return;
  }
  document.getElementById("loading").textContent = "loading archive…";
  try {
    var slices = await loadDbChunks();
    var stream = new Blob(slices).stream().pipeThrough(new DecompressionStream("gzip"));
    var buf = await new Response(stream).arrayBuffer();
    db = new SQL.Database(new Uint8Array(buf));
  } catch (e) {
    console.error("loading the archive failed:", e);
    showPickerNotice(SQL, "could not open the archive: " + e.message);
    return;
  }
  onDbLoaded();
}

