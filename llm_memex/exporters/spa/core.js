/* -- globals --------------------------------------------------------- */
var db = null;
var WASM_URL = "sql-wasm.wasm";

/* -- query helpers --------------------------------------------------- */

/**
 * Run a SELECT query and return an array of plain objects.
 * @param {string} sql - SQL query string
 * @param {Object|Array} [params] - Bind parameters
 * @returns {Array<Object>} Array of row objects
 */
function query(sql, params) {
  if (!db) throw new Error("No database loaded");
  var stmt = db.prepare(sql);
  try {
    if (params) stmt.bind(params);
    var results = [];
    while (stmt.step()) {
      results.push(stmt.getAsObject());
    }
    return results;
  } finally {
    stmt.free();
  }
}

/**
 * Run a write statement (INSERT, UPDATE, DELETE).
 * @param {string} sql - SQL statement
 * @param {Object|Array} [params] - Bind parameters
 */
function exec(sql, params) {
  if (!db) throw new Error("No database loaded");
  if (params) {
    db.run(sql, params);
  } else {
    db.run(sql);
  }
}

/* -- DB loading cascade ---------------------------------------------- */

/**
 * Initialize the application: load sql.js and attempt to open a database.
 *
 * Loading cascade:
 * 1. Check for ?db=path URL parameter (path may be .db or .db.gz)
 * 2. Try fetching ./conversations.db.gz (preferred; ~65% smaller)
 * 3. Try fetching ./conversations.db (backward compat with older exports)
 * 4. Fall back to file picker (drag-and-drop + input)
 */
async function initApp() {
/*@spa:init_sql@*/  // 1. Check URL parameter
  var urlParams = new URLSearchParams(window.location.search);
  var dbParam = urlParams.get("db");

  // Only honor a ?db= that stays on this page's own origin, so a crafted
  // link cannot load an attacker-controlled database into this trusted
  // origin (where the reader's API key lives in localStorage).
  var dbUrl = sameOriginDbUrl(dbParam);
  if (dbParam && !dbUrl) {
    console.warn("Ignoring ?db= that leaves this site (same-origin only):", dbParam);
  }
  if (dbUrl) {
    try {
      var buf = await fetchDb(dbUrl);
      db = new SQL.Database(new Uint8Array(buf));
      onDbLoaded();
      return;
    } catch (e) {
      console.warn("Failed to load DB from ?db= param:", e.message);
    }
  }

  // 2. Try compressed default path first (preferred)
  try {
    var bufGz = await fetchDb("./conversations.db.gz");
    db = new SQL.Database(new Uint8Array(bufGz));
    onDbLoaded();
    return;
  } catch (eGz) {
    /* 3. Fall back to uncompressed .db for older exports */
    try {
      var buf2 = await fetchDb("./conversations.db");
      db = new SQL.Database(new Uint8Array(buf2));
      onDbLoaded();
      return;
    } catch (e) {
      console.warn("No conversations.db or .db.gz found:", e.message);
    }
  }

  // 4. Fall back to file picker
  showFilePicker(SQL);
}

/**
 * Resolve a ?db= value against this page and return the absolute URL
 * only when it stays on this page's own origin (for a file:// page:
 * another local file). The URL parser is the one fetch() uses, so
 * leading whitespace, tabs and backslashes cannot smuggle in another
 * host; data: and other opaque URLs are refused.
 * @param {string|null} value - the raw ?db= parameter
 * @returns {string|null}
 */
function sameOriginDbUrl(value) {
  if (!value) return null;
  var here = window.location;
  var u;
  try { u = new URL(value, here.href); } catch (e) { return null; }
  if (here.protocol === "file:") {
    return (u.protocol === "file:" && u.host === "") ? u.href : null;
  }
  return (u.origin !== "null" && u.origin === here.origin) ? u.href : null;
}

/**
 * Fetch a database file and return its bytes. Transparently decompresses
 * when the URL ends in .gz (uses the native DecompressionStream API —
 * no external library needed; supported in all evergreen browsers).
 * @param {string} url - URL to fetch
 * @returns {Promise<ArrayBuffer>}
 */
async function fetchDb(url) {
  var resp = await fetch(url);
  if (!resp.ok) throw new Error("HTTP " + resp.status);
  if (/\.gz$/i.test(url)) {
    var ds = new DecompressionStream("gzip");
    var piped = resp.body.pipeThrough(ds);
    return await new Response(piped).arrayBuffer();
  }
  return await resp.arrayBuffer();
}

/**
 * Show the drag-and-drop file picker overlay.
 * @param {Object} SQL - Initialized sql.js module
 */
function showFilePicker(SQL) {
  var dropZone = document.getElementById("drop-zone");
  var fileInput = document.getElementById("file-input");
  var loading = document.getElementById("loading");

  loading.textContent = "no database found";
  dropZone.classList.add("visible");

  async function handleFile(file) {
    try {
      var buf = await file.arrayBuffer();
      /* Gzipped drop — decompress transparently */
      if (/\.gz$/i.test(file.name)) {
        var ds = new DecompressionStream("gzip");
        var stream = new Blob([buf]).stream().pipeThrough(ds);
        buf = await new Response(stream).arrayBuffer();
      }
      db = new SQL.Database(new Uint8Array(buf));
      dropZone.classList.remove("visible");
      onDbLoaded();
    } catch (err) {
      loading.textContent = "failed to load: " + err.message;
      console.error("file load failed:", err);
    }
  }

  fileInput.addEventListener("change", function(e) {
    if (e.target.files.length > 0) handleFile(e.target.files[0]);
  });

  dropZone.addEventListener("dragover", function(e) {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  });

  dropZone.addEventListener("drop", function(e) {
    e.preventDefault();
    if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
  });
}

/* -- state ----------------------------------------------------------- */
var activeFilters = { source: null, tag: null, starred: false, dateFrom: null, dateTo: null };
var activeConvId = null;
var searchTimer = null;
var searchWired = false;
var hashWired = false;
var totalConvCount = 0;

/* Monotonic counter incremented whenever the active conversation changes.
   Streaming chat captures it; if the current epoch diverges, the in-flight
   SSE loop bails so it does not inject stale tokens into a newer view. */
var streamEpoch = 0;

/* -- helpers --------------------------------------------------------- */

/**
 * XSS-safe HTML escaping.
 * @param {string} s - Raw string
 * @returns {string} Escaped HTML string
 */
function esc(s) {
  if (s == null) return "";
  var d = document.createElement("div");
  d.textContent = String(s);
  return d.innerHTML;
}

function escAttr(s) {
  return esc(s).replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

/**
 * Format an ISO date string to a short display format.
 * @param {string} iso - ISO date string
 * @returns {string} Formatted date
 */
function fmtDate(iso) {
  if (!iso) return "";
  try {
    var d = new Date(iso);
    return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
  } catch (e) {
    return String(iso).substring(0, 10);
  }
}

