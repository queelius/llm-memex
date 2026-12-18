/** Default model when the user has not configured one, keyed by provider. */
function defaultModelFor(provider) {
  return provider === "openai" ? "gpt-4o-mini" : "claude-sonnet-4-6";
}

/** Default endpoint placeholder hint per provider (user still must paste). */
function defaultEndpointHintFor(provider) {
  return provider === "openai"
    ? "https://api.openai.com/v1/chat/completions"
    : "https://api.anthropic.com/v1/messages";
}

var settingsWired = false;
function wireSettingsOnce() {
  if (settingsWired) return;
  settingsWired = true;
  var provSel = document.getElementById("setting-provider");
  if (!provSel) return;
  provSel.addEventListener("change", function() {
    var p = provSel.value;
    document.getElementById("setting-endpoint").placeholder = defaultEndpointHintFor(p);
    document.getElementById("setting-api-key").placeholder = p === "openai" ? "sk-\u2026" : "sk-ant-\u2026";
    document.getElementById("setting-model").placeholder = defaultModelFor(p);
  });
}

/** Load settings from localStorage into form fields. */
function loadSettings() {
  wireSettingsOnce();
  var provider = localStorage.getItem("llm_memex_provider") || "anthropic";
  var endpoint = localStorage.getItem("llm_memex_endpoint") || "";
  var apiKey = localStorage.getItem("llm_memex_api_key") || "";
  var model = localStorage.getItem("llm_memex_model") || "";
  var systemPrompt = localStorage.getItem("llm_memex_system_prompt") || "";
  document.getElementById("setting-provider").value = provider;
  var endpointInput = document.getElementById("setting-endpoint");
  endpointInput.value = endpoint;
  endpointInput.placeholder = defaultEndpointHintFor(provider);
  var apiKeyInput = document.getElementById("setting-api-key");
  apiKeyInput.value = apiKey;
  apiKeyInput.placeholder = provider === "openai" ? "sk-\u2026" : "sk-ant-\u2026";
  var modelInput = document.getElementById("setting-model");
  modelInput.value = model;
  modelInput.placeholder = defaultModelFor(provider);
  document.getElementById("setting-system-prompt").value = systemPrompt;
}

/** Save settings from form fields to localStorage. */
function saveSettings() {
  var provider = document.getElementById("setting-provider").value;
  if (provider !== "anthropic" && provider !== "openai") provider = "anthropic";
  var endpoint = document.getElementById("setting-endpoint").value.trim();
  var apiKey = document.getElementById("setting-api-key").value.trim();
  var model = document.getElementById("setting-model").value.trim();
  var systemPrompt = document.getElementById("setting-system-prompt").value.trim();
  localStorage.setItem("llm_memex_provider", provider);
  localStorage.setItem("llm_memex_endpoint", endpoint);
  localStorage.setItem("llm_memex_api_key", apiKey);
  localStorage.setItem("llm_memex_model", model);
  localStorage.setItem("llm_memex_system_prompt", systemPrompt);
  toggleSettings();
  refreshChatUiState();
}

/** Toggle the settings overlay visibility. */
function toggleSettings() {
  var overlay = document.getElementById("settings-overlay");
  overlay.classList.toggle("visible");
}

/* -- theme ----------------------------------------------------------- */
function initTheme() {
  var saved = localStorage.getItem("llm_memex_theme");
  var theme;
  if (saved === "light" || saved === "dark") {
    theme = saved;
  } else {
    theme = window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  document.documentElement.setAttribute("data-theme", theme);
  updateThemeIcon(theme);
}

function toggleTheme() {
  var current = document.documentElement.getAttribute("data-theme") || "dark";
  var next = current === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("llm_memex_theme", next);
  updateThemeIcon(next);
}

function updateThemeIcon(theme) {
  var btn = document.getElementById("theme-toggle");
  if (btn) btn.textContent = theme === "dark" ? "\u263E" : "\u2600";
}

/* Init theme immediately (before DB loads) */
initTheme();

/* -- boot ------------------------------------------------------------ */
initApp().catch(function(err) {
  console.error("initApp failed:", err);
  var loading = document.getElementById("loading");
  if (loading) loading.textContent = "error: " + err.message;
});
