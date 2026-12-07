/**
 * content.js
 * ----------
 * Runs on YouTube/Instagram/Twitter/Reddit. Finds comment elements using
 * the active site adapter, batches them to the background worker for
 * prediction, and overlays a badge on flagged ones.
 *
 * Design choices worth explaining in an interview:
 * - We batch comments (up to BATCH_SIZE at a time) rather than firing one
 *   request per comment, to keep the number of HTTP round-trips down.
 * - We use a MutationObserver + debounce to catch infinite-scroll-loaded
 *   comments without re-scanning the whole page on every DOM tweak.
 * - We track already-processed elements via a WeakSet so re-renders don't
 *   cause duplicate badges or duplicate API calls.
 */

const BATCH_SIZE = 20;
const DEBOUNCE_MS = 800;
const MAX_TEXT_LEN = 500;

const processed = new WeakSet();
let extensionEnabled = true;

chrome.storage.local.get(["toxicguard_enabled"], (res) => {
  extensionEnabled = res.toxicguard_enabled !== false; // default ON
});

chrome.storage.onChanged.addListener((changes) => {
  if (changes.toxicguard_enabled) {
    extensionEnabled = changes.toxicguard_enabled.newValue;
    if (!extensionEnabled) clearAllBadges();
  }
});

function clearAllBadges() {
  document.querySelectorAll(".toxicguard-badge").forEach((b) => b.remove());
  document.querySelectorAll(".toxicguard-flagged").forEach((el) => {
    el.classList.remove("toxicguard-flagged");
  });
}

function collectUnprocessedComments(adapter) {
  const elements = Array.from(document.querySelectorAll(adapter.commentSelector));
  const unprocessed = [];
  for (const el of elements) {
    if (processed.has(el)) continue;
    const text = adapter.getText(el);
    if (!text || text.length < 3) continue;
    processed.add(el);
    unprocessed.push({ el, text: text.slice(0, MAX_TEXT_LEN) });
  }
  return unprocessed;
}

function badgeFor(result) {
  const badge = document.createElement("span");
  badge.className = "toxicguard-badge";

  if (result.is_toxic) {
    const flaggedLabels = Object.entries(result.toxicity)
      .filter(([, v]) => v.flagged)
      .map(([k]) => k);
    badge.classList.add("toxicguard-badge--danger");
    badge.textContent = `⚠ ${flaggedLabels[0] || "toxic"}`;
    badge.title = `Flagged: ${flaggedLabels.join(", ")}\nEmotion: ${result.emotion.top_emotion} (${Math.round(result.emotion.confidence * 100)}%)\nClick for explanation`;
    badge.addEventListener("click", (e) => {
      e.stopPropagation();
      showExplanationPopover(badge, result);
    });
  } else {
    badge.classList.add("toxicguard-badge--safe");
    badge.textContent = "✓";
    badge.title = "No toxicity detected";
  }
  return badge;
}

function showExplanationPopover(anchor, result) {
  document.querySelectorAll(".toxicguard-popover").forEach((p) => p.remove());

  const flaggedLabel = Object.entries(result.toxicity).find(([, v]) => v.flagged)?.[0] || "toxic";
  const pop = document.createElement("div");
  pop.className = "toxicguard-popover";
  pop.textContent = "Loading explanation…";
  anchor.appendChild(pop);

  chrome.runtime.sendMessage(
    { type: "EXPLAIN", text: result.text, label: flaggedLabel },
    (response) => {
      if (!response || !response.ok) {
        pop.textContent = "Explanation unavailable — is the backend running?";
        return;
      }
      pop.innerHTML = `<strong>${response.data.human_readable}</strong>`;
    }
  );

  setTimeout(() => {
    document.addEventListener(
      "click",
      function closeOnce(e) {
        if (!pop.contains(e.target)) {
          pop.remove();
          document.removeEventListener("click", closeOnce);
        }
      },
      { once: true }
    );
  }, 0);
}

async function processBatch(items) {
  const texts = items.map((i) => i.text);
  chrome.runtime.sendMessage({ type: "PREDICT_BATCH", texts }, (response) => {
    if (!response || !response.ok) {
      console.warn("[ToxicGuard] prediction request failed", response?.error);
      return;
    }
    const results = response.data.results;
    items.forEach((item, idx) => {
      const result = results[idx];
      if (!result) return;
      if (result.is_toxic) item.el.classList.add("toxicguard-flagged");
      item.el.appendChild(badgeFor(result));
    });
  });
}

let debounceTimer = null;
function scan() {
  if (!extensionEnabled) return;
  const adapter = getActiveAdapter();
  if (!adapter) return;

  const unprocessed = collectUnprocessedComments(adapter);
  if (unprocessed.length === 0) return;

  for (let i = 0; i < unprocessed.length; i += BATCH_SIZE) {
    processBatch(unprocessed.slice(i, i + BATCH_SIZE));
  }
}

function debouncedScan() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(scan, DEBOUNCE_MS);
}

// Initial scan once the page settles, then observe for infinite-scroll content.
setTimeout(scan, 1500);

const observer = new MutationObserver(debouncedScan);
observer.observe(document.body, { childList: true, subtree: true });
