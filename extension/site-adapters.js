/**
 * site-adapters.js
 * -----------------
 * Each site structures its comment DOM differently, so we isolate the
 * "how do I find comment elements on this page" logic here. Adding a new
 * site later means adding one adapter, not touching content.js.
 *
 * NOTE: these selectors are inherently fragile — social platforms change
 * their DOM structure often. This is a KNOWN, DOCUMENTED limitation.
 * Mention it explicitly in your report/demo: "the extension uses adapter
 * selectors per site, which is the standard approach for DOM-based
 * extensions, but requires maintenance when a platform redesigns its UI."
 */

const SITE_ADAPTERS = {
  "youtube.com": {
    name: "YouTube",
    commentSelector: "ytd-comment-view-model #content-text",
    getText: (el) => el.innerText.trim(),
  },
  "instagram.com": {
    name: "Instagram",
    commentSelector: "ul li span._ap3a._aaco._aacu._aacx._aad7._aade",
    getText: (el) => el.innerText.trim(),
  },
  "twitter.com": {
    name: "Twitter/X",
    commentSelector: '[data-testid="tweetText"]',
    getText: (el) => el.innerText.trim(),
  },
  "x.com": {
    name: "Twitter/X",
    commentSelector: '[data-testid="tweetText"]',
    getText: (el) => el.innerText.trim(),
  },
  "reddit.com": {
    name: "Reddit",
    commentSelector: 'div[slot="comment"] p, shreddit-comment div[id$="-comment-rtjson-content"]',
    getText: (el) => el.innerText.trim(),
  },
};

function getActiveAdapter() {
  const host = window.location.hostname.replace("www.", "");
  const key = Object.keys(SITE_ADAPTERS).find((k) => host.includes(k));
  return key ? SITE_ADAPTERS[key] : null;
}
