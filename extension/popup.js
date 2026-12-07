const toggle = document.getElementById("enableToggle");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");

chrome.storage.local.get(["toxicguard_enabled"], (res) => {
  toggle.checked = res.toxicguard_enabled !== false;
});

toggle.addEventListener("change", () => {
  chrome.storage.local.set({ toxicguard_enabled: toggle.checked });
});

chrome.runtime.sendMessage({ type: "HEALTH_CHECK" }, (response) => {
  if (response && response.ok) {
    statusDot.classList.remove("offline");
    statusText.textContent = `backend online · ${response.data.model_version}`;
  } else {
    statusDot.classList.add("offline");
    statusText.textContent = "backend offline — start the Flask app";
  }
});
