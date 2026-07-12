/* Renders the confidence ring as a conic-gradient sized to the confidence value. */
(function () {
  document.addEventListener("DOMContentLoaded", function () {
    const ring = document.querySelector(".result-confidence-ring");
    if (!ring) return;
    const confidence = parseFloat(ring.dataset.confidence || "0");
    const deg = Math.max(0, Math.min(100, confidence)) * 3.6;
    ring.style.background = `conic-gradient(var(--color-primary-light) ${deg}deg, var(--color-surface-alt) ${deg}deg)`;
    ring.style.border = "none";
  });
})();
