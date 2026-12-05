/* Cut hint: remove static/exporter.js and its <script> tag in static/index.html */
(() => {
  const controls = document.querySelector(".controls");
  if (!controls) return;

  const expBtn = document.createElement("button");
  expBtn.id = "exportBtn";
  expBtn.className = "btn";
  expBtn.textContent = "EXPORT JSON";
  controls.appendChild(expBtn);

  expBtn.addEventListener("click", () => {
    const entries = Array.from(document.querySelectorAll("#transcriptLog .log-entry")).map((el) => {
      const spans = el.querySelectorAll("span");
      return {
        tag: spans[0]?.textContent?.trim() || "",
        text: spans[1]?.textContent?.trim() || "",
      };
    });
    const payload = {
      exported_at: new Date().toISOString(),
      m2e_ms: Number(document.getElementById("m2eValue")?.textContent || 0),
      turn_id: Number(document.getElementById("turnIdVal")?.textContent || 0),
      barge_path: document.getElementById("bargePathVal")?.textContent?.trim() || "NONE",
      transcript: entries,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `voice-telemetry-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });
})();
