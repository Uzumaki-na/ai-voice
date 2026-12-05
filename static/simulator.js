/* Cut hint: remove static/simulator.js and its <script> tag in static/index.html */
(() => {
  const controls = document.querySelector(".controls");
  if (!controls) return;

  const simBtn = document.createElement("button");
  simBtn.id = "simBtn";
  simBtn.className = "btn";
  simBtn.textContent = "SIM BARGE-IN";
  controls.appendChild(simBtn);

  simBtn.addEventListener("click", async () => {
    const res = await fetch("/api/sim/scenario/path_a", { method: "POST" });
    const data = await res.json();
    const log = document.getElementById("transcriptLog");
    if (log) {
      const row = document.createElement("div");
      row.className = "log-entry";
      const badge = document.createElement("span");
      badge.className = "tag";
      badge.textContent = "SIM";
      const msg = document.createElement("span");
      msg.textContent = `Path A Barge-In: ${data.events.map((e) => e.action).join(" -> ")}`;
      row.append(badge, msg);
      log.appendChild(row);
      log.scrollTop = log.scrollHeight;
    }
    const bargeEl = document.getElementById("bargePathVal");
    if (bargeEl) bargeEl.textContent = "PATH_A (SIM)";
  });
})();
