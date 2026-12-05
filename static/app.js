(() => {
  const MSG_MIC = 1;
  const MSG_TTS = 2;

  const connectBtn = document.getElementById("connectBtn");
  const micBtn = document.getElementById("micBtn");
  const demoBtn = document.getElementById("demoBtn");
  const clockRttEl = document.getElementById("clockRtt");
  const clockOffsetEl = document.getElementById("clockOffset");
  const overheadEl = document.getElementById("overheadVal");
  const vadProbEl = document.getElementById("vadProbVal");
  const vadBarEl = document.getElementById("vadBar");
  const sttBufEl = document.getElementById("sttBufVal");
  const sttBarEl = document.getElementById("sttBar");
  const eotBufEl = document.getElementById("eotBufVal");
  const eotBarEl = document.getElementById("eotBar");
  const transcriptLog = document.getElementById("transcriptLog");
  const m2eValue = document.getElementById("m2eValue");
  const turnIdVal = document.getElementById("turnIdVal");

  let ws = null;
  let audioCtx = null;
  let micStream = null;
  let workletNode = null;
  let micActive = false;
  let clockOffsetMs = 0;

  function appendLog(tag, text) {
    const row = document.createElement("div");
    row.className = "log-entry";
    const badge = document.createElement("span");
    badge.className = "tag";
    badge.textContent = tag;
    const msg = document.createElement("span");
    msg.textContent = text;
    row.append(badge, msg);
    transcriptLog.appendChild(row);
    transcriptLog.scrollTop = transcriptLog.scrollHeight;
  }

  function packFrame(msgType, turnId, chunkId, sampleRateHz, flags, pcmBuffer) {
    const out = new Uint8Array(12 + pcmBuffer.byteLength);
    const view = new DataView(out.buffer);
    view.setUint8(0, msgType);
    view.setUint32(1, turnId, true);
    view.setUint32(5, chunkId, true);
    view.setUint16(9, sampleRateHz, true);
    view.setUint8(11, flags);
    out.set(new Uint8Array(pcmBuffer), 12);
    return out.buffer;
  }

  function unpackFrame(buffer) {
    const view = new DataView(buffer);
    return {
      msgType: view.getUint8(0),
      turnId: view.getUint32(1, true),
      chunkId: view.getUint32(5, true),
      sampleRateHz: view.getUint16(9, true),
      flags: view.getUint8(11),
      pcmBytes: buffer.slice(12),
    };
  }

  async function runClockSync() {
    const rtts = [];
    const offsets = [];
    for (let seq = 1; seq <= 3; seq++) {
      const t0 = Date.now();
      const pong = await new Promise((resolve) => {
        const handler = (ev) => {
          if (typeof ev.data !== "string") return;
          const data = JSON.parse(ev.data);
          if (data.type === "PONG" && data.seq === seq) {
            ws.removeEventListener("message", handler);
            resolve(data);
          }
        };
        ws.addEventListener("message", handler);
        ws.send(JSON.stringify({ type: "PING", seq, client_ts_ms: t0 }));
      });
      const t1 = Date.now();
      const rtt = t1 - t0;
      const offset = pong.server_ts_ms - (t0 + rtt / 2);
      rtts.push(rtt);
      offsets.push(offset);
    }
    const avgRtt = rtts.reduce((a, b) => a + b, 0) / rtts.length;
    clockOffsetMs = offsets.reduce((a, b) => a + b, 0) / offsets.length;
    clockRttEl.textContent = `${avgRtt.toFixed(1)} ms`;
    clockOffsetEl.textContent = `${clockOffsetMs.toFixed(1)} ms`;
    ws.send(JSON.stringify({ type: "CLOCK_OFFSET", clock_offset_ms: clockOffsetMs, rtt_ms: avgRtt }));
  }

  function animateGauge(targetMs) {
    const start = Number(m2eValue.textContent) || 0;
    const t0 = performance.now();
    const dur = 250;
    function step(now) {
      const p = Math.min(1, (now - t0) / dur);
      m2eValue.textContent = Math.round(start + (targetMs - start) * p);
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  function updateWaterfall(stages, turnId) {
    turnIdVal.textContent = String(turnId);
    const scaleMax = 1000;
    const setBar = (barId, msId, val) => {
      const pct = Math.min(100, (val / scaleMax) * 100);
      document.getElementById(barId).style.width = `${pct.toFixed(1)}%`;
      document.getElementById(msId).textContent = `${val.toFixed(0)} ms`;
    };
    setBar("wfVad", "wfVadMs", stages.vad_gate_ms || 0);
    setBar("wfEot", "wfEotMs", stages.eot_ms || 0);
    setBar("wfStt", "wfSttMs", stages.stt_ms || 0);
    setBar("wfLlm", "wfLlmMs", stages.llm_ttft_ms || 0);
    setBar("wfTts", "wfTtsMs", stages.tts_ms || 0);
    const total =
      (stages.vad_gate_ms || 0) +
      (stages.stt_ms || 0) +
      (stages.llm_ttft_ms || 0) +
      (stages.tts_ms || 0);
    animateGauge(total);
  }

  async function playPcm16(pcmBuffer, sampleRate) {
    if (!audioCtx) audioCtx = new AudioContext({ sampleRate: 16000 });
    const i16 = new Int16Array(pcmBuffer);
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768.0;
    const audioBuf = audioCtx.createBuffer(1, f32.length, sampleRate);
    audioBuf.copyToChannel(f32, 0);
    const src = audioCtx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(audioCtx.destination);
    src.start();
  }

  connectBtn.addEventListener("click", async () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.close();
      return;
    }
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.binaryType = "arraybuffer";

    ws.onopen = async () => {
      connectBtn.textContent = "DISCONNECT";
      micBtn.disabled = false;
      demoBtn.disabled = false;
      appendLog("WS", "Connected. Running 3-ping clock sync...");
      await runClockSync();
      appendLog("SYNC", `Clock calibrated (RTT ${clockRttEl.textContent}).`);
    };

    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        const frame = unpackFrame(ev.data);
        if (frame.msgType === MSG_TTS) {
          playPcm16(frame.pcmBytes, frame.sampleRateHz).catch(() => {});
        }
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === "VAD_TELEMETRY") {
        vadProbEl.textContent = msg.prob.toFixed(2);
        vadBarEl.style.width = `${Math.min(100, msg.prob * 100)}%`;
        const sttSec = msg.stt_samples / 16000;
        const eotSec = msg.eot_samples / 16000;
        sttBufEl.textContent = `${sttSec.toFixed(2)} s`;
        sttBarEl.style.width = `${Math.min(100, (sttSec / 60) * 100)}%`;
        eotBufEl.textContent = `${eotSec.toFixed(2)} s`;
        eotBarEl.style.width = `${Math.min(100, (eotSec / 8) * 100)}%`;
        overheadEl.textContent = `${msg.overhead_ms.toFixed(2)} ms`;
      } else if (msg.type === "WATERFALL_TELEMETRY") {
        updateWaterfall(msg.stages, msg.turn_id);
        appendLog("BOT", msg.text);
      }
    };

    ws.onclose = () => {
      connectBtn.textContent = "CONNECT WS";
      micBtn.disabled = true;
      demoBtn.disabled = true;
      appendLog("WS", "Disconnected.");
    };
  });

  demoBtn.addEventListener("click", () => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({ type: "DEMO_TTS", text: "Local voice engine online and calibrated." }));
  });

  micBtn.addEventListener("click", async () => {
    if (micActive) {
      micActive = false;
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
      if (workletNode) workletNode.disconnect();
      micBtn.textContent = "START MIC";
      return;
    }
    audioCtx = new AudioContext({ sampleRate: 16000 });
    await audioCtx.audioWorklet.addModule("/static/worklet.js");
    micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true } });
    const src = audioCtx.createMediaStreamSource(micStream);
    workletNode = new AudioWorkletNode(audioCtx, "mic-capture-processor");
    let chunkSeq = 0;
    workletNode.port.onmessage = (e) => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        chunkSeq += 1;
        ws.send(packFrame(MSG_MIC, 1, chunkSeq, 16000, 0, e.data));
      }
    };
    src.connect(workletNode);
    micActive = true;
    micBtn.textContent = "STOP MIC";
    appendLog("MIC", "AudioWorklet capturing 16 kHz / 20 ms (320 samples).");
  });

  animateGauge(0);
})();
