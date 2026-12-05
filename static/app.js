(() => {
  const MSG_MIC = 1;
  const MSG_TTS = 2;

  const connectBtn = document.getElementById("connectBtn");
  const micBtn = document.getElementById("micBtn");
  const demoBtn = document.getElementById("demoBtn");
  const fsmBadge = document.getElementById("fsmBadge");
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
  const chunkGapVal = document.getElementById("chunkGapVal");
  const cancelDrainVal = document.getElementById("cancelDrainVal");
  const bargePathVal = document.getElementById("bargePathVal");

  let ws = null;
  let audioCtx = null;
  let gainNode = null;
  let micStream = null;
  let workletNode = null;
  let micActive = false;
  let clockOffsetMs = 0;

  // Scheduled playback state for zero-gap streaming & Phantom Context tracking
  let nextPlayTime = 0;
  let activeSources = [];
  let currentPlayingTurnId = 0;
  let currentPlayingChunkId = 0;
  let currentChunkStartTime = 0;
  let currentChunkSampleRate = 22050;
  let lastChunkEndWallMs = 0;
  let gaugeAnimId = null;
  let currentTurnId = 0;
  let turnSpeechEndUtcMs = {};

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
    if (gaugeAnimId !== null) {
      cancelAnimationFrame(gaugeAnimId);
      gaugeAnimId = null;
    }
    const start = Number(m2eValue.textContent) || 0;
    const t0 = performance.now();
    const dur = 250;
    m2eValue.style.color =
      targetMs > 1050 ? "var(--danger)" : targetMs > 800 ? "var(--accent)" : "var(--signal)";
    function step(now) {
      const p = Math.min(1, (now - t0) / dur);
      m2eValue.textContent = Math.round(start + (targetMs - start) * p);
      if (p < 1) {
        gaugeAnimId = requestAnimationFrame(step);
      } else {
        gaugeAnimId = null;
      }
    }
    gaugeAnimId = requestAnimationFrame(step);
  }

  function updateWaterfall(stages, turnId, cancelDrainMs, bargePath, tSpeechEndUtcMs) {
    turnIdVal.textContent = String(turnId);
    currentTurnId = turnId;
    if (tSpeechEndUtcMs) {
      turnSpeechEndUtcMs[turnId] = tSpeechEndUtcMs;
    }
    if (cancelDrainMs !== undefined) {
      cancelDrainVal.textContent = `${Number(cancelDrainMs).toFixed(0)} ms`;
    }
    if (bargePath) {
      bargePathVal.textContent = bargePath;
    }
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
  }

  function ensureAudioOut() {
    if (!audioCtx) audioCtx = new AudioContext({ sampleRate: 16000 });
    if (!gainNode) {
      gainNode = audioCtx.createGain();
      gainNode.gain.value = 1.0;
      gainNode.connect(audioCtx.destination);
    }
  }

  function playPcm16Frame(frame) {
    ensureAudioOut();
    const i16 = new Int16Array(frame.pcmBytes);
    if (i16.length === 0) return;
    const f32 = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768.0;

    const audioBuf = audioCtx.createBuffer(1, f32.length, frame.sampleRateHz);
    audioBuf.copyToChannel(f32, 0);
    const src = audioCtx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(gainNode);

    const now = audioCtx.currentTime;
    const startAt = Math.max(now, nextPlayTime);
    if (nextPlayTime > 0 && now > nextPlayTime) {
      const gapMs = (now - nextPlayTime) * 1000.0;
      chunkGapVal.textContent = `${gapMs.toFixed(1)} ms`;
    } else if (lastChunkEndWallMs > 0) {
      chunkGapVal.textContent = "0 ms";
    }
    nextPlayTime = startAt + audioBuf.duration;
    lastChunkEndWallMs = performance.now() + audioBuf.duration * 1000.0;

    currentPlayingTurnId = frame.turnId;
    currentPlayingChunkId = frame.chunkId;
    currentChunkStartTime = startAt;
    currentChunkSampleRate = frame.sampleRateHz;

    const speechEndMs = turnSpeechEndUtcMs[frame.turnId];
    if (speechEndMs) {
      const playedAtServerMs = Date.now() + clockOffsetMs + Math.max(0, startAt - now) * 1000.0;
      const measuredM2e = Math.max(0, playedAtServerMs - speechEndMs);
      animateGauge(measuredM2e);
      delete turnSpeechEndUtcMs[frame.turnId];
    }

    activeSources.push(src);
    src.onended = () => {
      activeSources = activeSources.filter((s) => s !== src);
      if ((frame.flags & 2) !== 0 && activeSources.length === 0 && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "PLAYBACK_DONE", turn_id: frame.turnId }));
      }
    };
    src.start(startAt);
  }

  function clearPlayback(interruptedTurnId) {
    const playedSamples = audioCtx
      ? Math.max(0, Math.floor((audioCtx.currentTime - currentChunkStartTime) * currentChunkSampleRate))
      : 0;
    for (const s of activeSources) {
      try { s.stop(); } catch (_) {}
    }
    activeSources = [];
    nextPlayTime = 0;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(
        JSON.stringify({
          type: "PLAYBACK_STOPPED",
          turn_id: interruptedTurnId ?? currentPlayingTurnId,
          chunk_id: currentPlayingChunkId,
          played_samples: playedSamples,
        })
      );
    }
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
          playPcm16Frame(frame);
        }
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === "STATE_UPDATE") {
        fsmBadge.textContent = msg.state;
        fsmBadge.style.color = msg.state === "ERROR" ? "var(--danger)" : "var(--signal)";
        if (msg.turn_id !== undefined) {
          currentTurnId = msg.turn_id;
          turnIdVal.textContent = String(msg.turn_id);
        }
      } else if (msg.type === "VAD_TELEMETRY") {
        fsmBadge.textContent = msg.state || fsmBadge.textContent;
        if (msg.turn_id !== undefined) currentTurnId = msg.turn_id;
        vadProbEl.textContent = msg.prob.toFixed(2);
        vadBarEl.style.width = `${Math.min(100, msg.prob * 100)}%`;
        const sttSec = msg.stt_samples / 16000;
        const eotSec = msg.eot_samples / 16000;
        sttBufEl.textContent = `${sttSec.toFixed(2)} s`;
        sttBarEl.style.width = `${Math.min(100, (sttSec / 60) * 100)}%`;
        eotBufEl.textContent = `${eotSec.toFixed(2)} s`;
        eotBarEl.style.width = `${Math.min(100, (eotSec / 8) * 100)}%`;
        overheadEl.textContent = `${msg.overhead_ms.toFixed(2)} ms`;
      } else if (msg.type === "USER_TRANSCRIPT") {
        appendLog("YOU", msg.text);
      } else if (msg.type === "PHANTOM_CONTEXT") {
        appendLog("CTX", msg.text);
      } else if (msg.type === "DUCK_AUDIO") {
        ensureAudioOut();
        gainNode.gain.setTargetAtTime(msg.gain ?? 0.15, audioCtx.currentTime, 0.015);
      } else if (msg.type === "RESUME_AUDIO") {
        ensureAudioOut();
        gainNode.gain.setTargetAtTime(1.0, audioCtx.currentTime, 0.015);
      } else if (msg.type === "CLEAR_BUFFER") {
        bargePathVal.textContent = msg.path || "PATH_A";
        clearPlayback(msg.interrupted_turn_id);
      } else if (msg.type === "WATERFALL_TELEMETRY") {
        updateWaterfall(msg.stages, msg.turn_id, msg.cancel_drain_ms, msg.barge_in_path, msg.t_speech_end_utc_ms);
        if (msg.text) appendLog("BOT", msg.text);
      } else if (msg.type === "ERROR") {
        fsmBadge.textContent = "ERROR";
        fsmBadge.style.color = "var(--danger)";
        appendLog("ERR", msg.detail || "Engine error.");
      }
    };

    ws.onclose = () => {
      connectBtn.textContent = "CONNECT WS";
      micBtn.disabled = true;
      demoBtn.disabled = true;
      fsmBadge.textContent = "CLOSED";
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
    try {
      ensureAudioOut();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      await audioCtx.audioWorklet.addModule("/static/worklet.js");
      micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true } });
      const src = audioCtx.createMediaStreamSource(micStream);
      workletNode = new AudioWorkletNode(audioCtx, "mic-capture-processor");
      let chunkSeq = 0;
      workletNode.port.onmessage = (e) => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          chunkSeq += 1;
          ws.send(packFrame(MSG_MIC, currentTurnId || 1, chunkSeq, 16000, 0, e.data));
        }
      };
      src.connect(workletNode);
      micActive = true;
      micBtn.textContent = "STOP MIC";
      appendLog("MIC", `AudioWorklet capturing (${audioCtx.sampleRate} Hz -> 16 kHz / 20 ms).`);
    } catch (err) {
      appendLog("ERR", `Mic unavailable: ${err.message || err}`);
    }
  });

  animateGauge(0);
})();
