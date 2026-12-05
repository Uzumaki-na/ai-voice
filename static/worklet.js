class MicCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buffer = new Float32Array(320);
    this._offset = 0;
    this._inRate = sampleRate;
    this._outRate = 16000;
    this._ratio = this._inRate / this._outRate;
    this._phase = 0;
  }

  _pushSample(s) {
    this._buffer[this._offset++] = s;
    if (this._offset >= 320) {
      const pcm16 = new Int16Array(320);
      for (let j = 0; j < 320; j++) {
        const clamped = Math.max(-1, Math.min(1, this._buffer[j]));
        pcm16[j] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      }
      this.port.postMessage(pcm16.buffer, [pcm16.buffer]);
      this._offset = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel) return true;

    if (this._inRate === this._outRate) {
      for (let i = 0; i < channel.length; i++) {
        this._pushSample(channel[i]);
      }
      return true;
    }

    // Linear interpolation downsample to 16 kHz when hardware AudioContext runs at 44.1/48 kHz
    while (this._phase < channel.length) {
      const idx = Math.floor(this._phase);
      const frac = this._phase - idx;
      const s0 = channel[idx];
      const s1 = idx + 1 < channel.length ? channel[idx + 1] : s0;
      this._pushSample(s0 + (s1 - s0) * frac);
      this._phase += this._ratio;
    }
    this._phase -= channel.length;
    return true;
  }
}

registerProcessor("mic-capture-processor", MicCaptureProcessor);
