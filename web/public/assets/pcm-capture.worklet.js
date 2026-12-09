class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetRate = 16000;
    this._chunkSamples = 640;
    this._buffer = new Int16Array(this._chunkSamples);
    this._offset = 0;
    this._phase = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel || channel.length === 0) return true;

    const ratio = sampleRate / this._targetRate;

    if (ratio <= 1.001 && ratio >= 0.999) {
      for (let i = 0; i < channel.length; i++) {
        this._pushSample(channel[i]);
      }
    } else {
      let pos = this._phase;
      while (pos < channel.length) {
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const s0 = channel[idx];
        const s1 = idx + 1 < channel.length ? channel[idx + 1] : s0;
        this._pushSample(s0 + (s1 - s0) * frac);
        pos += ratio;
      }
      this._phase = pos - channel.length;
    }

    return true;
  }

  _pushSample(floatSample) {
    const clamped = Math.max(-1, Math.min(1, floatSample));
    this._buffer[this._offset++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

    if (this._offset >= this._chunkSamples) {
      const out = this._buffer;
      this.port.postMessage(out.buffer, [out.buffer]);
      this._buffer = new Int16Array(this._chunkSamples);
      this._offset = 0;
    }
  }
}

registerProcessor('pcm-capture', PcmCaptureProcessor);
