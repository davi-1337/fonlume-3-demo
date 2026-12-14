// Keep the microphone clock. Python performs the one conversion to 16 kHz.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(2048);
    this.used = 0;
    this.closed = false;
    this.port.onmessage = () => {
      if (this.used) this.port.postMessage(this.block.slice(0, this.used));
      this.closed = true;
      this.port.postMessage(null);
    };
  }
  process(inputs) {
    if (this.closed) return false;
    const channel = inputs[0][0];
    if (channel) {
      let offset = 0;
      while (offset < channel.length) {
        const n = Math.min(
          this.block.length - this.used,
          channel.length - offset,
        );
        this.block.set(channel.subarray(offset, offset + n), this.used);
        offset += n;
        this.used += n;
        if (this.used === this.block.length) {
          this.port.postMessage(this.block, [this.block.buffer]);
          this.block = new Float32Array(2048);
          this.used = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
