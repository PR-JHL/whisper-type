// AudioWorklet 采集：把多声道混成单声道后整块抛回主线程（避免 ScriptProcessor 的卡顿）。
class CaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length || !input[0] || !input[0].length) return true;
    const n = input[0].length;
    const mono = new Float32Array(n);
    for (let c = 0; c < input.length; c++) {
      const ch = input[c];
      for (let i = 0; i < n; i++) mono[i] += ch[i];
    }
    if (input.length > 1) for (let i = 0; i < n; i++) mono[i] /= input.length;
    this.port.postMessage(mono, [mono.buffer]);
    return true;
  }
}

registerProcessor('capture-processor', CaptureProcessor);
