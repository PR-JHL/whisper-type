// 麦克风采集：getUserMedia（显式关闭 AGC/降噪/回声消除）→ AudioContext → AudioWorklet，
// 拿到设备原始采样率的单声道 Float32，交给 audio.js 重采样成 16k。

const CONSTRAINTS = {
  audio: {
    channelCount: { ideal: 1 },
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  },
  video: false,
};

export function isSupported() {
  const AC = window.AudioContext || window.webkitAudioContext;
  return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && AC);
}

export function insecureReason() {
  if (window.isSecureContext) return '';
  return '当前页面不是 HTTPS/localhost，浏览器会直接拒绝麦克风。';
}

function pickSettings(track) {
  const s = (track && track.getSettings && track.getSettings()) || {};
  return {
    label: (track && track.label) || '',
    sampleRate: s.sampleRate || 0,
    channelCount: s.channelCount || 0,
    echoCancellation: s.echoCancellation,
    noiseSuppression: s.noiseSuppression,
    autoGainControl: s.autoGainControl,
  };
}

/**
 * 开始录音。返回 { stop(), sampleRate, settings }。
 * onLevel({rms, peak, seconds}) 每帧回调，用来画实时电平和判断削波。
 */
export async function startRecording(onLevel) {
  if (!isSupported()) throw new Error('这个浏览器不支持网页录音（Web Audio / getUserMedia）');
  if (!window.isSecureContext) throw new Error(insecureReason());

  // iOS Safari：AudioContext 必须在用户手势里同步创建并 resume，之后再 await 权限
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx({ latencyHint: 'interactive' });
  try {
    if (ctx.state === 'suspended') await ctx.resume();
  } catch (e) {
    /* 某些实现 resume 会失败，继续尝试采集 */
  }

  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia(CONSTRAINTS);
  } catch (e) {
    await ctx.close().catch(() => {});
    throw e;
  }

  const track = stream.getAudioTracks()[0];
  const settings = pickSettings(track);
  const src = ctx.createMediaStreamSource(stream);
  const mute = ctx.createGain();
  mute.gain.value = 0;
  mute.connect(ctx.destination);

  // 电平表用的 analyser 放在采集链路上（src → analyser → 采集节点），
  // 这样它一定在音频图的实际拉取路径里，不会读到 0。
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  analyser.smoothingTimeConstant = 0.5;
  src.connect(analyser);

  let chunks = [];
  let worklet = null;
  let processor = null;

  if (ctx.audioWorklet) {
    await ctx.audioWorklet.addModule(new URL('./capture-worklet.js', import.meta.url));
    worklet = new AudioWorkletNode(ctx, 'capture-processor', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    worklet.port.onmessage = (e) => chunks.push(e.data);
    analyser.connect(worklet);
    worklet.connect(mute);
  } else {
    // 老 WebView 退路：ScriptProcessor 已废弃但还能用
    processor = ctx.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = (e) => {
      const input = e.inputBuffer;
      const n = input.length;
      const mono = new Float32Array(n);
      for (let c = 0; c < input.numberOfChannels; c++) {
        const d = input.getChannelData(c);
        for (let i = 0; i < n; i++) mono[i] += d[i];
      }
      if (input.numberOfChannels > 1) for (let i = 0; i < n; i++) mono[i] /= input.numberOfChannels;
      chunks.push(mono);
    };
    analyser.connect(processor);
    processor.connect(mute);
  }

  const buf = new Float32Array(analyser.fftSize);
  const t0 = performance.now();
  let raf = 0;
  const tick = () => {
    analyser.getFloatTimeDomainData(buf);
    let peak = 0;
    let sum = 0;
    for (let i = 0; i < buf.length; i++) {
      const v = buf[i];
      const a = v < 0 ? -v : v;
      if (a > peak) peak = a;
      sum += v * v;
    }
    if (onLevel) onLevel({ rms: Math.sqrt(sum / buf.length), peak, seconds: (performance.now() - t0) / 1000 });
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);

  let stopped = false;
  async function stop() {
    if (stopped) return { samples: new Float32Array(0), sampleRate: ctx.sampleRate, settings };
    stopped = true;
    cancelAnimationFrame(raf);
    await new Promise((r) => setTimeout(r, 80)); // 等最后几个音频块到齐
    const sampleRate = ctx.sampleRate;
    try {
      if (worklet) {
        worklet.port.onmessage = null;
        worklet.port.close();
        worklet.disconnect();
      }
      if (processor) {
        processor.onaudioprocess = null;
        processor.disconnect();
      }
      src.disconnect();
      analyser.disconnect();
      mute.disconnect();
    } catch (e) {
      /* 断开失败不影响数据 */
    }
    stream.getTracks().forEach((t) => t.stop());
    await ctx.close().catch(() => {});

    const total = chunks.reduce((a, c) => a + c.length, 0);
    const samples = new Float32Array(total);
    let o = 0;
    for (const c of chunks) {
      samples.set(c, o);
      o += c.length;
    }
    chunks = [];
    return { samples, sampleRate, settings };
  }

  return { stop, sampleRate: ctx.sampleRate, settings };
}
