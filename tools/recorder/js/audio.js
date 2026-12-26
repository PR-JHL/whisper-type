// 纯前端音频工具：重采样 → 16 kHz、PCM16 单声道 WAV 编码、电平/削波统计。
// 阈值与 tools/import_recordings.py 保持一致：静音 < -70 dBFS，太小 < -45 dBFS，太短 < 0.8 s。

export const QUIET_DBFS = -45;
export const SILENT_DBFS = -70;
export const SHORT_SECONDS = 0.8;
export const LONG_SECONDS = 8;
export const CLIP_AMP = 0.999;

export const TARGET_RATE = 16000;

export function dbFromAmp(amp) {
  return 20 * Math.log10(Math.max(amp, 1e-6));
}

function sinc(x) {
  if (x === 0) return 1;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

/**
 * 窗函数 sinc 重采样（自带抗混叠低通）。纯 JS 实现，手机/电脑结果一致，便于离线测试。
 * 输入输出都是单声道 Float32。
 */
export function resample(x, srcRate, dstRate) {
  if (!x || !x.length) return new Float32Array(0);
  if (!srcRate || srcRate === dstRate) return x;
  const ratio = dstRate / srcRate;
  const cutoff = Math.min(1, ratio) * 0.94; // 相对输入 Nyquist
  const half = Math.ceil(12 / cutoff); // 半窗宽（输入样本数）
  const outLen = Math.max(1, Math.round(x.length * ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i / ratio;
    const lo = Math.max(0, Math.ceil(pos - half));
    const hi = Math.min(x.length - 1, Math.floor(pos + half));
    let acc = 0;
    let wsum = 0;
    for (let j = lo; j <= hi; j++) {
      const t = pos - j;
      const r = t / half;
      // Blackman 窗（r∈[-1,1]，r=0 时为 1）
      const win = 0.42 + 0.5 * Math.cos(Math.PI * r) + 0.08 * Math.cos(2 * Math.PI * r);
      const g = sinc(t * cutoff) * cutoff * win;
      acc += x[j] * g;
      wsum += g;
    }
    out[i] = wsum > 1e-6 ? acc / wsum : 0;
  }
  return out;
}

/** 单声道 Float32 → 16 bit PCM WAV Blob */
export function encodeWav(samples, sampleRate) {
  const bytes = samples.length * 2;
  const buf = new ArrayBuffer(44 + bytes);
  const v = new DataView(buf);
  const str = (off, s) => {
    for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
  };
  str(0, 'RIFF');
  v.setUint32(4, 36 + bytes, true);
  str(8, 'WAVE');
  str(12, 'fmt ');
  v.setUint32(16, 16, true); // fmt 块长度
  v.setUint16(20, 1, true); // PCM
  v.setUint16(22, 1, true); // 单声道
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true); // 字节率
  v.setUint16(32, 2, true); // 块对齐
  v.setUint16(34, 16, true); // 位深
  str(36, 'data');
  v.setUint32(40, bytes, true);
  let o = 44;
  for (let i = 0; i < samples.length; i++) {
    let s = samples[i];
    if (s > 1) s = 1;
    else if (s < -1) s = -1;
    v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    o += 2;
  }
  return new Blob([buf], { type: 'audio/wav' });
}

/**
 * 统计一段 16k 单声道音频：时长、整体 RMS/峰值、有声帧占比、削波样本数。
 * active 的计算方式与 import_recordings.py 相同（20 ms 帧，能量 > 最大帧 1%）。
 */
export function analyze(samples, sampleRate) {
  const n = samples.length;
  if (!n) {
    return { duration: 0, rms: 0, peak: 0, rmsDbfs: -120, peakDbfs: -120, active: 0, clipCount: 0 };
  }
  let peak = 0;
  let sum = 0;
  let clipCount = 0;
  for (let i = 0; i < n; i++) {
    const v = samples[i];
    const a = v < 0 ? -v : v;
    if (a > peak) peak = a;
    if (a >= CLIP_AMP) clipCount++;
    sum += v * v;
  }
  const rms = Math.sqrt(sum / n);
  const win = Math.max(1, Math.round(sampleRate * 0.02));
  let maxE = 0;
  const energies = [];
  for (let i = 0; i + win <= n; i += win) {
    let e = 0;
    for (let j = i; j < i + win; j++) e += samples[j] * samples[j];
    e /= win;
    energies.push(e);
    if (e > maxE) maxE = e;
  }
  const thresh = Math.max(1e-9, maxE * 0.01);
  let active = 0;
  for (const e of energies) if (e > thresh) active++;
  return {
    duration: n / sampleRate,
    rms,
    peak,
    rmsDbfs: dbFromAmp(rms),
    peakDbfs: dbFromAmp(peak),
    active: energies.length ? active / energies.length : 0,
    clipCount,
  };
}

/** 把统计结果翻译成给用户看的提示与写入 manifest 的 flags */
export function judge(stats) {
  const flags = [];
  if (stats.clipCount > 0 || stats.peak >= CLIP_AMP) flags.push('clipped');
  if (stats.rmsDbfs < SILENT_DBFS) flags.push('silent');
  else if (stats.rmsDbfs < QUIET_DBFS) flags.push('quiet');
  if (stats.duration < SHORT_SECONDS) flags.push('short');
  if (stats.duration > LONG_SECONDS) flags.push('long');
  return flags;
}
