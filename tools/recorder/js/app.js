// 气声采集页主逻辑：句子导航 + 录音状态机 + 本地存储 + 导出 ZIP。
// 所有音频只经过浏览器内存/IndexedDB，不发任何网络请求。
import { BUILTIN_SENTENCES } from './sentences.js';
import { TARGET_RATE, analyze, dbFromAmp, encodeWav, judge, resample } from './audio.js';
import { isSupported, insecureReason, startRecording } from './recorder.js';
import { makeZip, toCsv } from './zip.js';
import { openStore } from './store.js';

const APP_VERSION = '1.0.0';
const MODES = [
  { key: 'whisper', label: '气声', hint: '只出气、声带不振动；离嘴 3–5 cm，一句 1–4 秒，别刻意放慢。' },
  { key: 'normal', label: '标准音', hint: '同一句，用正常音量说，像打电话。' },
];
const FLAG_TEXT = {
  clipped: '削波（峰值顶到 0 dBFS，离麦远一点重录）',
  silent: '几乎静音（RMS < -70 dBFS）',
  quiet: '过轻（RMS < -45 dBFS）',
  short: '太短（< 0.8 s）',
  long: '偏长（> 8 s）',
};
const MAX_TAKE_SECONDS = 30;
const $ = (id) => document.getElementById(id);

const state = {
  sentences: BUILTIN_SENTENCES.slice(),
  custom: false,
  takes: new Map(),
  skipped: new Set(),
  mode: 'whisper',
  index: 0,
  settings: { keepRaw: false, autoNext: 'pair', zipRoot: 'bench-real' },
  recording: false,
  busy: false,
  livePeak: 0,
  noise: null,
  active: null,
  flash: null,
  upload: { baseUrl: '', token: '' },
  uploads: new Map(),
};

let store = null;
let session = null;
let maxTimer = 0;
let exporting = false;
let lastZipFile = null;
let playUrl = null;

const takeKey = (mode, id) => `${mode}:${id}`;
const modeInfo = (key) => MODES.find((m) => m.key === key) || MODES[0];
const hasTake = (mode, id) => state.takes.has(takeKey(mode, id));
const currentSentence = () => state.sentences[state.index];

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function msgOf(e) {
  if (!e) return '未知错误';
  const name = e.name || '';
  if (name === 'NotAllowedError' || name === 'SecurityError') return '麦克风权限被拒绝（' + (e.message || name) + '）';
  if (name === 'NotFoundError') return '没找到麦克风设备';
  if (name === 'NotReadableError') return '麦克风被其它程序占用';
  return (name ? name + '：' : '') + (e.message || String(e));
}

function setStatus(html) {
  $('status').innerHTML = html;
}

/** 一次性提示：下一次渲染优先显示它，导航或开始录音后清掉 */
function flash(html) {
  state.flash = html;
}

function clearFlash() {
  state.flash = null;
}

function banner(text, kind, tag) {
  const box = $('banners');
  if (tag && box.querySelector(`[data-tag="${tag}"]`)) return;
  const div = document.createElement('div');
  div.className = 'banner' + (kind === 'err' ? ' err' : kind === 'info' ? ' info' : '');
  div.innerHTML = text;
  if (tag) div.dataset.tag = tag;
  box.appendChild(div);
}

/* ---------- 初始化 ---------- */

async function init() {
  store = await openStore();
  const saved = await store.getKV('sentences', null);
  if (Array.isArray(saved) && saved.length) {
    state.sentences = saved;
    state.custom = true;
  }
  const settings = await store.getKV('settings', null);
  if (settings && typeof settings === 'object') Object.assign(state.settings, settings);
  const cursor = await store.getKV('cursor', null);
  if (cursor && Number.isInteger(cursor.index) && cursor.index >= 0 && cursor.index < state.sentences.length) {
    state.index = cursor.index;
    if (cursor.mode === 'whisper' || cursor.mode === 'normal') state.mode = cursor.mode;
  }
  const skipped = await store.getKV('skipped', []);
  state.skipped = new Set(Array.isArray(skipped) ? skipped : []);
  for (const t of await store.allTakes()) state.takes.set(t.key, t);
  state.noise = await store.getKV('noise', null);
  const up = await store.getKV('upload', null);
  if (up && typeof up === 'object') Object.assign(state.upload, up);
  for (const row of await store.allUploads()) state.uploads.set(row.key, row);

  $('keepRaw').checked = !!state.settings.keepRaw;
  $('autoNext').value = state.settings.autoNext || 'pair';
  $('zipRoot').value = state.settings.zipRoot || 'bench-real';
  $('upBase').value = state.upload.baseUrl || '';
  $('upToken').value = state.upload.token || '';
  $('custText').value = state.custom ? state.sentences.map((s) => `${s.id}\t${s.category}\t${s.text}`).join('\n') : '';

  bindUI();
  sizeMeter();
  paintAll();
  paintUpload();
  if (uploadEnabled()) pumpUploads();

  if (!window.isSecureContext) banner('<b>不是安全上下文</b>：' + escapeHtml(insecureReason()) + ' 请用 HTTPS 或 localhost 打开。', 'err', 'secure');
  if (!isSupported()) banner('<b>浏览器不支持网页录音</b>（需要 Web Audio + getUserMedia）。请换 Chrome / Safari 新版本。', 'err', 'support');
  if (store.ephemeral) {
    banner('<b>IndexedDB 不可用</b>：录音只存在内存里，刷新就丢。请直接在本页导出，不要刷新。', 'err', 'idb');
  } else {
    store.persist().then((ok) => {
      if (!ok) banner('浏览器没有授予「持久存储」，录音数据可能被系统清理，录完请立刻导出。', 'warn', 'persist');
    });
  }
  if (isIOS()) banner('iOS：Safari 会在长期不访问后清掉网站数据。请<b>每录完一批立刻导出 ZIP</b>，并保持页面在前台。', 'warn', 'ios');
  if (state.custom) banner('当前用的是自定义句子清单（' + state.sentences.length + ' 句），内置 50 句可在「句子清单」里一键恢复。', 'info', 'custom');

  updateStorageInfo();
}

/* ---------- 界面绑定 ---------- */

function bindUI() {
  const tabs = $('modeTabs');
  for (const m of MODES) {
    const b = document.createElement('button');
    b.type = 'button';
    b.dataset.key = m.key;
    b.textContent = m.label;
    b.onclick = () => switchMode(m.key);
    tabs.appendChild(b);
  }

  $('recBtn').onclick = toggleRecord;
  $('prevBtn').onclick = () => go(-1);
  $('nextBtn').onclick = () => go(1);
  $('skipBtn').onclick = skipCurrent;
  $('playBtn').onclick = playCurrent;

  $('onlyPending').onchange = paintList;
  $('listBody').onclick = (e) => {
    const row = e.target.closest('.list-row');
    if (!row || state.recording || state.busy) return;
    clearFlash();
    state.index = Number(row.dataset.index);
    persistCursor();
    paintAll();
  };

  $('exportBtn').onclick = doExport;
  $('shareBtn').onclick = shareZip;
  $('noiseBtn').onclick = toggleNoise;
  $('zipRoot').onchange = () => {
    state.settings.zipRoot = sanitizeRoot($('zipRoot').value);
    $('zipRoot').value = state.settings.zipRoot;
    persistSettings();
  };

  $('keepRaw').onchange = () => {
    state.settings.keepRaw = $('keepRaw').checked;
    persistSettings();
  };
  $('autoNext').onchange = () => {
    state.settings.autoNext = $('autoNext').value;
    persistSettings();
  };

  $('custApply').onclick = () => applySentences($('custText').value);
  $('custFile').onchange = async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    $('custText').value = await file.text();
    await applySentences($('custText').value);
    e.target.value = '';
  };
  $('custReset').onclick = resetSentences;
  $('clearBtn').onclick = clearAll;

  $('upSave').onclick = saveUploadSettings;
  $('upRetry').onclick = () => {
    if (!uploadEnabled()) {
      $('upInfo').innerHTML = '<span class="warn">先填服务器地址再重试。</span>';
      return;
    }
    for (const row of state.uploads.values()) {
      if (row.state !== 'done') {
        row.attempts = 0;
        if (row.state !== 'duplicate') row.state = 'pending';
      }
    }
    pumpUploads(true);
  };
  $('upAll').onclick = uploadAllLocal;
  window.addEventListener('online', () => pumpUploads());

  document.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) || '';
    if (/INPUT|TEXTAREA|SELECT/.test(tag)) return;
    if (e.code === 'Space') {
      e.preventDefault();
      toggleRecord();
    } else if (e.code === 'ArrowLeft') go(-1);
    else if (e.code === 'ArrowRight') go(1);
    else if (e.key === '1') switchMode('whisper');
    else if (e.key === '2') switchMode('normal');
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden && state.recording) {
      setStatus('<span class="warn">页面切到后台，录音已停止（手机浏览器会挂起音频）。请重录这一句。</span>');
      stopTake(true);
    }
  });
  window.addEventListener('resize', () => {
    sizeMeter();
    drawMeter(0, 0);
  });
  // 录音中误关页面会丢这一句，拦一下
  window.addEventListener('beforeunload', (e) => {
    if (state.recording) {
      e.preventDefault();
      e.returnValue = '';
    }
  });
}

/* ---------- 渲染 ---------- */

function paintAll() {
  paintCounts();
  paintCard();
  paintList();
  paintExport();
}

function countMode(mode) {
  let n = 0;
  for (const s of state.sentences) if (hasTake(mode, s.id)) n++;
  return n;
}

function paintCounts() {
  const w = countMode('whisper');
  const n = countMode('normal');
  const total = state.sentences.length || 1;
  $('counts').textContent = `气声 ${w}/${state.sentences.length} · 标准音 ${n}/${state.sentences.length}` +
    (state.skipped.size ? ` · 跳过 ${state.skipped.size}` : '');
  $('barW').style.width = (((w + n) / (total * 2)) * 100).toFixed(1) + '%';
}

function paintCard() {
  const s = currentSentence();
  if (!s) {
    $('sText').textContent = '（没有句子，请到下面导入）';
    return;
  }
  for (const btn of $('modeTabs').children) {
    const key = btn.dataset.key;
    btn.classList.toggle('on', key === state.mode);
    btn.textContent = modeInfo(key).label + (hasTake(key, s.id) ? ' ✓' : '');
  }
  $('sPos').textContent = `${state.index + 1} / ${state.sentences.length}`;
  $('sCat').textContent = s.category || '';
  $('sText').textContent = s.text;
  $('sHint').textContent = modeInfo(state.mode).hint;

  const key = takeKey(state.mode, s.id);
  const take = state.takes.get(key);
  const lastMicInfo = state.micInfo || (take && take.meta.mic) || '';
  $('playBtn').disabled = !take;
  const btn = $('recBtn');
  btn.disabled = state.busy;
  if (state.recording) {
    btn.textContent = '■ 停止（说话中…）';
    btn.classList.add('on');
  } else if (state.busy) {
    btn.textContent = '准备中…';
    btn.classList.remove('on');
  } else {
    btn.textContent = take ? '● 重录这一句' : '● 开始录音';
    btn.classList.remove('on');
  }

  const up = uploadSuffix(key);
  if (state.flash) {
    setStatus(state.flash + up);
  } else if (take) {
    const st = take.meta;
    const flags = st.flags || [];
    const flagHtml = flags.length
      ? ' · <span class="warn">' + flags.map((f) => FLAG_TEXT[f] || f).join('，') + '</span>'
      : ' · <span class="ok">正常</span>';
    setStatus(`${modeInfo(state.mode).label} 已录：${st.duration.toFixed(1)} s · ${st.rmsDbfs.toFixed(0)} dBFS · 峰值 ${st.peakDbfs.toFixed(0)} dBFS${flagHtml}${up}`);
  } else if (state.skipped.has(key)) {
    setStatus('<span class="warn">这句已标记跳过</span>，随时可以回来补录。');
  } else {
    setStatus('');
  }

  $('micInfo').textContent = lastMicInfo ? `麦克风：${lastMicInfo}` : '';
}

function paintList() {
  const onlyPending = $('onlyPending').checked;
  const body = $('listBody');
  body.innerHTML = '';
  state.sentences.forEach((s, i) => {
    const w = hasTake('whisper', s.id);
    const n = hasTake('normal', s.id);
    if (onlyPending && w && n) return;
    const row = document.createElement('div');
    row.className = 'list-row' + (i === state.index ? ' cur' : '');
    row.dataset.index = String(i);
    const cell = (mode, done) => {
      if (done) return '<span class="st done">✓</span>';
      if (state.skipped.has(takeKey(mode, s.id))) return '<span class="st skip">–</span>';
      return '<span class="st none">·</span>';
    };
    row.innerHTML =
      `<span class="sid">${escapeHtml(s.id)}</span>` +
      `<span class="txt">${escapeHtml(s.text)}</span>` +
      cell('whisper', w) +
      cell('normal', n);
    body.appendChild(row);
  });
  const w = countMode('whisper');
  const n = countMode('normal');
  const len = state.sentences.length;
  $('listSummary').textContent = `共 ${len} 句 · 气声 ${w} · 标准音 ${n} · 缺 气声 ${len - w} / 标准音 ${len - n}`;
}

function paintExport() {
  const w = countMode('whisper');
  const n = countMode('normal');
  const pieces = [`待导出：气声 ${w} 段 · 标准音 ${n} 段`];
  if (state.noise) pieces.push('含 noise.wav');
  pieces.push(`目录 <code>${escapeHtml(state.settings.zipRoot)}/whisper|normal/&lt;id&gt;.wav</code>`);
  $('exportSummary').innerHTML = pieces.join(' · ');
  $('exportBtn').disabled = state.takes.size === 0 || exporting;
  $('noiseBtn').textContent = state.noise ? '重录 5 秒环境噪声' : '录 5 秒环境噪声';
  if (state.noise) {
    $('noiseStatus').textContent =
      `noise.wav 已保存：${state.noise.meta.duration.toFixed(1)} s · ${state.noise.meta.rmsDbfs.toFixed(1)} dBFS（导出时放在 ZIP 根目录）`;
  }
}

/* ---------- 录音 ---------- */

async function toggleRecord() {
  if (state.busy) return;
  if (state.recording) await stopTake(false);
  else await startTake();
}

async function startTake() {
  const s = currentSentence();
  if (!s) return;
  if (!store) return;
  clearFlash();
  state.busy = true;
  state.active = { mode: state.mode, index: state.index, id: s.id, ref: s.text, category: s.category || '' };
  paintCard();
  setStatus('正在打开麦克风…');
  try {
    session = await startRecording(onLevel);
  } catch (e) {
    session = null;
    state.busy = false;
    state.active = null;
    paintCard();
    setStatus(`<span class="err">拿不到麦克风：${escapeHtml(msgOf(e))}</span>\n需要 HTTPS 或 localhost，并在弹窗里允许麦克风。`);
    return;
  }
  state.busy = false;
  state.recording = true;
  state.livePeak = 0;
  $('modeBadge').textContent = '录音中';
  $('modeBadge').className = 'badge on';
  $('liveTag').className = 'live-tag';
  $('liveTag').textContent = '说话…';
  $('timer').textContent = '0.0 s';
  paintCard();
  setStatus('录音中…说完点「停止」。');
  maxTimer = setTimeout(() => {
    stopTake(false);
  }, MAX_TAKE_SECONDS * 1000);
}

function onLevel({ rms, peak, seconds }) {
  if (!state.recording) return;
  if (peak > state.livePeak) state.livePeak = peak;
  $('timer').textContent = seconds.toFixed(1) + ' s';
  const tag = $('liveTag');
  if (peak >= 0.999) {
    tag.className = 'live-tag clip';
    tag.textContent = '削波！离麦远一点';
  } else if (dbFromAmp(rms) < -50) {
    tag.className = 'live-tag quiet';
    tag.textContent = '太轻，靠近一点';
  } else {
    tag.className = 'live-tag';
    tag.textContent = '录音中';
  }
  drawMeter(rms, peak);
}

async function stopTake(fromHidden) {
  if (!session) return;
  const cur = session;
  const act = state.active || { mode: state.mode, index: state.index, id: currentSentence().id, ref: currentSentence().text, category: currentSentence().category };
  session = null;
  state.active = null;
  state.recording = false;
  clearTimeout(maxTimer);
  $('liveTag').className = 'live-tag';
  $('liveTag').textContent = '处理中';
  $('modeBadge').textContent = '处理中';
  $('modeBadge').className = 'badge busy';
  if (!fromHidden) setStatus('处理中：重采样 16 kHz → 编码 WAV…');

  let res;
  try {
    res = await cur.stop();
  } catch (e) {
    $('modeBadge').textContent = '就绪';
    $('modeBadge').className = 'badge';
    paintCard();
    setStatus('<span class="err">录音停止失败：' + escapeHtml(msgOf(e)) + '</span>');
    return;
  }
  if (!res.samples || !res.samples.length) {
    $('modeBadge').textContent = '就绪';
    $('modeBadge').className = 'badge';
    paintCard();
    setStatus('<span class="err">没采到音频（可能是设备被占用），请重录。</span>');
    return;
  }

  const nativeRate = res.sampleRate || TARGET_RATE;
  const pcm16 = resample(res.samples, nativeRate, TARGET_RATE);
  const stats = analyze(pcm16, TARGET_RATE);
  const flags = judge(stats);
  const blob = encodeWav(pcm16, TARGET_RATE);
  const keepRaw = state.settings.keepRaw && nativeRate !== TARGET_RATE;
  const rawBlob = keepRaw ? encodeWav(res.samples, nativeRate) : null;
  const mic = micSummary(res.settings, nativeRate);

  const take = {
    key: takeKey(act.mode, act.id),
    mode: act.mode,
    id: act.id,
    category: act.category,
    ref: act.ref,
    blob,
    raw: rawBlob,
    recordedAt: new Date().toISOString(),
    app: APP_VERSION,
    meta: {
      duration: stats.duration,
      rmsDbfs: Math.round(stats.rmsDbfs * 10) / 10,
      peakDbfs: Math.round(stats.peakDbfs * 10) / 10,
      active: Math.round(stats.active * 100) / 100,
      clipCount: stats.clipCount,
      nativeRate,
      flags,
      mic,
    },
  };
  try {
    await store.putTake(take);
  } catch (e) {
    setStatus('<span class="err">写入本地存储失败（可能空间不足）：' + escapeHtml(msgOf(e)) + '</span>');
  }
  state.takes.set(take.key, take);
  state.skipped.delete(take.key);
  await store.setKV('skipped', [...state.skipped]);
  state.micInfo = mic;

  $('modeBadge').textContent = '就绪';
  $('modeBadge').className = 'badge';

  if (fromHidden) {
    flash('<span class="warn">页面切后台导致录音中断，请重录这一句。</span>');
  } else {
    const bad = flags.filter((f) => f === 'clipped' || f === 'silent' || f === 'short');
    const flagHtml = flags.length ? ' · <span class="warn">' + flags.map((f) => FLAG_TEXT[f] || f).join('，') + '</span>' : '';
    let head = `<span class="ok">已保存</span> ${modeInfo(act.mode).label} · ${escapeHtml(act.id)} · ${stats.duration.toFixed(1)} s · ${stats.rmsDbfs.toFixed(0)} dBFS${flagHtml}`;
    if (bad.length) head += '\n建议重录这一句（点「重录」）。';
    flash(head);
  }
  const at = state.sentences.findIndex((x) => x.id === act.id);
  if (at >= 0) state.index = at;
  advanceAfterSave(act.mode, act.id);
  await persistCursor();
  paintAll();
  drawMeter(0, 0);
  $('timer').textContent = stats.duration.toFixed(1) + ' s';
  enqueueUpload(take);
}

function micSummary(s, nativeRate) {
  const rate = s && s.sampleRate ? s.sampleRate : nativeRate;
  const bits = [];
  if (s && s.label) bits.push(s.label);
  bits.push((rate / 1000).toFixed(1) + ' kHz');
  const mark = (v) => (v === false ? '关' : v === true ? '开' : '未知');
  bits.push(`AGC ${mark(s && s.autoGainControl)}`, `降噪 ${mark(s && s.noiseSuppression)}`, `回声消除 ${mark(s && s.echoCancellation)}`);
  return bits.join(' · ');
}

function advanceAfterSave(mode, id) {
  const policy = state.settings.autoNext;
  if (policy === 'none') return;
  if (policy === 'same') {
    if (state.index < state.sentences.length - 1) state.index += 1;
    return;
  }
  const other = MODES.find((m) => m.key !== mode);
  if (!hasTake(other.key, id)) {
    state.mode = other.key;
    return;
  }
  const next = findPending(state.index + 1, mode);
  if (next !== -1) {
    state.index = next;
    return;
  }
  const otherNext = findPending(0, other.key);
  if (otherNext !== -1) {
    state.mode = other.key;
    state.index = otherNext;
  }
}

function findPending(from, mode) {
  const len = state.sentences.length;
  for (let k = 0; k < len; k++) {
    const i = (from + k) % len;
    if (!hasTake(mode, state.sentences[i].id)) return i;
  }
  return -1;
}

function go(delta) {
  if (state.recording || state.busy) return;
  clearFlash();
  const len = state.sentences.length;
  state.index = Math.max(0, Math.min(len - 1, state.index + delta));
  persistCursor();
  paintAll();
}

function switchMode(key) {
  if (state.recording || state.busy) return;
  clearFlash();
  state.mode = key;
  persistCursor();
  paintAll();
}

function skipCurrent() {
  if (state.recording || state.busy) return;
  const s = currentSentence();
  if (!s) return;
  clearFlash();
  state.skipped.add(takeKey(state.mode, s.id));
  store.setKV('skipped', [...state.skipped]);
  if (state.index < state.sentences.length - 1) state.index += 1;
  persistCursor();
  paintAll();
}

function playCurrent() {
  const s = currentSentence();
  const take = s && state.takes.get(takeKey(state.mode, s.id));
  if (!take) return;
  if (playUrl) URL.revokeObjectURL(playUrl);
  playUrl = URL.createObjectURL(take.blob);
  const audio = new Audio(playUrl);
  audio.play().catch((e) => setStatus('<span class="warn">试听失败：' + escapeHtml(msgOf(e)) + '</span>'));
}

/* ---------- 电平表 ---------- */

let meterCtx = null;

function sizeMeter() {
  const c = $('meter');
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(120, c.clientWidth);
  c.width = Math.round(w * dpr);
  c.height = Math.round(46 * dpr);
  meterCtx = c.getContext('2d');
  meterCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function dbToX(db, w) {
  const t = (Math.max(-60, Math.min(0, db)) + 60) / 60;
  return t * w;
}

function drawMeter(rmsAmp, peakAmp) {
  const c = $('meter');
  if (!meterCtx) return;
  const w = c.clientWidth;
  const h = 46;
  const g = meterCtx;
  g.clearRect(0, 0, w, h);
  g.fillStyle = '#0b0e13';
  g.fillRect(0, 0, w, h);

  const rmsDb = dbFromAmp(rmsAmp || 0);
  const peakDb = dbFromAmp(peakAmp || 0);
  const x = dbToX(rmsDb, w);
  g.fillStyle = rmsDb < -45 ? '#7a6320' : rmsDb < -12 ? '#1f6f4a' : '#2f8f62';
  g.fillRect(0, 6, x, h - 12);

  // -45 dBFS 过轻线
  const qx = dbToX(-45, w);
  g.strokeStyle = '#4a4022';
  g.setLineDash([4, 4]);
  g.beginPath();
  g.moveTo(qx, 0);
  g.lineTo(qx, h);
  g.stroke();
  g.setLineDash([]);

  // 峰值线：接近 0 时标红
  const px = dbToX(peakDb, w);
  g.strokeStyle = peakAmp >= 0.999 ? '#ff6b6b' : '#8b95a8';
  g.lineWidth = 2;
  g.beginPath();
  g.moveTo(px, 2);
  g.lineTo(px, h - 2);
  g.stroke();
  g.lineWidth = 1;
}

/* ---------- 句子清单 ---------- */

function parseSentences(raw) {
  const text = (raw || '').trim();
  if (!text) return [];
  if (text.startsWith('[')) {
    try {
      const arr = JSON.parse(text);
      if (Array.isArray(arr)) {
        return arr
          .map((o, i) => ({
            id: String(o.id != null ? o.id : String(i + 1).padStart(3, '0')),
            category: o.category || o.cat || '自定义',
            text: String(o.text != null ? o.text : o.sentence || '').trim(),
          }))
          .filter((r) => r.text);
      }
    } catch (e) {
      /* 不是 JSON，按行解析 */
    }
  }
  const out = [];
  for (const line of text.split(/\r?\n/)) {
    const l = line.trim();
    if (!l || l.startsWith('#')) continue;
    let id = '';
    let category = '';
    let body = l;
    if (l.includes('\t')) {
      const p = l.split('\t').map((x) => x.trim()).filter(Boolean);
      if (p.length >= 3) {
        id = p[0];
        category = p[1];
        body = p.slice(2).join(' ');
      } else if (p.length === 2) {
        category = p[0];
        body = p[1];
      }
    } else {
      const m = l.match(/^(\d{1,3})\s*[,，]\s*([^,，]{1,8})\s*[,，]\s*(.+)$/);
      if (m) {
        id = m[1];
        category = m[2];
        body = m[3];
      }
    }
    if (!body) continue;
    out.push({ id: id || String(out.length + 1).padStart(3, '0'), category: category || '自定义', text: body });
  }
  return out;
}

async function applySentences(raw) {
  const rows = parseSentences(raw);
  if (!rows.length) {
    $('custStatus').innerHTML = '<span class="err">没解析出句子，检查是不是一行一句。</span>';
    return;
  }
  const seen = new Set();
  const uniq = [];
  let dup = 0;
  for (const r of rows) {
    if (seen.has(r.id)) {
      dup++;
      continue;
    }
    seen.add(r.id);
    uniq.push(r);
  }
  state.sentences = uniq;
  state.custom = true;
  state.index = 0;
  clearFlash();
  await store.setKV('sentences', uniq);
  await persistCursor();
  $('custStatus').innerHTML = `已应用 <span class="ok">${uniq.length} 句</span>` + (dup ? `（跳过 ${dup} 个重复编号）` : '') +
    '<br>已录的音频按「模式+编号」保存；如果改了同一编号的文本，导出时仍用录音当时的文本。';
  paintAll();
  updateStorageInfo();
}

async function resetSentences() {
  state.sentences = BUILTIN_SENTENCES.slice();
  state.custom = false;
  state.index = 0;
  clearFlash();
  await store.setKV('sentences', null);
  await persistCursor();
  $('custText').value = '';
  $('custStatus').innerHTML = `已恢复内置 <span class="ok">${state.sentences.length} 句</span>（与 data/bench_zh.tsv 一致）。`;
  paintAll();
}

/* ---------- 导出 ---------- */

function sanitizeRoot(v) {
  const s = String(v || '')
    .trim()
    .replace(/[\\/:*?"<>|]+/g, '')
    .replace(/^\.+/, '')
    .replace(/\/+$/, '');
  return s || 'bench-real';
}

/** 自定义清单的编号可能带奇怪字符，落到文件名前先收敛成安全字符 */
function fileSafeId(id) {
  return String(id || '').trim().replace(/[\\/:*?"<>|\s.]+/g, '_') || 'unnamed';
}

const CSV_HEADER = ['mode', 'id', 'category', 'ref', 'file', 'raw_file', 'duration_s', 'rms_dbfs', 'peak_dbfs', 'active_ratio', 'flags', 'native_rate', 'recorded_at', 'mic'];

async function doExport() {
  if (exporting) return;
  const root = sanitizeRoot($('zipRoot').value);
  $('zipRoot').value = root;
  state.settings.zipRoot = root;
  persistSettings();
  exporting = true;
  $('exportBtn').disabled = true;

  try {
    const takes = [...state.takes.values()]
      .filter((t) => t.key !== 'noise')
      .sort((a, b) => (a.mode === b.mode ? a.id.localeCompare(b.id) : MODES.findIndex((m) => m.key === a.mode) - MODES.findIndex((m) => m.key === b.mode)));

    if (!takes.length) {
      $('exportInfo').innerHTML = '<span class="warn">还没有录音，先录一句再导出。</span>';
      return;
    }

    const entries = [];
    const rows = [CSV_HEADER.slice()];
    for (const t of takes) {
      const mode = modeInfo(t.mode);
      const sid = fileSafeId(t.id);
      const file = `${root}/${mode.key}/${sid}.wav`;
      entries.push({ name: file, data: t.blob });
      let rawFile = '';
      if (t.raw) {
        rawFile = `${root}/raw/${mode.key}/${sid}.wav`;
        entries.push({ name: rawFile, data: t.raw });
      }
      rows.push([
        mode.key, t.id, t.category, t.ref, file, rawFile,
        t.meta.duration.toFixed(2), t.meta.rmsDbfs.toFixed(1), t.meta.peakDbfs.toFixed(1),
        t.meta.active.toFixed(2), (t.meta.flags || []).join('|'), t.meta.nativeRate,
        t.recordedAt, t.meta.mic || '',
      ]);
    }
    if (state.noise && state.noise.blob) {
      const file = `${root}/noise.wav`;
      entries.push({ name: file, data: state.noise.blob });
      const m = state.noise.meta;
      rows.push(['noise', 'noise', '环境噪声', '', file, '', m.duration.toFixed(2), m.rmsDbfs.toFixed(1), m.peakDbfs.toFixed(1), m.active.toFixed(2), (m.flags || []).join('|'), m.nativeRate, state.noise.recordedAt, m.mic || '']);
    }

    const missing = missingIds();
    entries.push({ name: `${root}/manifest.csv`, data: toCsv(rows) });
    entries.push({ name: `${root}/README.txt`, data: buildReadme(root, missing) });

    $('exportInfo').textContent = '打包中…';
    const zip = await makeZip(entries, (i, n) => {
      $('exportInfo').textContent = `打包中… ${i}/${n}`;
    });
    const name = `${root}.zip`;
    downloadBlob(zip, name);
    const mb = zip.size < 1024 * 1024 ? (zip.size / 1024).toFixed(0) + ' KB' : (zip.size / 1024 / 1024).toFixed(2) + ' MB';
    $('exportInfo').innerHTML = `已生成 <span class="ok">${escapeHtml(name)}</span>（${mb}，${rows.length - 1} 条录音）` +
      (missing.total ? `；缺 ${missing.total} 句，见 README.txt` : '；全部录完');

    lastZipFile = null;
    if (navigator.canShare) {
      try {
        const f = new File([zip], name, { type: 'application/zip' });
        if (navigator.canShare({ files: [f] })) {
          lastZipFile = f;
          $('shareBtn').hidden = false;
        }
      } catch (e) {
        /* 忽略 */
      }
    }
    updateStorageInfo();
  } catch (e) {
    $('exportInfo').innerHTML = '<span class="err">导出失败：' + escapeHtml(msgOf(e)) + '</span>';
  } finally {
    exporting = false;
    paintExport();
  }
}

async function shareZip() {
  if (!lastZipFile) return;
  try {
    await navigator.share({ files: [lastZipFile], title: lastZipFile.name });
  } catch (e) {
    $('exportInfo').innerHTML = '<span class="warn">分享取消或失败：' + escapeHtml(msgOf(e)) + '</span>';
  }
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.rel = 'noopener';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

function missingIds() {
  const out = { total: 0, whisper: [], normal: [] };
  for (const m of MODES) {
    for (const s of state.sentences) if (!hasTake(m.key, s.id)) out[m.key].push(s.id);
    out.total += out[m.key].length;
  }
  return out;
}

function buildReadme(root, missing) {
  const w = countMode('whisper');
  const n = countMode('normal');
  const lines = [
    '气声采集导出 · whisper-type tools/recorder',
    `导出时间：${new Date().toLocaleString('zh-CN')}`,
    `页面版本：${APP_VERSION}`,
    '',
    `目录：${root}/`,
    `  ${root}/whisper/<id>.wav  气声（16 kHz 单声道 PCM16）  ${w}/${state.sentences.length}`,
    `  ${root}/normal/<id>.wav   标准音（同格式）             ${n}/${state.sentences.length}`,
  ];
  if (state.noise) lines.push(`  ${root}/noise.wav         环境噪声（5 s，估噪声底用）`);
  lines.push(
    `  ${root}/raw/…            原始采样率副本（可选，不参与评测）`,
    `  ${root}/manifest.csv      逐句清单：时长/电平/削波/过轻/麦克风`,
    '',
    '用法（把整个目录放到仓库根）：',
    `  python tools/benchmark.py --dir ${root}/whisper --engine sensevoice`,
    `  python tools/benchmark.py --dir ${root}/normal --engine sensevoice`,
    '  汇总：python tools/compare_modes.py',
    '',
    '判读：flags 里 clipped=削波、quiet=低于 -45 dBFS、silent=低于 -70、short=不足 0.8 s；',
    '这些句子建议重录，否则 CER 会被采集质量带偏。',
  );
  if (missing.total) {
    lines.push('', '未录：');
    for (const m of MODES) {
      if (missing[m.key].length) lines.push(`  ${m.key}: ${missing[m.key].length} 句 -> ${missing[m.key].join(', ')}`);
    }
  } else {
    lines.push('', '两种模式都已录完。');
  }
  return lines.join('\n') + '\n';
}

/* ---------- 环境噪声 ---------- */

let noiseSession = null;
let noiseTimer = 0;

async function toggleNoise() {
  if (noiseSession) {
    await finishNoise();
    return;
  }
  if (state.recording || state.busy) return;
  state.busy = true;
  $('noiseStatus').textContent = '正在打开麦克风…';
  try {
    noiseSession = await startRecording(() => {});
  } catch (e) {
    noiseSession = null;
    state.busy = false;
    $('noiseStatus').innerHTML = '<span class="err">' + escapeHtml(msgOf(e)) + '</span>';
    return;
  }
  state.busy = false;
  $('noiseBtn').textContent = '■ 停止并保存';
  let left = 5;
  $('noiseStatus').textContent = '保持安静，录 5 秒环境噪声…';
  noiseTimer = setInterval(() => {
    left -= 1;
    if (left > 0) {
      $('noiseStatus').textContent = `保持安静…还剩 ${left} s`;
      return;
    }
    finishNoise();
  }, 1000);
}

async function finishNoise() {
  const cur = noiseSession;
  noiseSession = null;
  clearInterval(noiseTimer);
  noiseTimer = 0;
  if (!cur) return;
  $('noiseBtn').disabled = true;
  $('noiseStatus').textContent = '处理中…';
  try {
    const res = await cur.stop();
    const nativeRate = res.sampleRate || TARGET_RATE;
    const pcm16 = resample(res.samples, nativeRate, TARGET_RATE);
    const stats = analyze(pcm16, TARGET_RATE);
    state.noise = {
      blob: encodeWav(pcm16, TARGET_RATE),
      recordedAt: new Date().toISOString(),
      meta: {
        duration: stats.duration,
        rmsDbfs: Math.round(stats.rmsDbfs * 10) / 10,
        peakDbfs: Math.round(stats.peakDbfs * 10) / 10,
        active: Math.round(stats.active * 100) / 100,
        flags: judge(stats),
        nativeRate,
        mic: micSummary(res.settings, nativeRate),
      },
    };
    await store.setKV('noise', state.noise);
    paintExport();
  } catch (e) {
    $('noiseStatus').innerHTML = '<span class="err">噪声录音失败：' + escapeHtml(msgOf(e)) + '</span>';
  } finally {
    $('noiseBtn').disabled = false;
    $('noiseBtn').textContent = state.noise ? '重录 5 秒环境噪声' : '录 5 秒环境噪声';
    updateStorageInfo();
  }
}

/* ---------- 可选上传通道 ---------- */

const UPLOAD_TEXT = { pending: '排队中', uploading: '上传中', done: '已上传', failed: '失败', duplicate: '服务器已有' };
let pumping = false;
let retryTimer = 0;

function uploadBase() {
  return (state.upload.baseUrl || '').trim();
}

function uploadEnabled() {
  return !!uploadBase();
}

/** 用户可能填 https://host、https://host/、或完整的 /api/upload */
function uploadEndpoint(base) {
  let b = String(base || '').trim().replace(/\/+$/, '');
  if (!/^https?:\/\//i.test(b)) b = 'https://' + b;
  return /\/api\/upload$/.test(b) ? b : b + '/api/upload';
}

function uploadPingUrl(base) {
  return uploadEndpoint(base).replace(/\/api\/upload$/, '/api/ping');
}

function uploadHeaders() {
  return {
    Authorization: 'Bearer ' + (state.upload.token || ''),
    'Content-Type': 'audio/wav',
  };
}

function uploadSuffix(key) {
  if (!uploadEnabled()) return '';
  const row = state.uploads.get(key);
  if (!row) return '';
  const cls = row.state === 'done' ? 'ok' : row.state === 'failed' ? 'err' : 'warn';
  const text = UPLOAD_TEXT[row.state] || row.state;
  return `\n上传：<span class="${cls}">${text}</span>${row.error ? '（' + escapeHtml(row.error) + '）' : ''}`;
}

/** 单段上传，返回队列状态片段 */
async function uploadTake(take, overwrite) {
  const url = new URL(uploadEndpoint(uploadBase()));
  url.searchParams.set('mode', take.mode);
  url.searchParams.set('id', take.id);
  url.searchParams.set('ref', take.ref || '');
  url.searchParams.set('category', take.category || '');
  url.searchParams.set('meta', JSON.stringify(take.meta || {}));
  if (overwrite) url.searchParams.set('overwrite', '1');

  let res;
  try {
    res = await fetch(url.toString(), { method: 'POST', headers: uploadHeaders(), body: take.blob });
  } catch (e) {
    return { state: 'failed', network: true, error: '连不上服务器（' + msgOf(e) + '）' };
  }
  let body = null;
  try {
    body = await res.json();
  } catch (e) {
    body = null;
  }
  const detail = body && body.message ? String(body.message) : '';
  if (res.ok) return { state: 'done', httpStatus: res.status, error: '', path: (body && body.file) || '' };
  if (res.status === 409) return { state: 'duplicate', httpStatus: 409, error: '服务器已有该 id，未覆盖' };
  if (res.status === 401 || res.status === 403) {
    return { state: 'failed', httpStatus: res.status, auth: true, error: '口令不对（' + res.status + '），检查设置里的口令' };
  }
  if (res.status === 404) return { state: 'failed', httpStatus: 404, fatal: true, error: '地址不对（404），检查服务器地址' };
  if (res.status === 413) return { state: 'failed', httpStatus: 413, fatal: true, error: '超过服务器大小限制（413）' };
  if (res.status === 415 || res.status === 422) {
    return { state: 'failed', httpStatus: res.status, fatal: true, error: '服务器拒收：' + (detail || '不是 16 kHz 单声道 WAV') };
  }
  return { state: 'failed', httpStatus: res.status, error: '服务器错误（' + res.status + '）' + (detail ? '：' + detail : '') };
}

async function enqueueUpload(take) {
  if (!uploadEnabled() || !take || !take.blob || !store) return;
  if (take.key === 'noise') return; // 噪声段不自动上传
  const row = {
    key: take.key,
    mode: take.mode,
    id: take.id,
    state: 'pending',
    error: '',
    httpStatus: 0,
    attempts: 0,
    overwrite: false,
    updatedAt: new Date().toISOString(),
  };
  state.uploads.set(take.key, row);
  await store.putUpload(row);
  paintUpload();
  paintCard();
  pumpUploads();
}

async function pumpUploads() {
  if (pumping || !uploadEnabled() || !store) return;
  pumping = true;
  try {
    const rows = [...state.uploads.values()].filter((r) => r.state !== 'done' && r.state !== 'duplicate');
    for (const row of rows) {
      const take = state.takes.get(row.key);
      if (!take) {
        state.uploads.delete(row.key);
        await store.delUpload(row.key);
        continue;
      }
      row.state = 'uploading';
      row.attempts = (row.attempts || 0) + 1;
      await store.putUpload(row);
      paintUpload();
      const result = await uploadTake(take, row.overwrite === true);
      Object.assign(row, result);
      row.updatedAt = new Date().toISOString();
      if (result.state === 'done') {
        row.overwrite = false;
        row.error = '';
      }
      await store.putUpload(row);
      paintUpload();
      paintCard();
      if (result.auth) break; // 口令错了就别继续打服务器
    }
  } finally {
    pumping = false;
  }
  scheduleRetry();
}

function scheduleRetry() {
  clearTimeout(retryTimer);
  if (!uploadEnabled()) return;
  const retryable = [...state.uploads.values()].filter(
    (r) => r.state === 'failed' && !r.auth && !r.fatal && (r.attempts || 0) < 4,
  );
  if (!retryable.length) return;
  const attempts = Math.min(...retryable.map((r) => r.attempts || 1));
  const delay = Math.min(60000, 3000 * Math.pow(2, Math.max(0, attempts - 1)));
  retryTimer = setTimeout(() => pumpUploads(), delay);
}

async function retryUpload(key, overwrite) {
  const row = state.uploads.get(key);
  if (!row) return;
  row.overwrite = !!overwrite;
  row.state = 'pending';
  row.error = '';
  row.attempts = 0;
  row.auth = false;
  row.fatal = false;
  await store.putUpload(row);
  paintUpload();
  pumpUploads();
}

async function saveUploadSettings() {
  const base = $('upBase').value.trim();
  const token = $('upToken').value;
  state.upload.baseUrl = base;
  state.upload.token = token;
  await store.setKV('upload', { baseUrl: base, token });
  paintUpload();
  paintCard();
  if (!base) {
    $('upInfo').innerHTML = '已关闭上传：以后录音只存本机。';
    return;
  }
  $('upInfo').textContent = '正在测试连接…';
  try {
    const res = await fetch(uploadPingUrl(base), {
      method: 'POST',
      headers: { Authorization: 'Bearer ' + token },
    });
    if (res.ok) {
      $('upInfo').innerHTML = '<span class="ok">连接正常，口令校验通过</span>';
    } else if (res.status === 401 || res.status === 403) {
      $('upInfo').innerHTML = '<span class="err">口令不对（' + res.status + '），检查口令后重试</span>';
    } else if (res.status === 404) {
      $('upInfo').innerHTML = '<span class="err">地址不对（404）：填服务器根地址，例如 https://rec.example.com</span>';
    } else {
      $('upInfo').innerHTML = '<span class="err">服务器返回 ' + res.status + '</span>';
    }
  } catch (e) {
    $('upInfo').innerHTML = '<span class="err">连不上：' + escapeHtml(msgOf(e)) + '（检查地址 / 证书 / 防火墙）</span>';
  }
  pumpUploads();
}

async function uploadAllLocal() {
  if (!uploadEnabled()) {
    $('upInfo').innerHTML = '<span class="warn">先填服务器地址并保存，再补传。</span>';
    return;
  }
  let n = 0;
  for (const take of state.takes.values()) {
    if (take.key === 'noise') continue;
    const row = state.uploads.get(take.key);
    if (row && (row.state === 'done' || row.state === 'duplicate')) continue;
    await enqueueUpload(take);
    n++;
  }
  $('upInfo').innerHTML = n ? `已把 ${n} 段加入上传队列` : '没有需要补传的录音';
}

function paintUpload() {
  const on = uploadEnabled();
  const badge = $('uploadBadge');
  badge.textContent = on ? '已启用' : '未启用';
  badge.className = 'badge' + (on ? ' busy' : '');

  const rows = [...state.uploads.values()];
  const done = rows.filter((r) => r.state === 'done').length;
  const dup = rows.filter((r) => r.state === 'duplicate').length;
  const failed = rows.filter((r) => r.state === 'failed').length;
  const waiting = rows.length - done - dup - failed;

  if (!on) {
    $('upInfo').innerHTML = '没填服务器地址：录音只存本机，行为和之前完全一样。';
    $('upQueue').hidden = true;
  } else if ($('upInfo').textContent === '') {
    $('upInfo').innerHTML = '已开启自动上传，录完立即发送。';
  }
  if (on && rows.length) {
    $('upQueue').hidden = false;
    $('upQueue').innerHTML =
      `队列：已上传 ${done}${waiting ? ` · 排队 ${waiting}` : ''}` +
      `${failed ? ` · <span class="warn">失败 ${failed}</span>` : ''}` +
      `${dup ? ` · <span class="warn">服务器已有 ${dup}</span>` : ''}`;
  } else {
    $('upQueue').hidden = true;
  }

  const list = $('upList');
  list.innerHTML = '';
  if (!on || !rows.length) {
    list.hidden = true;
    return;
  }
  list.hidden = false;
  rows.sort((a, b) => (a.key < b.key ? -1 : 1));
  for (const r of rows) {
    const div = document.createElement('div');
    div.className = 'up-row';
    const cls = r.state === 'done' ? 'done' : r.state === 'failed' ? 'skip' : r.state === 'duplicate' ? 'skip' : 'none';
    div.innerHTML =
      `<span class="sid">${escapeHtml(r.id)}</span>` +
      `<span class="txt">${escapeHtml(modeInfo(r.mode).label)} · <span class="${cls}">${UPLOAD_TEXT[r.state] || r.state}</span>` +
      `${r.error ? ' · ' + escapeHtml(r.error) : ''}</span>`;
    if (r.state !== 'done' && r.state !== 'uploading') {
      const btn = document.createElement('button');
      btn.className = 'mini';
      btn.textContent = r.state === 'duplicate' ? '覆盖' : '重试';
      btn.onclick = () => retryUpload(r.key, r.state === 'duplicate');
      div.appendChild(btn);
    } else {
      const span = document.createElement('span');
      div.appendChild(span);
    }
    list.appendChild(div);
  }
}

/* ---------- 存储与清理 ---------- */

async function updateStorageInfo() {
  if (!store) return;
  const est = await store.estimate();
  const persisted = await store.persisted();
  const used = est.usage ? (est.usage / 1024 / 1024).toFixed(1) + ' MB' : '未知';
  const quota = est.quota ? (est.quota / 1024 / 1024 / 1024).toFixed(1) + ' GB' : '未知';
  const count = state.takes.size;
  $('storageInfo').innerHTML =
    `本机已存 <span class="ok">${count}</span> 段录音 · 已用 ${used} / 配额 ${quota} · ` +
    `持久存储 ${persisted ? '<span class="ok">已授予</span>' : '<span class="warn">未授予</span>'}` +
    (store.ephemeral ? '<br><span class="err">IndexedDB 不可用，录音只在内存里</span>' : '');
}

async function clearAll() {
  if (!confirm('清空本机所有录音（含 noise.wav 和上传队列）？导出过 ZIP 的话才建议清。')) return;
  await store.clearTakes();
  await store.clearUploads();
  await store.setKV('noise', null);
  await store.setKV('skipped', []);
  state.takes.clear();
  state.skipped.clear();
  state.uploads.clear();
  state.noise = null;
  paintAll();
  paintUpload();
  setStatus('<span class="ok">已清空本机录音。</span>');
  updateStorageInfo();
}

async function persistCursor() {
  if (!store) return;
  await store.setKV('cursor', { index: state.index, mode: state.mode });
}

function persistSettings() {
  if (store) store.setKV('settings', state.settings);
}

function isIOS() {
  const ua = navigator.userAgent || '';
  return /iPad|iPhone|iPod/.test(ua) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
}

init().catch((e) => {
  document.body.insertAdjacentHTML('afterbegin', `<div class="banner err">初始化失败：${escapeHtml(msgOf(e))}</div>`);
});
