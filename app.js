// Earshot main thread: UI, audio decoding, recording, playback, editing, export.
// The speech model runs in worker.js; this file decides GPU vs CPU and falls back.

import {
  SAMPLE_RATE, SAMPLE_URL, MODELS, DEFAULT_MODEL, MODEL_CACHE_NAME, LANGUAGES,
  getModel, modelSizeLabel, modelFileUrls, languageName, isLanguageCode,
  formatClock, formatDurationWords, formatEta, estimateRemaining, formatBytes,
  toSRT, toVTT, toTXT, toJSON, safeBaseName, cleanText,
  findActiveIndex, findMatches, isMediaFile, mediaKind, isNetworkError,
  mixdown, resampleLinear,
} from './core.js';

const TAG = '[earshot]';
const STORE_KEY = 'earshot:last:v1';
const PREFS_KEY = 'earshot:prefs:v1';
const MAX_FILE_BYTES = 2 * 1024 ** 3;
const REDUCED_MOTION = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

const $ = (id) => document.getElementById(id);
const els = {
  hero: $('hero'),
  modeBadge: $('modeBadge'), modeLabel: $('modeLabel'), modeSub: $('modeSub'),
  startCard: $('startCard'), dropzone: $('dropzone'), chooseBtn: $('chooseBtn'), recordBtn: $('recordBtn'),
  sampleBtn: $('sampleBtn'), fileInput: $('fileInput'), startError: $('startError'),
  optionsHome: $('optionsHome'), optionsRerun: $('optionsRerun'), options: $('options'),
  langSelect: $('langSelect'), optNote: $('optNote'),
  lastStrip: $('lastStrip'), lastName: $('lastName'), lastMeta: $('lastMeta'), lastOpen: $('lastOpen'), lastClear: $('lastClear'),
  recorderCard: $('recorderCard'), recTitle: $('recTitle'), recTime: $('recTime'), recWave: $('recWave'),
  recHint: $('recHint'), recStop: $('recStop'), recStopLabel: $('recStopLabel'), recDiscard: $('recDiscard'),
  session: $('session'),
  statusCard: $('statusCard'), statusTitle: $('statusTitle'), statusDetail: $('statusDetail'),
  bar: $('bar'), barFill: $('barFill'), cancelBtn: $('cancelBtn'),
  errorCard: $('errorCard'), errorTitle: $('errorTitle'), errorText: $('errorText'),
  retryBtn: $('retryBtn'), startOverBtn: $('startOverBtn'),
  notice: $('notice'), noticeText: $('noticeText'), noticeClose: $('noticeClose'),
  resultName: $('resultName'), resultMeta: $('resultMeta'), newBtn: $('newBtn'),
  player: $('player'), playerNote: $('playerNote'),
  searchInput: $('searchInput'), searchCount: $('searchCount'), searchPrev: $('searchPrev'), searchNext: $('searchNext'),
  copyBtn: $('copyBtn'), editHint: $('editHint'),
  transcript: $('transcript'), live: $('live'),
  placeholder: $('placeholder'), placeholderTitle: $('placeholderTitle'), placeholderText: $('placeholderText'),
  rerun: $('rerun'), rerunBtn: $('rerunBtn'), rerunNote: $('rerunNote'),
  savedNote: $('savedNote'), clearBtn: $('clearBtn'),
  dropOverlay: $('dropOverlay'), toast: $('toast'), srStatus: $('srStatus'), attachInput: $('attachInput'),
};

const state = {
  mode: null, // 'webgpu' | 'wasm'
  modeReason: '',
  modeReady: null,
  view: 'start', // 'start' | 'recording' | 'session'
  busy: false,
  job: null,
  transcript: null,
  media: null, // { url, el, kind, source, name }
  prefs: loadPrefs(),
  cached: {}, // modelKey -> true | false | null (unknown)
  activeIndex: -1,
  search: { query: '', matches: [], current: -1 },
};

let jobSeq = 0;
let worker = null;
let workerAlive = false;

// ---------------------------------------------------------------------------
// Storage (every access wrapped: private mode, blocked storage and full quotas all throw)
// ---------------------------------------------------------------------------
function storageGet(key) {
  try { return window.localStorage.getItem(key); } catch { return null; }
}
function storageSet(key, value) {
  try { window.localStorage.setItem(key, value); return true; } catch (err) {
    console.warn(TAG, 'could not save to localStorage', err);
    return false;
  }
}
function storageRemove(key) {
  try { window.localStorage.removeItem(key); } catch { /* ignore */ }
}

function loadPrefs() {
  const prefs = { model: DEFAULT_MODEL, language: 'auto', task: 'transcribe' };
  try {
    const saved = JSON.parse(storageGet(PREFS_KEY) || 'null');
    if (saved && MODELS[saved.model]) prefs.model = saved.model;
    if (saved && (saved.language === 'auto' || isLanguageCode(saved.language))) prefs.language = saved.language;
    if (saved && (saved.task === 'transcribe' || saved.task === 'translate')) prefs.task = saved.task;
  } catch { /* ignore */ }
  return prefs;
}
function savePrefs() {
  storageSet(PREFS_KEY, JSON.stringify(state.prefs));
}

function loadSavedTranscript() {
  try {
    const t = JSON.parse(storageGet(STORE_KEY) || 'null');
    if (!t || !Array.isArray(t.segments)) return null;
    const segments = t.segments
      .filter((s) => s && Number.isFinite(s.start) && Number.isFinite(s.end) && typeof s.text === 'string')
      .map((s) => ({ start: s.start, end: s.end, text: s.text }));
    if (!segments.length) return null;
    return { ...t, segments, name: String(t.name || 'Transcript') };
  } catch (err) {
    console.warn(TAG, 'saved transcript unreadable; ignoring', err);
    return null;
  }
}

let saveTimer = 0;
function saveTranscript() {
  clearTimeout(saveTimer);
  const t = state.transcript;
  if (!t || !t.segments.length) return;
  const ok = storageSet(STORE_KEY, JSON.stringify(t));
  els.savedNote.textContent = ok ? 'Saved in this browser only.' : "Couldn't save in this browser (storage is full or blocked). Export to keep it.";
}
function saveSoon(delay = 600) {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveTranscript, delay);
}

// ---------------------------------------------------------------------------
// Small UI helpers
// ---------------------------------------------------------------------------
let toastTimer = 0;
function toast(message, ms = 3200) {
  els.toast.textContent = message;
  els.toast.classList.add('is-shown');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('is-shown'), ms);
}

function announce(message) {
  els.srStatus.textContent = '';
  requestAnimationFrame(() => { els.srStatus.textContent = message; });
}

function showNotice(text, tone = 'warn') {
  els.noticeText.textContent = text;
  els.notice.classList.toggle('is-info', tone === 'info');
  els.notice.hidden = false;
}
function hideNotice() {
  els.notice.hidden = true;
}

function showStartError(text) {
  els.startError.textContent = text;
  els.startError.hidden = !text;
}

/** Two-step confirm for destructive buttons: first press arms it, second press within 4 s acts. */
function armConfirm(button, armedLabel, action) {
  const original = button.textContent;
  let armed = false;
  let timer = 0;
  button.addEventListener('click', () => {
    if (!armed) {
      armed = true;
      button.textContent = armedLabel;
      button.classList.add('is-armed');
      announce(armedLabel);
      timer = setTimeout(reset, 4000);
      return;
    }
    reset();
    action();
  });
  button.addEventListener('blur', () => setTimeout(reset, 150));
  function reset() {
    clearTimeout(timer);
    armed = false;
    button.textContent = original;
    button.classList.remove('is-armed');
  }
}

// ---------------------------------------------------------------------------
// Device mode: WebGPU ("Fast mode") or wasm ("Compatibility mode")
// ---------------------------------------------------------------------------
async function detectMode() {
  const forced = new URLSearchParams(location.search).get('mode');
  if (forced === 'cpu' || forced === 'wasm') return { mode: 'wasm', reason: 'forced' };
  if (!navigator.gpu) return { mode: 'wasm', reason: 'unsupported' };
  try {
    const adapter = await Promise.race([
      navigator.gpu.requestAdapter(),
      new Promise((resolve) => setTimeout(() => resolve('timeout'), 4000)),
    ]);
    if (adapter && adapter !== 'timeout') return { mode: 'webgpu', reason: '' };
    return { mode: 'wasm', reason: adapter === 'timeout' ? 'timeout' : 'no-adapter' };
  } catch (err) {
    console.warn(TAG, 'WebGPU adapter request failed', err);
    return { mode: 'wasm', reason: 'no-adapter' };
  }
}

const MODE_HELP = {
  webgpu: 'Fast mode: Whisper runs on your graphics card with WebGPU.',
  unsupported: "Compatibility mode: this browser doesn't offer WebGPU, so Whisper runs on the CPU. Same results, just slower. Tiny is the quickest model here.",
  'no-adapter': "Compatibility mode: WebGPU is switched off or unavailable on this device, so Whisper runs on the CPU. Same results, just slower.",
  timeout: 'Compatibility mode: the GPU did not respond in time, so Whisper runs on the CPU. Same results, just slower.',
  fallback: "Compatibility mode: your GPU couldn't run the model, so Earshot switched to the CPU. Same results, just slower.",
  forced: 'Compatibility mode (CPU) was requested with ?mode=cpu in the address.',
};

function setMode(mode, reason = '') {
  state.mode = mode;
  state.modeReason = reason;
  els.modeBadge.dataset.mode = mode;
  if (mode === 'webgpu') {
    els.modeLabel.textContent = 'Fast mode';
    els.modeSub.textContent = 'your GPU';
  } else {
    els.modeLabel.textContent = 'Compatibility mode';
    els.modeSub.textContent = 'CPU, slower';
  }
  els.modeBadge.title = mode === 'webgpu' ? MODE_HELP.webgpu : (MODE_HELP[reason] || MODE_HELP.unsupported);
  console.info(TAG, `mode: ${mode}${reason ? ` (${reason})` : ''}`);
  updateModelLabels();
  refreshCacheState();
}

// ---------------------------------------------------------------------------
// Model cache check (honest "download" vs "load from cache" wording)
// transformers.js stores files in Cache Storage under "transformers-cache",
// keyed by their Hub URL.
// ---------------------------------------------------------------------------
async function isModelCached(modelKey, mode) {
  try {
    if (!('caches' in window) || !mode) return null;
    const cache = await caches.open(MODEL_CACHE_NAME);
    const hits = await Promise.all(modelFileUrls(modelKey, mode).map((url) => cache.match(url)));
    return hits.every(Boolean);
  } catch (err) {
    console.warn(TAG, 'cache check failed', err);
    return null;
  }
}

async function refreshCacheState() {
  if (!state.mode) return;
  const mode = state.mode;
  await Promise.all(Object.keys(MODELS).map(async (key) => {
    state.cached[key] = await isModelCached(key, mode);
  }));
  if (mode === state.mode) updateModelLabels();
}

function updateModelLabels() {
  for (const key of Object.keys(MODELS)) {
    const el = document.querySelector(`[data-model-meta="${key}"]`);
    if (!el) continue;
    const m = MODELS[key];
    const saved = state.cached[key] === true;
    el.textContent = !state.mode ? m.blurb : saved ? `${m.blurb} · saved` : `${m.blurb} · ${modelSizeLabel(key, state.mode)}`;
    el.classList.toggle('is-saved', saved);
    const input = document.getElementById(`model-${key}`);
    if (input) input.setAttribute('aria-description', saved ? 'Saved in this browser' : `About ${modelSizeLabel(key, state.mode || 'webgpu')} download`);
  }
  updateOptionNote();
}

function updateOptionNote() {
  const key = state.prefs.model;
  const m = getModel(key);
  const size = modelSizeLabel(key, state.mode || 'webgpu');
  let text;
  if (state.cached[key] === true) {
    text = `${m.label} is saved in this browser, so it starts quickly, even offline.`;
  } else {
    text = `First use downloads the ${m.label} model (about ${size}) from Hugging Face. After that it's saved in your browser and works offline.`;
  }
  if (state.mode === 'wasm') {
    text += key === 'tiny'
      ? ' Compatibility mode runs on the CPU, so expect it to take a while on long recordings.'
      : ' Compatibility mode runs on the CPU and is slower; Tiny is the quickest choice for long recordings.';
  }
  els.optNote.textContent = text;
}

// ---------------------------------------------------------------------------
// Options (model / language / task)
// ---------------------------------------------------------------------------
function buildLanguageOptions() {
  const frag = document.createDocumentFragment();
  const common = ['en', 'es', 'fr', 'de', 'hi', 'zh', 'ja', 'pt', 'ar', 'ru', 'ta'];
  const group1 = document.createElement('optgroup');
  group1.label = 'Common';
  for (const code of common) group1.append(new Option(languageName(code), code));
  const group2 = document.createElement('optgroup');
  group2.label = 'All languages';
  for (const { code, name } of LANGUAGES) group2.append(new Option(name, code));
  frag.append(group1, group2);
  els.langSelect.append(frag);
}

function applyPrefsToUI() {
  const model = document.getElementById(`model-${state.prefs.model}`);
  if (model) model.checked = true;
  els.langSelect.value = state.prefs.language;
  if (els.langSelect.value !== state.prefs.language) els.langSelect.value = 'auto';
  const task = document.getElementById(`task-${state.prefs.task}`);
  if (task) task.checked = true;
  updateOptionNote();
}

function bindOptions() {
  els.options.addEventListener('change', (e) => {
    const t = e.target;
    if (t.name === 'model' && MODELS[t.value]) state.prefs.model = t.value;
    else if (t.name === 'task') state.prefs.task = t.value === 'translate' ? 'translate' : 'transcribe';
    else if (t === els.langSelect) state.prefs.language = t.value;
    savePrefs();
    updateOptionNote();
  });
}

function placeOptions(where) {
  const target = where === 'rerun' ? els.optionsRerun : els.optionsHome;
  if (els.options.parentElement !== target) target.append(els.options);
}

// ---------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------
function showView(view) {
  state.view = view;
  if (view === 'start' && !state.busy && !state.transcript?.segments.length) {
    // An empty or failed job leaves nothing behind; offer the last saved transcript again.
    state.transcript = loadSavedTranscript();
  }
  els.startCard.hidden = view !== 'start';
  els.recorderCard.hidden = view !== 'recording';
  els.session.hidden = view !== 'session';
  els.hero.classList.toggle('is-compact', view !== 'start');
  placeOptions(view === 'session' ? 'rerun' : 'home');
  if (view !== 'start') showStartError('');
  updateLastStrip();
  updateTools();
}

function updateLastStrip() {
  const t = state.transcript;
  const show = state.view === 'start' && !state.busy && t && t.segments.length > 0;
  els.lastStrip.hidden = !show;
  if (show) {
    els.lastName.textContent = t.name;
    els.lastMeta.textContent = `(${formatClock(t.duration)}, ${t.segments.length} ${t.segments.length === 1 ? 'line' : 'lines'}${t.complete === false ? ', incomplete' : ''})`;
  }
}

function updateTools() {
  const hasText = Boolean(state.transcript?.segments.some((s) => cleanText(s.text)));
  els.session.querySelectorAll('[data-tool]').forEach((b) => { b.disabled = state.busy || !hasText; });
  els.newBtn.disabled = state.busy;
  els.clearBtn.disabled = state.busy || !state.transcript?.segments.length;
  els.rerun.hidden = state.busy;
  els.searchInput.disabled = !state.transcript?.segments.length;
  els.editHint.hidden = !state.transcript?.segments.length;
  const canRerun = Boolean(state.media?.source);
  els.rerunBtn.disabled = state.busy || !canRerun;
  els.rerunNote.textContent = canRerun ? 'This replaces the current transcript.' : 'Open the audio file above first.';
  updateLastStrip();
}

// ---------------------------------------------------------------------------
// Status / progress card
// ---------------------------------------------------------------------------
let lastAnnounced = '';
function setStatus({ title, detail = '', progress = null, say = null }) {
  els.statusCard.hidden = false;
  els.errorCard.hidden = true;
  els.statusTitle.textContent = title;
  els.statusDetail.textContent = detail;
  if (progress === null || !Number.isFinite(progress)) {
    els.bar.classList.add('is-indeterminate');
    els.bar.removeAttribute('aria-valuenow');
    els.bar.setAttribute('aria-valuetext', title);
  } else {
    const p = Math.max(0, Math.min(100, progress));
    els.bar.classList.remove('is-indeterminate');
    els.barFill.style.transform = `scaleX(${p / 100})`;
    els.bar.setAttribute('aria-valuenow', String(Math.round(p)));
    els.bar.setAttribute('aria-valuetext', `${Math.round(p)} percent`);
  }
  const spoken = say ?? title;
  if (spoken && spoken !== lastAnnounced) {
    lastAnnounced = spoken;
    announce(spoken);
  }
}
function hideStatus() {
  els.statusCard.hidden = true;
  lastAnnounced = '';
}

function showError({ title, text, retry = true }) {
  hideStatus();
  els.errorTitle.textContent = title;
  els.errorText.textContent = text;
  els.retryBtn.hidden = !retry;
  els.errorCard.hidden = false;
}

// ---------------------------------------------------------------------------
// Audio decoding: AudioContext.decodeAudioData, then OfflineAudioContext to mix
// down to mono and resample to 16 kHz (works in Chrome, Edge, Firefox and Safari).
// ---------------------------------------------------------------------------
async function decodeToMono16k(blob) {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) throw Object.assign(new Error('Web Audio is not available'), { kind: 'unsupported' });
  const data = await blob.arrayBuffer();
  let ctx;
  try {
    // Decoding straight to 16 kHz keeps memory down for long files where supported.
    ctx = new AC({ sampleRate: SAMPLE_RATE });
  } catch {
    ctx = new AC();
  }
  let decoded;
  try {
    decoded = await new Promise((resolve, reject) => {
      const p = ctx.decodeAudioData(data, resolve, reject);
      if (p && typeof p.then === 'function') p.then(resolve, reject);
    });
  } catch (err) {
    throw Object.assign(new Error(err?.message || 'Could not decode audio'), { kind: 'decode', cause: err });
  } finally {
    try { ctx.close(); } catch { /* ignore */ }
  }
  if (!decoded || !decoded.length) throw Object.assign(new Error('No audio track'), { kind: 'empty' });

  const OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const length = Math.max(1, Math.ceil(decoded.duration * SAMPLE_RATE));
  if (OAC) {
    try {
      const offline = new OAC(1, length, SAMPLE_RATE);
      const src = offline.createBufferSource();
      src.buffer = decoded;
      src.connect(offline.destination); // 1-channel destination = standard down-mix
      src.start(0);
      const rendered = await offline.startRendering();
      const mono = new Float32Array(rendered.length);
      if (rendered.copyFromChannel) rendered.copyFromChannel(mono, 0);
      else mono.set(rendered.getChannelData(0));
      return mono;
    } catch (err) {
      console.warn(TAG, 'OfflineAudioContext resample failed; using JS fallback', err);
    }
  }
  const channels = [];
  for (let c = 0; c < decoded.numberOfChannels; c++) channels.push(decoded.getChannelData(c));
  return resampleLinear(mixdown(channels), decoded.sampleRate, SAMPLE_RATE);
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------
function getWorker() {
  if (worker) return worker;
  workerAlive = false;
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.addEventListener('message', onWorkerMessage);
  worker.addEventListener('error', (event) => {
    event.preventDefault?.();
    console.error(TAG, 'worker error event', event.message || event);
    onEngineError({
      id: state.job?.id,
      stage: workerAlive ? 'run' : 'init',
      message: event.message || (workerAlive ? 'The speech engine stopped unexpectedly.' : 'The speech engine could not start.'),
    });
  });
  worker.addEventListener('messageerror', (event) => console.error(TAG, 'worker message error', event));
  return worker;
}

function killWorker() {
  if (worker) {
    worker.terminate();
    worker = null;
    workerAlive = false;
  }
}

function onWorkerMessage(event) {
  const m = event.data || {};
  workerAlive = true;
  const job = state.job;
  if (!job || m.id !== job.id || job.cancelled || job.failed) return;
  switch (m.type) {
    case 'load': onLoad(job, m); break;
    case 'plan': job.windows = m.windows; break;
    case 'stage': onStage(job, m.stage); break;
    case 'language': onLanguage(job, m); break;
    case 'partial': onPartial(job, m); break;
    case 'window': onWindow(job, m); break;
    case 'done': onDone(job, m); break;
    case 'error': onEngineError(m); break;
    default: break;
  }
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------
function startJob(input) {
  if (state.busy) {
    toast('Already transcribing. Cancel it first to start another.');
    return;
  }
  const job = {
    ...input,
    opts: { ...state.prefs },
    attempts: 0,
    fellBack: false,
  };
  runJob(job);
}

async function runJob(job) {
  job.id = ++jobSeq;
  job.attempts += 1;
  job.cancelled = false;
  job.failed = false;
  job.processed = 0;
  job.tStart = 0;
  state.job = job;
  state.busy = true;

  beginSession(job);

  try {
    if (!job.source && job.url) {
      setStatus({ title: 'Fetching the sample', detail: 'John F. Kennedy, inaugural address, 1961 (11 seconds)' });
      let res;
      try {
        res = await fetch(job.url);
      } catch (err) {
        throw Object.assign(new Error(err?.message || 'Network error'), { kind: 'fetch' });
      }
      if (!res.ok) throw Object.assign(new Error(`HTTP ${res.status}`), { kind: 'fetch' });
      const blob = await res.blob();
      job.source = blob.type.startsWith('audio/') ? blob : new Blob([blob], { type: 'audio/wav' });
      job.size = job.source.size;
      if (isStale(job)) return;
      attachMedia(job.source, job.kind, job.name);
    }

    setStatus({ title: 'Reading the audio', detail: `${job.name}${job.size ? ` · ${formatBytes(job.size)}` : ''}` });
    const audio = await decodeToMono16k(job.source);
    if (isStale(job)) return;
    const duration = audio.length / SAMPLE_RATE;
    if (duration < 0.1) throw Object.assign(new Error('too short'), { kind: 'empty' });
    job.duration = duration;
    console.info(TAG, `decoded ${job.name}: ${duration.toFixed(1)} s at 16 kHz mono`);

    state.transcript = newTranscript(job, duration);
    renderMeta();

    if (state.modeReady) await state.modeReady;
    if (isStale(job)) return;
    job.mode = state.mode;
    job.modelCached = await isModelCached(job.opts.model, job.mode);
    if (isStale(job)) return;
    showModelStatus(job, null);

    getWorker().postMessage({
      type: 'run',
      id: job.id,
      audio,
      model: job.opts.model,
      mode: job.mode,
      language: job.opts.language,
      task: job.opts.task,
    }, [audio.buffer]);
  } catch (err) {
    if (isStale(job)) return;
    console.error(TAG, 'could not prepare audio', err);
    failJob(job, describeLocalError(err, job));
  }
}

function isStale(job) {
  return job !== state.job || job.cancelled || job.failed;
}

function newTranscript(job, duration) {
  return {
    v: 1,
    name: job.name,
    kind: job.kind,
    origin: job.origin,
    duration,
    language: job.opts.language === 'auto' ? null : job.opts.language,
    languageSource: job.opts.language === 'auto' ? null : 'chosen',
    languageProbability: null,
    task: job.opts.task,
    model: job.opts.model,
    mode: state.mode,
    createdAt: new Date().toISOString(),
    complete: false,
    stoppedAt: null,
    edited: false,
    segments: [],
  };
}

function beginSession(job) {
  // Keep the previous transcript in storage (flush pending edits); it comes back
  // as "Your last transcript" if this job ends without any text.
  saveTranscript();
  state.transcript = null;
  showView('session');
  els.errorCard.hidden = true;
  if (!job.fellBack || job.attempts === 1) hideNotice();
  els.resultName.textContent = job.name;
  els.resultMeta.replaceChildren();
  els.transcript.replaceChildren();
  els.live.replaceChildren();
  state.activeIndex = -1;
  clearSearch();
  setPlaceholder('working');
  if (job.source) attachMedia(job.source, job.kind, job.name);
  else releaseMedia();
  updateTools();
}

function showModelStatus(job, m) {
  const model = getModel(job.opts.model);
  const size = modelSizeLabel(job.opts.model, job.mode);
  const pct = m && Number.isFinite(m.progress) ? m.progress : null;
  if (pct !== null && pct >= 100) {
    setStatus({
      title: 'Getting the model ready',
      detail: job.mode === 'webgpu'
        ? 'Setting it up on your GPU. This takes a few seconds.'
        : 'Starting the CPU engine. This takes a few seconds.',
    });
    return;
  }
  if (job.modelCached === true) {
    setStatus({
      title: `Loading the ${model.label} model`,
      detail: "From your browser's cache, so there's nothing to download.",
      progress: pct ?? 0,
    });
  } else if (m && m.total > 0) {
    setStatus({
      title: `Downloading the ${model.label} model`,
      detail: `${formatBytes(m.loaded)} of ${formatBytes(m.total)} · a one-time download, then it's saved in your browser`,
      progress: pct ?? 0,
      say: `Downloading the ${model.label} model, about ${size}. This happens once.`,
    });
  } else {
    setStatus({
      title: job.modelCached === false ? `Downloading the ${model.label} model` : `Loading the ${model.label} model`,
      detail: `About ${size} the first time. After that it loads from your browser's cache, even offline.`,
      progress: pct,
    });
  }
}

function onLoad(job, m) {
  if (m.status === 'progress') showModelStatus(job, m);
  else if (m.status === 'start') showModelStatus(job, null);
  else if (m.status === 'ready' || m.status === 'warm') {
    if (job.modelCached !== true) refreshCacheState();
  }
}

function onStage(job, stage) {
  if (stage === 'detecting') {
    setStatus({ title: 'Detecting the language', detail: 'Listening to the first stretch of speech.' });
  } else if (stage === 'transcribing') {
    job.tStart = performance.now();
    updateProgress(job, 0, true);
  }
}

function onLanguage(job, m) {
  const t = state.transcript;
  if (!t) return;
  t.language = m.code;
  t.languageSource = m.detected ? 'detected' : m.fallback ? 'assumed' : 'chosen';
  t.languageProbability = Number.isFinite(m.probability) ? m.probability : null;
  renderMeta();
  if (m.fallback) {
    showNotice("Earshot couldn't work out the language, so it assumed English. If that's wrong, choose the language under \"Transcribe again\" below.");
  } else if (m.detected && t.languageProbability !== null && t.languageProbability < 0.5) {
    showNotice(`This sounds like ${languageName(m.code)}, but Earshot isn't sure. If the text looks wrong, choose the language under "Transcribe again" below.`, 'info');
  }
}

function updateProgress(job, processed, force = false) {
  if (!job.duration) return;
  const before = job.processed;
  job.processed = Math.max(job.processed || 0, Math.min(processed || 0, job.duration));
  if (!force && job.processed === before && job.lastPct !== undefined) return;
  const pct = Math.floor((job.processed / job.duration) * 100);
  const elapsed = job.tStart ? performance.now() - job.tStart : 0;
  const remaining = pct >= 3 ? estimateRemaining(job.processed, job.duration, elapsed) : null;
  const parts = [`${formatClock(job.processed)} of ${formatClock(job.duration)}`];
  if (remaining !== null) parts.push(formatEta(remaining));
  job.lastPct = pct;
  setStatus({
    title: `Transcribing · ${pct}%`,
    detail: parts.join(' · '),
    progress: pct,
    say: 'Transcribing. The text appears below as it is written.',
  });
}

function onPartial(job, m) {
  renderLive(Array.isArray(m.segments) ? m.segments : []);
  updateProgress(job, m.processed);
}

function onWindow(job, m) {
  const t = state.transcript;
  const segs = Array.isArray(m.segments) ? m.segments : [];
  els.live.replaceChildren();
  if (segs.length && t) {
    const from = t.segments.length;
    t.segments.push(...segs);
    appendRows(segs, from);
    setPlaceholder('none');
    saveSoon(1500);
    scheduleSearch();
  }
  updateProgress(job, m.processed);
  updateTools();
}

function onDone(job, m) {
  const t = state.transcript;
  state.busy = false;
  els.live.replaceChildren();
  hideStatus();
  if (t) {
    t.complete = true;
    t.elapsedMs = Math.round(m.elapsedMs || 0);
    if (m.language && !t.language) t.language = m.language;
    if (t.segments.length) {
      saveTranscript();
      setPlaceholder('none');
    } else {
      setPlaceholder('nothing'); // nothing to save; the previous saved transcript stays
    }
  }
  renderMeta();
  updateTools();
  refreshCacheState();
  const secs = Math.max(1, Math.round((m.elapsedMs || 0) / 1000));
  const lines = t?.segments.length || 0;
  const msg = lines
    ? `Done: ${formatDurationWords(t.duration)} of audio in ${formatDurationWords(secs)}.`
    : 'Done, but no speech was found.';
  toast(msg, 4200);
  announce(`${msg} ${lines} ${lines === 1 ? 'line' : 'lines'}.`);
}

function onEngineError(m) {
  const job = state.job;
  if (!job || job.failed || job.cancelled || !state.busy) return;
  if (m.id !== undefined && m.id !== job.id) return;
  const message = String(m.message || 'Unknown error');
  console.error(TAG, `engine error during "${m.stage}" in ${job.mode} mode:`, message);

  const gpuProblem = job.mode === 'webgpu' && m.stage !== 'init' && !isNetworkError(message);
  if (gpuProblem && !job.fellBack) {
    // ONNX Runtime's WebGPU failure poisons the worker's runtime: start over in a fresh worker on wasm.
    console.warn(TAG, 'falling back to Compatibility mode (wasm) and retrying once');
    job.fellBack = true;
    killWorker();
    setMode('wasm', 'fallback');
    state.busy = false;
    showNotice("Your GPU couldn't run the speech model, so Earshot switched to Compatibility mode (CPU). Same results, just slower; Tiny is the quickest model in this mode.");
    runJob(job);
    return;
  }
  failJob(job, describeEngineError(m, job));
}

function failJob(job, info) {
  job.failed = true;
  state.busy = false;
  killWorker();
  els.live.replaceChildren();
  const t = state.transcript;
  if (t && t.segments.length) {
    t.complete = false;
    t.stoppedAt = job.processed || null;
    saveTranscript();
    setPlaceholder('none');
  } else {
    setPlaceholder('failed');
  }
  showError(info);
  renderMeta();
  updateTools();
}

function cancelJob() {
  const job = state.job;
  if (!job || !state.busy) return;
  job.cancelled = true;
  state.busy = false;
  killWorker(); // stops the model mid-step; a fresh worker loads it from cache next time
  els.live.replaceChildren();
  hideStatus();
  const t = state.transcript;
  if (t && t.segments.length && t.duration) {
    t.complete = false;
    t.stoppedAt = job.processed || t.segments.at(-1).end;
    saveTranscript();
    renderMeta();
    showNotice(`Stopped at ${formatClock(t.stoppedAt)} of ${formatClock(t.duration)}. The part transcribed so far is kept below.`, 'info');
    updateTools();
    toast('Transcription stopped.');
  } else {
    releaseMedia();
    showView('start');
    toast(job.mode && !job.tStart && job.modelCached === false
      ? 'Cancelled. The model download stopped; it starts again next time.'
      : 'Cancelled.');
  }
}

function describeLocalError(err, job) {
  const kind = err?.kind;
  if (kind === 'fetch') {
    return { title: "Couldn't fetch the sample", text: 'Check your internet connection and try again. The sample is downloaded from huggingface.co.', retry: true };
  }
  if (kind === 'empty') {
    return { title: 'No audio found', text: `"${job.name}" doesn't seem to contain any sound. Try another file.`, retry: false };
  }
  if (kind === 'unsupported') {
    return { title: "This browser can't decode audio", text: 'Earshot needs the Web Audio API. Try a recent version of Chrome, Edge, Firefox or Safari.', retry: false };
  }
  if (err instanceof RangeError || /memory|allocation|array buffer/i.test(err?.message || '')) {
    return { title: 'This file is too big for your browser', text: 'Your browser ran out of memory while reading it. Try a shorter file, or extract just the audio (for example as MP3) and try again.', retry: false };
  }
  return {
    title: "Couldn't read this file",
    text: `Your browser can't decode the audio in "${job.name}". MP3, WAV, M4A and MP4 work almost everywhere; for other formats, try converting to one of those first.`,
    retry: false,
  };
}

function describeEngineError(m, job) {
  const message = String(m.message || 'Unknown error');
  if (m.stage === 'init') {
    return {
      title: "The speech engine didn't load",
      text: 'Earshot downloads its engine (Transformers.js) from cdn.jsdelivr.net. Check your connection and any content blockers, then try again.',
      retry: true,
    };
  }
  if (isNetworkError(message)) {
    return {
      title: "Couldn't download the speech model",
      text: "Check your internet connection and try again. The model comes from huggingface.co; once it's downloaded it's saved for offline use.",
      retry: true,
    };
  }
  if (job.mode === 'wasm' && job.fellBack) {
    return {
      title: 'Transcription failed',
      text: `Neither your GPU nor the CPU engine could run the model (${message}). Try the Tiny model, or a recent Chrome or Edge.`,
      retry: true,
    };
  }
  return {
    title: 'Transcription failed',
    text: `Something went wrong while transcribing: ${message}. Try again, or pick a smaller model.`,
    retry: true,
  };
}

// ---------------------------------------------------------------------------
// Transcript rendering
// ---------------------------------------------------------------------------
const EDIT_MODE = (() => {
  try {
    const el = document.createElement('div');
    el.contentEditable = 'plaintext-only';
    return el.contentEditable === 'plaintext-only' ? 'plaintext-only' : 'true';
  } catch {
    return 'true';
  }
})();

function makeRow(seg, index, { live = false } = {}) {
  const li = document.createElement('li');
  li.className = 'seg';
  if (!live) li.dataset.index = String(index);
  const ts = document.createElement('button');
  ts.type = 'button';
  ts.className = 'ts';
  ts.dataset.time = String(seg.start);
  ts.textContent = formatClock(seg.start);
  ts.setAttribute('aria-label', `Play from ${formatDurationWords(seg.start)}`);
  const p = document.createElement('p');
  p.className = 'seg-text';
  p.textContent = seg.text;
  if (live) {
    ts.tabIndex = -1;
    if (seg.open) li.classList.add('is-open');
  } else {
    p.dataset.index = String(index);
    p.contentEditable = EDIT_MODE;
    p.spellcheck = true;
    p.setAttribute('role', 'textbox');
    p.setAttribute('aria-label', `Text at ${formatClock(seg.start)}`);
  }
  li.append(ts, p);
  return li;
}

function renderTranscript() {
  const segs = state.transcript?.segments || [];
  els.transcript.replaceChildren(...segs.map((s, i) => makeRow(s, i)));
  state.activeIndex = -1;
  setPlaceholder(segs.length ? 'none' : 'nothing');
  scheduleSearch();
}

function appendRows(segs, from) {
  const nearBottom = isNearBottom();
  const frag = document.createDocumentFragment();
  segs.forEach((s, k) => frag.append(makeRow(s, from + k)));
  els.transcript.append(frag);
  if (nearBottom) keepLiveInView();
}

function renderLive(segs) {
  const nearBottom = isNearBottom();
  els.live.replaceChildren(...segs.map((s) => makeRow(s, -1, { live: true })));
  if (segs.length) setPlaceholder('none');
  if (nearBottom) keepLiveInView();
}

function isNearBottom() {
  const rect = (els.live.lastElementChild || els.transcript.lastElementChild || els.placeholder).getBoundingClientRect();
  return rect.top < window.innerHeight + 80;
}

function keepLiveInView() {
  if (document.activeElement?.classList?.contains('seg-text')) return; // don't yank someone mid-edit
  const target = els.live.lastElementChild || els.transcript.lastElementChild;
  if (!target) return;
  const rect = target.getBoundingClientRect();
  if (rect.bottom > window.innerHeight - 24) {
    target.scrollIntoView({ block: 'end', behavior: 'auto' }); // frequent small jumps; smooth would stutter
  }
}

function setPlaceholder(kind) {
  const ph = els.placeholder;
  if (kind === 'none') {
    ph.hidden = true;
    return;
  }
  ph.hidden = false;
  ph.classList.toggle('is-empty', kind !== 'working');
  if (kind === 'working') {
    els.placeholderTitle.textContent = "Your transcript will appear here as it's written.";
    els.placeholderText.textContent = 'Long recordings are handled in 30-second pieces, so you can start reading before it finishes.';
  } else if (kind === 'nothing') {
    els.placeholderTitle.textContent = 'No speech found';
    els.placeholderText.textContent = "Whisper didn't hear any words in this audio. If there is speech, try the Small model or choose the language yourself.";
  } else if (kind === 'failed') {
    els.placeholderTitle.textContent = 'No transcript yet';
    els.placeholderText.textContent = 'Nothing was transcribed before the problem above.';
  }
}

function renderMeta() {
  const t = state.transcript;
  const chips = [];
  if (t) {
    if (t.duration) chips.push({ text: formatClock(t.duration), label: `Length ${formatDurationWords(t.duration)}` });
    if (t.language) {
      const name = languageName(t.language);
      if (t.languageSource === 'detected') chips.push({ text: `${name} (detected)`, cls: 'is-accent' });
      else if (t.languageSource === 'assumed') chips.push({ text: `${name} (assumed)`, cls: 'is-warn' });
      else chips.push({ text: name });
    } else if (state.busy) {
      chips.push({ text: 'Language: detecting' });
    }
    if (t.task === 'translate') chips.push({ text: 'Translated to English', cls: 'is-accent' });
    if (t.model) chips.push({ text: `${getModel(t.model).label} model` });
    if (t.complete === false && !state.busy) chips.push({ text: t.stoppedAt ? `Stopped at ${formatClock(t.stoppedAt)}` : 'Incomplete', cls: 'is-warn' });
  }
  els.resultMeta.replaceChildren(...chips.map((c) => {
    const li = document.createElement('li');
    li.textContent = c.text;
    if (c.cls) li.className = c.cls;
    if (c.label) li.setAttribute('aria-label', c.label);
    return li;
  }));
}

function openSavedSession({ restored = false } = {}) {
  const t = state.transcript;
  if (!t) return;
  showView('session');
  hideStatus();
  els.errorCard.hidden = true;
  els.resultName.textContent = t.name;
  renderMeta();
  renderTranscript();
  if (!state.media) renderPlayerEmpty();
  if (restored) {
    const when = t.createdAt ? new Date(t.createdAt).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) : '';
    let text = `Restored your last transcript${when ? ` from ${when}` : ''}. The audio isn't stored in the browser, so open the file again to play along.`;
    if (t.complete === false) text += ` It's incomplete: transcription stopped${t.stoppedAt ? ` at ${formatClock(t.stoppedAt)}` : ''}.`;
    showNotice(text, 'info');
  } else {
    hideNotice();
  }
  updateTools();
}

// ---------------------------------------------------------------------------
// Editing
// ---------------------------------------------------------------------------
function bindTranscriptEditing() {
  const onClick = (e) => {
    const btn = e.target.closest('.ts');
    if (!btn) return;
    seekTo(Number(btn.dataset.time));
  };
  els.transcript.addEventListener('click', onClick);
  els.live.addEventListener('click', onClick);

  els.transcript.addEventListener('focusin', (e) => {
    const p = e.target.closest?.('.seg-text');
    if (p) p.dataset.before = p.textContent;
  });

  els.transcript.addEventListener('input', (e) => {
    const p = e.target.closest?.('.seg-text');
    if (!p) return;
    const seg = state.transcript?.segments[Number(p.dataset.index)];
    if (!seg) return;
    seg.text = p.textContent;
    state.transcript.edited = true;
    p.parentElement.classList.add('is-edited');
    saveSoon();
    scheduleSearch(300);
    updateTools();
  });

  els.transcript.addEventListener('focusout', (e) => {
    const p = e.target.closest?.('.seg-text');
    if (!p) return;
    const seg = state.transcript?.segments[Number(p.dataset.index)];
    if (!seg) return;
    const clean = cleanText(p.textContent);
    if (clean !== p.textContent) p.textContent = clean;
    if (seg.text !== clean) seg.text = clean;
    saveSoon(150);
    scheduleSearch(50);
  });

  els.transcript.addEventListener('keydown', (e) => {
    const p = e.target.closest?.('.seg-text');
    if (!p) return;
    if (e.key === 'Enter') {
      e.preventDefault();
      const next = p.closest('.seg').nextElementSibling?.querySelector('.seg-text');
      if (next) {
        next.focus();
        placeCaretAtEnd(next);
      } else {
        p.blur();
      }
    } else if (e.key === 'Escape') {
      e.preventDefault();
      if (p.dataset.before !== undefined && p.textContent !== p.dataset.before) {
        p.textContent = p.dataset.before;
        p.dispatchEvent(new Event('input', { bubbles: true }));
      }
      p.blur();
    }
  });

  // Keep pasted text plain and on one line.
  els.transcript.addEventListener('paste', (e) => {
    const p = e.target.closest?.('.seg-text');
    if (!p || !e.clipboardData) return;
    const text = e.clipboardData.getData('text/plain').replace(/\s+/g, ' ');
    e.preventDefault();
    if (!document.execCommand?.('insertText', false, text)) {
      const sel = window.getSelection();
      if (sel && sel.rangeCount) {
        const range = sel.getRangeAt(0);
        range.deleteContents();
        range.insertNode(document.createTextNode(text));
        range.collapse(false);
        p.dispatchEvent(new Event('input', { bubbles: true }));
      }
    }
  });
}

function placeCaretAtEnd(el) {
  try {
    const range = document.createRange();
    range.selectNodeContents(el);
    range.collapse(false);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
  } catch { /* ignore */ }
}

// ---------------------------------------------------------------------------
// Media player
// ---------------------------------------------------------------------------
function attachMedia(source, kind, name) {
  if (state.media && state.media.source === source) return;
  releaseMedia();
  const url = URL.createObjectURL(source);
  state.media = { url, source, kind, name, el: null };
  mountMedia(kind);
  updateTools();
}

function mountMedia(kind) {
  const media = state.media;
  if (!media) return;
  const el = document.createElement(kind === 'video' ? 'video' : 'audio');
  el.controls = true;
  el.preload = 'metadata';
  el.src = media.url;
  el.setAttribute('aria-label', kind === 'video' ? `Video: ${media.name}` : `Audio: ${media.name}`);
  if (kind === 'video') {
    el.playsInline = true;
    el.addEventListener('loadedmetadata', () => {
      if (!el.videoWidth && state.media === media) {
        media.kind = 'audio'; // audio-only file in a video container (e.g. .webm, .mp4)
        mountMedia('audio');
      }
    }, { once: true });
  }
  el.addEventListener('timeupdate', onTimeUpdate);
  el.addEventListener('seeked', onTimeUpdate);
  el.addEventListener('error', () => {
    if (state.media !== media) return;
    els.playerNote.textContent = "This browser can't play this file back, but the transcript isn't affected.";
    els.playerNote.hidden = false;
  });
  media.el = el;
  els.player.classList.toggle('is-video', kind === 'video');
  els.playerNote.hidden = true;
  els.player.replaceChildren(el);
}

function releaseMedia() {
  const media = state.media;
  if (!media) return;
  try {
    media.el?.pause();
    media.el?.removeAttribute('src');
    media.el?.load();
  } catch { /* ignore */ }
  URL.revokeObjectURL(media.url);
  state.media = null;
  els.player.replaceChildren();
  els.playerNote.hidden = true;
}

function renderPlayerEmpty() {
  releaseMedia();
  els.player.classList.remove('is-video');
  const box = document.createElement('div');
  box.className = 'player-empty';
  box.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M9 18V6l10-2v12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><circle cx="6.5" cy="18" r="2.5" fill="none" stroke="currentColor" stroke-width="1.8"/><circle cx="16.5" cy="16" r="2.5" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>';
  const text = document.createElement('span');
  text.textContent = "The audio isn't loaded. Open the same file to play along and use the timestamps.";
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'btn btn-secondary btn-sm';
  btn.textContent = 'Open the file';
  btn.addEventListener('click', () => els.attachInput.click());
  box.append(text, btn);
  els.player.replaceChildren(box);
  updateTools();
}

function seekTo(seconds) {
  const el = state.media?.el;
  if (!el) {
    toast('Open the audio file to play along.');
    els.player.querySelector('button')?.focus();
    return;
  }
  try {
    el.currentTime = Math.max(0, seconds);
    const p = el.play();
    if (p && p.catch) p.catch(() => { /* autoplay rules; the user can press play */ });
  } catch (err) {
    console.warn(TAG, 'seek failed', err);
  }
}

function onTimeUpdate() {
  const el = state.media?.el;
  const segs = state.transcript?.segments;
  if (!el || !segs) return;
  const i = findActiveIndex(segs, el.currentTime);
  if (i === state.activeIndex) return;
  const prev = els.transcript.children[state.activeIndex];
  if (prev) {
    prev.classList.remove('is-active');
    prev.removeAttribute('aria-current');
  }
  state.activeIndex = i;
  const row = els.transcript.children[i];
  if (!row) return;
  row.classList.add('is-active');
  row.setAttribute('aria-current', 'true');
  const editing = document.activeElement?.classList?.contains('seg-text');
  if (!el.paused && !editing) {
    const rect = row.getBoundingClientRect();
    if (rect.top < 90 || rect.bottom > window.innerHeight - 20) {
      row.scrollIntoView({ block: 'center', behavior: REDUCED_MOTION ? 'auto' : 'smooth' });
    }
  }
}

// ---------------------------------------------------------------------------
// Search (CSS Custom Highlight API, so the editable text is never rewritten)
// ---------------------------------------------------------------------------
const CAN_HIGHLIGHT = typeof CSS !== 'undefined' && 'highlights' in CSS && typeof Highlight === 'function';
let searchTimer = 0;

function scheduleSearch(delay = 120) {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => runSearch(false), delay);
}

function clearSearch() {
  els.searchInput.value = '';
  runSearch(false);
}

function rangeFor(root, start, end) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let pos = 0;
  let startNode = null;
  let startOffset = 0;
  let node;
  while ((node = walker.nextNode())) {
    const len = node.nodeValue.length;
    if (!startNode && start < pos + len) {
      startNode = node;
      startOffset = start - pos;
    }
    if (startNode && end <= pos + len) {
      const range = document.createRange();
      range.setStart(startNode, startOffset);
      range.setEnd(node, end - pos);
      return range;
    }
    pos += len;
  }
  return null;
}

function runSearch(jump) {
  const query = els.searchInput.value.trim();
  const s = state.search;
  const keepIndex = query === s.query ? s.current : 0;
  s.query = query;
  s.matches = [];
  els.transcript.querySelectorAll('.has-match, .is-current-match').forEach((r) => r.classList.remove('has-match', 'is-current-match'));
  if (CAN_HIGHLIGHT) {
    CSS.highlights.delete('earshot-search');
    CSS.highlights.delete('earshot-current');
  }
  if (query) {
    for (const p of els.transcript.querySelectorAll('.seg-text')) {
      const found = findMatches(p.textContent, query);
      if (!found.length) continue;
      p.parentElement.classList.add('has-match');
      for (const [a, b] of found) {
        const range = rangeFor(p, a, b);
        if (range) s.matches.push({ range, row: p.parentElement });
      }
    }
  }
  if (CAN_HIGHLIGHT && s.matches.length) {
    CSS.highlights.set('earshot-search', new Highlight(...s.matches.map((m) => m.range)));
  }
  s.current = s.matches.length ? Math.min(Math.max(0, keepIndex), s.matches.length - 1) : -1;
  focusMatch(jump);
}

function focusMatch(scroll) {
  const s = state.search;
  els.transcript.querySelectorAll('.is-current-match').forEach((r) => r.classList.remove('is-current-match'));
  if (CAN_HIGHLIGHT) CSS.highlights.delete('earshot-current');
  const m = s.matches[s.current];
  if (m) {
    if (CAN_HIGHLIGHT) CSS.highlights.set('earshot-current', new Highlight(m.range));
    else m.row.classList.add('is-current-match');
    if (scroll) m.row.scrollIntoView({ block: 'center', behavior: REDUCED_MOTION ? 'auto' : 'smooth' });
  }
  const n = s.matches.length;
  els.searchCount.textContent = s.query ? (n ? `${s.current + 1} of ${n}` : 'No matches') : '';
  els.searchPrev.disabled = n < 2;
  els.searchNext.disabled = n < 2;
}

function stepMatch(delta) {
  const s = state.search;
  if (!s.matches.length) return;
  s.current = (s.current + delta + s.matches.length) % s.matches.length;
  focusMatch(true);
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------
function exportAs(format) {
  const t = state.transcript;
  if (!t || !t.segments.length) return;
  const segs = t.segments;
  const base = safeBaseName(t.name);
  const files = {
    txt: [toTXT(segs), 'text/plain'],
    srt: [toSRT(segs), 'application/x-subrip'],
    vtt: [toVTT(segs), 'text/vtt'],
    json: [toJSON(t, segs), 'application/json'],
  };
  const [content, type] = files[format] || files.txt;
  const blob = new Blob([content], { type: `${type};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${base}.${format}`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
  toast(`Downloaded ${a.download}`);
}

async function copyText() {
  const t = state.transcript;
  if (!t) return;
  const text = toTXT(t.segments);
  let ok = false;
  try {
    await navigator.clipboard.writeText(text);
    ok = true;
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.append(ta);
    ta.select();
    try { ok = document.execCommand('copy'); } catch { ok = false; }
    ta.remove();
  }
  toast(ok ? 'Copied the transcript to the clipboard.' : "Couldn't copy. Try downloading TXT instead.");
}

// ---------------------------------------------------------------------------
// Files, sample, drag and drop
// ---------------------------------------------------------------------------
function handleFile(file) {
  if (!file) return;
  if (state.busy) {
    toast('Already transcribing. Cancel it first to start another file.');
    return;
  }
  if (!isMediaFile(file.name, file.type)) {
    showView('start');
    showStartError(`"${file.name}" doesn't look like an audio or video file. Try MP3, WAV, M4A, OGG, WebM, MP4 or MOV.`);
    return;
  }
  if (file.size === 0) {
    showView('start');
    showStartError(`"${file.name}" is empty.`);
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    showView('start');
    showStartError(`"${file.name}" is ${formatBytes(file.size)}, which is more than a browser can safely load. Extract just the audio (for example as MP3) and try that.`);
    return;
  }
  showStartError('');
  startJob({ source: file, name: file.name, kind: mediaKind(file.name, file.type), origin: 'file', size: file.size });
}

function trySample() {
  startJob({ url: SAMPLE_URL, name: 'JFK inaugural address (sample)', kind: 'audio', origin: 'sample', size: 0 });
}

function bindDragAndDrop() {
  let depth = 0;
  const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes('Files');
  const canDrop = () => !state.busy && state.view !== 'recording';
  window.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth += 1;
    if (canDrop()) {
      els.dropOverlay.hidden = false;
      document.body.classList.add('is-dragging');
    }
  });
  window.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = canDrop() ? 'copy' : 'none';
  });
  window.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) {
      els.dropOverlay.hidden = true;
      document.body.classList.remove('is-dragging');
    }
  });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    els.dropOverlay.hidden = true;
    document.body.classList.remove('is-dragging');
    if (state.view === 'recording') return;
    if (state.busy) {
      toast('Already transcribing. Cancel it first to start another file.');
      return;
    }
    handleFile(e.dataTransfer.files?.[0]);
  });
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------
const rec = { token: 0, stream: null, recorder: null, chunks: [], ctx: null, analyser: null, raf: 0, t0: 0, levels: [], lastPush: 0, lastSecond: -1 };

function pickRecorderMime() {
  if (typeof MediaRecorder === 'undefined' || !MediaRecorder.isTypeSupported) return '';
  const types = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus', 'audio/ogg'];
  return types.find((t) => MediaRecorder.isTypeSupported(t)) || '';
}

function setRecState(kind, message = '') {
  els.recorderCard.dataset.state = kind;
  if (kind === 'waiting') {
    els.recTitle.textContent = 'Allow the microphone';
    els.recHint.textContent = 'Your browser will ask for permission. The recording stays on this device.';
    els.recStop.hidden = true;
    els.recDiscard.textContent = 'Cancel';
  } else if (kind === 'recording') {
    els.recTitle.textContent = 'Recording';
    els.recHint.textContent = 'Speak normally. Stop when you are done and Earshot transcribes it right here.';
    els.recStop.hidden = false;
    els.recStopLabel.textContent = 'Stop and transcribe';
    els.recDiscard.textContent = 'Discard';
  } else if (kind === 'error') {
    els.recTitle.textContent = 'Microphone unavailable';
    els.recHint.textContent = message;
    els.recStop.hidden = false;
    els.recStopLabel.textContent = 'Try again';
    els.recDiscard.textContent = 'Back';
  }
}

async function startRecording() {
  if (state.busy) return;
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
    showStartError("This browser can't record audio. Try a recent Chrome, Edge, Firefox or Safari, or record with another app and drop the file here.");
    return;
  }
  showView('recording');
  setRecState('waiting');
  els.recDiscard.focus();
  const token = ++rec.token;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (err) {
    if (token !== rec.token) return;
    console.warn(TAG, 'microphone error', err);
    const name = err?.name || '';
    const msg = name === 'NotAllowedError' || name === 'SecurityError'
      ? "Earshot isn't allowed to use the microphone. Allow it in your browser's site settings (next to the address bar), then try again."
      : name === 'NotFoundError' || name === 'OverconstrainedError'
        ? 'No microphone was found. Connect one and try again.'
        : name === 'NotReadableError'
          ? 'The microphone is busy in another app. Close that app and try again.'
          : "The microphone couldn't be started. Try again, or record with another app and drop the file here.";
    setRecState('error', msg);
    return;
  }
  if (token !== rec.token || state.view !== 'recording') {
    stream.getTracks().forEach((t) => t.stop()); // cancelled while the permission prompt was open
    return;
  }
  rec.stream = stream;
  const mime = pickRecorderMime();
  try {
    rec.recorder = new MediaRecorder(rec.stream, mime ? { mimeType: mime } : undefined);
  } catch {
    rec.recorder = new MediaRecorder(rec.stream);
  }
  rec.chunks = [];
  rec.recorder.addEventListener('dataavailable', (e) => {
    if (e.data && e.data.size) rec.chunks.push(e.data);
  });
  rec.stream.getAudioTracks().forEach((track) => track.addEventListener('ended', () => {
    if (state.view === 'recording' && rec.recorder?.state === 'recording') stopRecording(true);
  }));
  rec.recorder.start(1000);
  rec.t0 = performance.now();
  rec.levels = [];
  rec.lastSecond = -1;
  setupMeter();
  setRecState('recording');
  els.recStop.focus();
  announce('Recording started.');
}

function setupMeter() {
  const AC = window.AudioContext || window.webkitAudioContext;
  try {
    rec.ctx = new AC();
    const src = rec.ctx.createMediaStreamSource(rec.stream);
    rec.analyser = rec.ctx.createAnalyser();
    rec.analyser.fftSize = 1024;
    src.connect(rec.analyser);
    rec.ctx.resume?.();
  } catch (err) {
    console.warn(TAG, 'level meter unavailable', err);
    rec.analyser = null;
  }
  const buf = new Uint8Array(1024);
  const canvas = els.recWave;
  const g = canvas.getContext('2d');
  const color = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#0fa3a3';
  const quiet = getComputedStyle(document.documentElement).getPropertyValue('--border-strong').trim() || '#c7d2d1';

  const frame = (now) => {
    const elapsed = (now - rec.t0) / 1000;
    const sec = Math.floor(elapsed);
    if (sec !== rec.lastSecond) {
      rec.lastSecond = sec;
      els.recTime.textContent = formatClock(sec);
    }
    let level = 0;
    if (rec.analyser) {
      rec.analyser.getByteTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) {
        const v = (buf[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / buf.length);
      const db = 20 * Math.log10(rms || 1e-6);
      level = Math.max(0, Math.min(1, (db + 55) / 50));
    }
    if (now - rec.lastPush > 50) {
      rec.levels.push(level);
      rec.lastPush = now;
    }
    // Draw scrolling level bars.
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const step = 6;
    const count = Math.floor(w / step);
    if (rec.levels.length > count) rec.levels.splice(0, rec.levels.length - count);
    const offset = w - rec.levels.length * step;
    for (let i = 0; i < count; i++) {
      const idx = i - (count - rec.levels.length);
      const v = idx >= 0 ? rec.levels[idx] : 0;
      const barH = Math.max(3, v * (h - 16));
      g.fillStyle = idx >= 0 && v > 0.02 ? color : quiet;
      const x = idx >= 0 ? offset + idx * step : i * step;
      g.beginPath();
      if (g.roundRect) g.roundRect(x + 1, (h - barH) / 2, step - 2.5, barH, 2);
      else g.rect(x + 1, (h - barH) / 2, step - 2.5, barH);
      g.fill();
    }
    rec.raf = requestAnimationFrame(frame);
  };
  rec.raf = requestAnimationFrame(frame);
}

function teardownRecording() {
  rec.token += 1; // invalidates a pending permission prompt
  cancelAnimationFrame(rec.raf);
  rec.raf = 0;
  try { rec.stream?.getTracks().forEach((t) => t.stop()); } catch { /* ignore */ }
  try { rec.ctx?.close(); } catch { /* ignore */ }
  rec.stream = null;
  rec.recorder = null;
  rec.ctx = null;
  rec.analyser = null;
}

function stopRecording(transcribe) {
  const r = rec.recorder;
  const durationSec = rec.t0 ? (performance.now() - rec.t0) / 1000 : 0;
  const finish = () => {
    const type = (r && r.mimeType) || pickRecorderMime() || 'audio/webm';
    const blob = new Blob(rec.chunks, { type });
    rec.chunks = [];
    teardownRecording();
    if (!transcribe) {
      showView('start');
      announce('Recording discarded.');
      return;
    }
    if (blob.size < 500 || durationSec < 0.5) {
      showView('start');
      showStartError('That recording was too short to transcribe. Try again and speak for a moment.');
      return;
    }
    const stamp = new Date().toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
    startJob({ source: blob, name: `Recording, ${stamp}`, kind: 'audio', origin: 'recording', size: blob.size });
  };
  if (r && r.state !== 'inactive') {
    r.addEventListener('stop', finish, { once: true });
    try { r.stop(); } catch { finish(); }
  } else {
    finish();
  }
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------
function bindEvents() {
  els.chooseBtn.addEventListener('click', () => els.fileInput.click());
  els.fileInput.addEventListener('change', () => {
    const file = els.fileInput.files?.[0];
    els.fileInput.value = '';
    handleFile(file);
  });
  els.sampleBtn.addEventListener('click', trySample);
  els.recordBtn.addEventListener('click', startRecording);

  els.recStop.addEventListener('click', () => {
    if (els.recorderCard.dataset.state === 'error') startRecording();
    else stopRecording(true);
  });
  els.recDiscard.addEventListener('click', () => {
    if (rec.recorder || rec.stream) stopRecording(false);
    else {
      teardownRecording();
      showView('start');
    }
  });

  els.cancelBtn.addEventListener('click', cancelJob);
  els.retryBtn.addEventListener('click', () => {
    const job = state.job;
    if (!job || state.busy) return;
    if (!job.source && !job.url) {
      showView('start');
      return;
    }
    job.opts = { ...state.prefs }; // pick up a model or language changed after the error
    if (state.mode === 'webgpu') job.fellBack = false; // GPU still allowed one fallback
    runJob(job);
  });
  els.startOverBtn.addEventListener('click', () => {
    if (state.busy) return;
    els.errorCard.hidden = true;
    showView('start');
    els.chooseBtn.focus();
  });
  els.noticeClose.addEventListener('click', hideNotice);

  els.newBtn.addEventListener('click', () => {
    if (state.busy) return;
    hideNotice();
    showView('start');
    els.chooseBtn.focus();
  });
  els.lastOpen.addEventListener('click', () => {
    openSavedSession();
    els.resultName.focus?.();
  });
  armConfirm(els.lastClear, 'Click again to clear', clearTranscript);
  armConfirm(els.clearBtn, 'Click again to clear', clearTranscript);

  els.rerunBtn.addEventListener('click', () => {
    const media = state.media;
    if (state.busy || !media?.source) return;
    const t = state.transcript;
    if (t?.edited && !window.confirm('Transcribing again replaces the current transcript, including your edits. Continue?')) return;
    els.rerun.open = false;
    startJob({ source: media.source, name: t?.name || media.name, kind: media.kind, origin: t?.origin || 'file', size: media.source.size });
  });

  els.attachInput.addEventListener('change', () => {
    const file = els.attachInput.files?.[0];
    els.attachInput.value = '';
    if (!file) return;
    if (!isMediaFile(file.name, file.type)) {
      toast("That doesn't look like an audio or video file.");
      return;
    }
    attachMedia(file, mediaKind(file.name, file.type), file.name);
    hideNotice();
    toast('Audio loaded. Click any time to play from there.');
  });

  els.searchInput.addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => runSearch(true), 150); // find as you type: jump to the first match
  });
  els.searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      clearTimeout(searchTimer);
      if (els.searchInput.value.trim() !== state.search.query) runSearch(true);
      else stepMatch(e.shiftKey ? -1 : 1);
    } else if (e.key === 'Escape' && els.searchInput.value) {
      e.preventDefault();
      clearSearch();
    }
  });
  els.searchPrev.addEventListener('click', () => stepMatch(-1));
  els.searchNext.addEventListener('click', () => stepMatch(1));

  els.copyBtn.addEventListener('click', copyText);
  els.session.querySelectorAll('[data-export]').forEach((b) => b.addEventListener('click', () => exportAs(b.dataset.export)));

  els.modeBadge.addEventListener('click', () => {
    const help = state.mode === 'webgpu' ? MODE_HELP.webgpu : (MODE_HELP[state.modeReason] || MODE_HELP.unsupported);
    toast(state.mode ? help : 'Checking whether your browser can use the GPU.', 6000);
  });

  // "/" jumps to search when a transcript is open and nobody is typing.
  document.addEventListener('keydown', (e) => {
    if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey) return;
    const a = document.activeElement;
    if (a && (a.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName))) return;
    if (state.view !== 'session' || els.searchInput.disabled) return;
    e.preventDefault();
    els.searchInput.focus();
  });

  window.addEventListener('beforeunload', (e) => {
    if (state.busy || state.view === 'recording') {
      e.preventDefault();
      e.returnValue = '';
    }
    saveTranscript();
  });

  bindOptions();
  bindTranscriptEditing();
  bindDragAndDrop();
}

function clearTranscript() {
  if (state.busy) return;
  storageRemove(STORE_KEY);
  state.transcript = null;
  releaseMedia();
  els.transcript.replaceChildren();
  els.live.replaceChildren();
  clearSearch();
  hideNotice();
  showView('start');
  toast('Transcript cleared from this browser.');
  els.chooseBtn.focus();
}

function checkSupport() {
  const missing = [];
  if (typeof Worker === 'undefined') missing.push('Web Workers');
  if (typeof WebAssembly === 'undefined') missing.push('WebAssembly');
  if (!(window.AudioContext || window.webkitAudioContext)) missing.push('Web Audio');
  if (!missing.length) return true;
  showStartError(`This browser is missing ${missing.join(', ')}, which Earshot needs. Try a recent Chrome, Edge, Firefox or Safari.`);
  [els.chooseBtn, els.recordBtn, els.sampleBtn].forEach((b) => { b.disabled = true; });
  return false;
}

function boot() {
  buildLanguageOptions();
  applyPrefsToUI();
  bindEvents();
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
    els.recordBtn.title = "This browser can't record audio";
  }

  const saved = loadSavedTranscript();
  if (saved) {
    state.transcript = saved;
    openSavedSession({ restored: true });
  } else {
    showView('start');
  }
  checkSupport();

  state.modeReady = detectMode().then(({ mode, reason }) => setMode(mode, reason));
  console.info(TAG, 'ready. Models run locally with transformers.js 4.3.2; add ?mode=cpu to force the CPU path.');
}

boot();
