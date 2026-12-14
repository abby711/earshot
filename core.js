// Earshot core: pure, DOM-free helpers shared by app.js and worker.js.
// Everything here runs in Node too, so it is unit-tested outside the browser.

export const SAMPLE_RATE = 16000;
export const APP_URL = 'https://abby711.github.io/earshot/';
export const SAMPLE_URL = 'https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav';
export const HF_HOST = 'https://huggingface.co';
export const MODEL_CACHE_NAME = 'transformers-cache'; // transformers.js env.cacheKey default

// ---------------------------------------------------------------------------
// Models
// Sizes are the real file sizes on the Hugging Face Hub (encoder + merged
// decoder + tokenizer/config files), in MB (10^6 bytes), checked Dec 2026.
//   GPU: encoder fp32 + decoder_model_merged q4   (verified combo for Base)
//   CPU: encoder q8   + decoder_model_merged q8   ("_quantized" files)
// ---------------------------------------------------------------------------
export const MODELS = {
  tiny: {
    key: 'tiny',
    label: 'Tiny',
    repo: 'onnx-community/whisper-tiny',
    blurb: 'Fastest',
    mb: { webgpu: 122, wasm: 44 },
  },
  base: {
    key: 'base',
    label: 'Base',
    repo: 'onnx-community/whisper-base',
    blurb: 'Balanced',
    mb: { webgpu: 209, wasm: 80 },
  },
  small: {
    key: 'small',
    label: 'Small',
    repo: 'onnx-community/whisper-small',
    blurb: 'Most accurate',
    mb: { webgpu: 589, wasm: 252 },
  },
};
export const DEFAULT_MODEL = 'base';

export function getModel(key) {
  return MODELS[key] || MODELS[DEFAULT_MODEL];
}

/** Options for transformers.js `pipeline()` for a model and a device mode ('webgpu' | 'wasm'). */
export function loadOptions(modelKey, mode) {
  const model = getModel(modelKey);
  if (mode === 'webgpu') {
    return {
      repo: model.repo,
      device: 'webgpu',
      dtype: { encoder_model: 'fp32', decoder_model_merged: 'q4' },
    };
  }
  return { repo: model.repo, device: 'wasm', dtype: 'q8' };
}

/** The two big ONNX files a model needs in a mode (used to check the browser cache). */
export function modelFiles(mode) {
  return mode === 'webgpu'
    ? ['onnx/encoder_model.onnx', 'onnx/decoder_model_merged_q4.onnx']
    : ['onnx/encoder_model_quantized.onnx', 'onnx/decoder_model_merged_quantized.onnx'];
}

/** Cache keys transformers.js uses for those files (its Cache API key is the remote URL). */
export function modelFileUrls(modelKey, mode) {
  const { repo } = getModel(modelKey);
  return modelFiles(mode).map((file) => `${HF_HOST}/${repo}/resolve/main/${file}`);
}

/** "about 210 MB" style size: nearest 5 MB under 100 MB, nearest 10 MB above, GB from 1000 MB. */
export function approxSize(mb) {
  const n = Number(mb);
  if (!Number.isFinite(n) || n <= 0) return '';
  if (n >= 1000) return `${(n / 1000).toFixed(1)} GB`;
  if (n < 100) return `${Math.max(5, Math.round(n / 5) * 5)} MB`;
  return `${Math.round(n / 10) * 10} MB`;
}

export function modelSizeLabel(modelKey, mode) {
  return approxSize(getModel(modelKey).mb[mode === 'webgpu' ? 'webgpu' : 'wasm']);
}

// ---------------------------------------------------------------------------
// Languages Whisper knows (code, English name), in Whisper's own order.
// ---------------------------------------------------------------------------
const WHISPER_LANGUAGES = [
  ['en', 'english'], ['zh', 'chinese'], ['de', 'german'], ['es', 'spanish'], ['ru', 'russian'],
  ['ko', 'korean'], ['fr', 'french'], ['ja', 'japanese'], ['pt', 'portuguese'], ['tr', 'turkish'],
  ['pl', 'polish'], ['ca', 'catalan'], ['nl', 'dutch'], ['ar', 'arabic'], ['sv', 'swedish'],
  ['it', 'italian'], ['id', 'indonesian'], ['hi', 'hindi'], ['fi', 'finnish'], ['vi', 'vietnamese'],
  ['he', 'hebrew'], ['uk', 'ukrainian'], ['el', 'greek'], ['ms', 'malay'], ['cs', 'czech'],
  ['ro', 'romanian'], ['da', 'danish'], ['hu', 'hungarian'], ['ta', 'tamil'], ['no', 'norwegian'],
  ['th', 'thai'], ['ur', 'urdu'], ['hr', 'croatian'], ['bg', 'bulgarian'], ['lt', 'lithuanian'],
  ['la', 'latin'], ['mi', 'maori'], ['ml', 'malayalam'], ['cy', 'welsh'], ['sk', 'slovak'],
  ['te', 'telugu'], ['fa', 'persian'], ['lv', 'latvian'], ['bn', 'bengali'], ['sr', 'serbian'],
  ['az', 'azerbaijani'], ['sl', 'slovenian'], ['kn', 'kannada'], ['et', 'estonian'], ['mk', 'macedonian'],
  ['br', 'breton'], ['eu', 'basque'], ['is', 'icelandic'], ['hy', 'armenian'], ['ne', 'nepali'],
  ['mn', 'mongolian'], ['bs', 'bosnian'], ['kk', 'kazakh'], ['sq', 'albanian'], ['sw', 'swahili'],
  ['gl', 'galician'], ['mr', 'marathi'], ['pa', 'punjabi'], ['si', 'sinhala'], ['km', 'khmer'],
  ['sn', 'shona'], ['yo', 'yoruba'], ['so', 'somali'], ['af', 'afrikaans'], ['oc', 'occitan'],
  ['ka', 'georgian'], ['be', 'belarusian'], ['tg', 'tajik'], ['sd', 'sindhi'], ['gu', 'gujarati'],
  ['am', 'amharic'], ['yi', 'yiddish'], ['lo', 'lao'], ['uz', 'uzbek'], ['fo', 'faroese'],
  ['ht', 'haitian creole'], ['ps', 'pashto'], ['tk', 'turkmen'], ['nn', 'nynorsk'], ['mt', 'maltese'],
  ['sa', 'sanskrit'], ['lb', 'luxembourgish'], ['my', 'myanmar'], ['bo', 'tibetan'], ['tl', 'tagalog'],
  ['mg', 'malagasy'], ['as', 'assamese'], ['tt', 'tatar'], ['haw', 'hawaiian'], ['ln', 'lingala'],
  ['ha', 'hausa'], ['ba', 'bashkir'], ['jw', 'javanese'], ['su', 'sundanese'],
];

const titleCase = (s) => s.replace(/\b\p{L}/gu, (c) => c.toUpperCase());

/** [{ code, name }] sorted by name, for the language picker. */
export const LANGUAGES = WHISPER_LANGUAGES
  .map(([code, name]) => ({ code, name: name === 'myanmar' ? 'Burmese' : titleCase(name) }))
  .sort((a, b) => a.name.localeCompare(b.name, 'en'));

const LANGUAGE_BY_CODE = new Map(LANGUAGES.map((l) => [l.code, l.name]));

export function isLanguageCode(code) {
  return LANGUAGE_BY_CODE.has(code);
}

export function languageName(code) {
  return LANGUAGE_BY_CODE.get(code) || (code ? String(code) : 'Unknown');
}

/**
 * Pick the most likely language from Whisper's language-token logits.
 * `entries` is [[code, logit], ...]. Returns { code, probability } using a softmax
 * over the language tokens only (what Whisper's own detect_language does).
 */
export function pickLanguage(entries) {
  const valid = (entries || []).filter(([, v]) => Number.isFinite(v));
  if (!valid.length) return null;
  let max = -Infinity;
  for (const [, v] of valid) if (v > max) max = v;
  let sum = 0;
  let best = valid[0];
  for (const e of valid) {
    sum += Math.exp(e[1] - max);
    if (e[1] > best[1]) best = e;
  }
  return { code: best[0], probability: Math.exp(best[1] - max) / sum };
}

// ---------------------------------------------------------------------------
// Time formatting
// ---------------------------------------------------------------------------
const pad = (n, width = 2) => String(n).padStart(width, '0');
const toSeconds = (s) => {
  const n = Number(s);
  return Number.isFinite(n) && n > 0 ? n : 0;
};

/** Split seconds into h/m/s/ms, rounding to the nearest millisecond. */
export function splitTime(seconds) {
  const totalMs = Math.round(toSeconds(seconds) * 1000);
  return {
    h: Math.floor(totalMs / 3600000),
    m: Math.floor((totalMs % 3600000) / 60000),
    s: Math.floor((totalMs % 60000) / 1000),
    ms: totalMs % 1000,
  };
}

/** SRT uses HH:MM:SS,mmm and WebVTT uses HH:MM:SS.mmm. Hours keep growing past 99. */
export function formatTimestamp(seconds, separator = ',') {
  const { h, m, s, ms } = splitTime(seconds);
  return `${pad(h)}:${pad(m)}:${pad(s)}${separator}${pad(ms, 3)}`;
}

/** Short clock for the UI: 0:07, 12:34, 1:02:03 (floored to whole seconds). */
export function formatClock(seconds) {
  const total = Math.floor(toSeconds(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return h ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

/** Words for screen readers and status lines: "1 hour 2 minutes 3 seconds". */
export function formatDurationWords(seconds) {
  const total = Math.round(toSeconds(seconds));
  if (total === 0) return '0 seconds';
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const part = (n, unit) => `${n} ${unit}${n === 1 ? '' : 's'}`;
  return [h && part(h, 'hour'), m && part(m, 'minute'), s && part(s, 'second')].filter(Boolean).join(' ');
}

/** "about 2 min left" style estimate, or '' when there is not enough data yet. */
export function formatEta(seconds) {
  const n = Number(seconds);
  if (!Number.isFinite(n) || n < 0) return '';
  if (n < 10) return 'a few seconds left';
  if (n < 60) return `about ${Math.round(n / 5) * 5} s left`;
  if (n < 3600) return `about ${Math.round(n / 60)} min left`;
  const h = Math.floor(n / 3600);
  const m = Math.round((n % 3600) / 60);
  return `about ${h} h ${m ? `${m} min ` : ''}left`;
}

/** Seconds still to go, from audio processed so far and the time it took; null if unknown. */
export function estimateRemaining(processedSec, totalSec, elapsedMs) {
  if (!(processedSec > 0) || !(totalSec > 0) || !(elapsedMs > 0)) return null;
  const rate = processedSec / (elapsedMs / 1000); // audio seconds per wall second
  if (!(rate > 0)) return null;
  return Math.max(0, (totalSec - processedSec) / rate);
}

export function formatBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return '';
  if (n < 1000) return `${Math.round(n)} B`;
  if (n < 1e6) return `${Math.round(n / 1e3)} KB`;
  if (n < 1e9) return `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;
  return `${(n / 1e9).toFixed(2)} GB`;
}

// ---------------------------------------------------------------------------
// Segments
// ---------------------------------------------------------------------------
const finiteOrNull = (v) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Number(v));
const round3 = (n) => Math.round(n * 1000) / 1000;

/** Collapse whitespace and trim; segments are single paragraphs. */
export function cleanText(text) {
  return String(text ?? '').replace(/\s+/g, ' ').trim();
}

/**
 * Turn transformers.js chunks ({ timestamp: [start, end|null], text }) for one window
 * into clean absolute segments. `offset` is the window start in seconds; `windowLength`
 * is its length, used to clamp times and to close a final chunk whose end is null.
 */
export function normalizeSegments(chunks, offset = 0, windowLength = Infinity) {
  const list = Array.isArray(chunks) ? chunks : [];
  const limit = Number.isFinite(windowLength) && windowLength > 0 ? windowLength : Infinity;
  const out = [];
  let prevEnd = 0;
  for (let i = 0; i < list.length; i++) {
    const chunk = list[i] || {};
    const text = cleanText(chunk.text);
    if (!text) continue;
    const ts = Array.isArray(chunk.timestamp) ? chunk.timestamp : [];
    let start = finiteOrNull(ts[0]);
    let end = finiteOrNull(ts[1]);
    if (start === null) start = prevEnd;
    if (end === null) {
      let next = null;
      for (let j = i + 1; j < list.length && next === null; j++) {
        next = finiteOrNull(list[j]?.timestamp?.[0]);
      }
      end = next !== null ? next : (limit !== Infinity ? limit : start + 2);
    }
    start = Math.min(Math.max(0, start), limit);
    end = Math.min(Math.max(start, end), limit);
    prevEnd = end;
    out.push({ start: round3(offset + start), end: round3(offset + end), text });
  }
  return out;
}

/**
 * Index of the segment playing at time t, or -1 in a gap. Segments must be sorted by start.
 * A small tolerance keeps the highlight steady across tiny gaps between segments.
 */
export function findActiveIndex(segments, t, tolerance = 0.25) {
  if (!Array.isArray(segments) || !segments.length || !Number.isFinite(t)) return -1;
  let lo = 0;
  let hi = segments.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (segments[mid].start <= t) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (found === -1) return -1;
  return t < segments[found].end + tolerance ? found : -1;
}

const escapeRegExp = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** Case-insensitive matches of `query` in `text` as [start, end) index pairs. */
export function findMatches(text, query) {
  const q = String(query ?? '').trim();
  const source = String(text ?? '');
  if (!q || !source) return [];
  const re = new RegExp(escapeRegExp(q), 'giu');
  const out = [];
  let m;
  while ((m = re.exec(source)) !== null) {
    out.push([m.index, m.index + m[0].length]);
    if (m[0].length === 0) re.lastIndex++;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Export formats
// ---------------------------------------------------------------------------

/** Cue text: no blank lines (they end a cue), tidy spaces; WebVTT also escapes & < >. */
export function cleanCueText(text, { vtt = false } = {}) {
  let t = String(text ?? '')
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .map((line) => line.replace(/[ \t ]+/g, ' ').trim())
    .filter(Boolean)
    .join('\n');
  if (vtt) t = t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  else t = t.replace(/-->/g, '->');
  return t;
}

function prepareCues(segments, vtt) {
  const cues = [];
  for (const seg of Array.isArray(segments) ? segments : []) {
    const text = cleanCueText(seg?.text, { vtt });
    if (!text) continue;
    const start = toSeconds(seg.start);
    const end = Math.max(start, toSeconds(seg.end));
    cues.push({ start, end, text });
  }
  return cues;
}

/** SubRip: numbered cues, "HH:MM:SS,mmm --> HH:MM:SS,mmm", a blank line between cues. */
export function toSRT(segments) {
  return prepareCues(segments, false)
    .map((c, i) => `${i + 1}\n${formatTimestamp(c.start, ',')} --> ${formatTimestamp(c.end, ',')}\n${c.text}\n`)
    .join('\n');
}

/** WebVTT: "WEBVTT" header, then "HH:MM:SS.mmm --> HH:MM:SS.mmm" cues separated by blank lines. */
export function toVTT(segments) {
  const cues = prepareCues(segments, true)
    .map((c) => `${formatTimestamp(c.start, '.')} --> ${formatTimestamp(c.end, '.')}\n${c.text}\n`);
  return cues.length ? `WEBVTT\n\n${cues.join('\n')}` : 'WEBVTT\n';
}

/** Plain text, one segment per line (optionally with [m:ss] stamps). */
export function toTXT(segments, { timestamps = false } = {}) {
  const lines = [];
  for (const seg of Array.isArray(segments) ? segments : []) {
    const text = cleanText(seg?.text);
    if (!text) continue;
    lines.push(timestamps ? `[${formatClock(seg.start)}] ${text}` : text);
  }
  return lines.length ? `${lines.join('\n')}\n` : '';
}

/** JSON export with metadata; times in seconds (3 decimals). */
export function toJSON(meta = {}, segments = []) {
  const segs = [];
  for (const seg of Array.isArray(segments) ? segments : []) {
    const text = cleanText(seg?.text);
    if (!text) continue;
    segs.push({ id: segs.length + 1, start: round3(toSeconds(seg.start)), end: round3(toSeconds(seg.end)), text });
  }
  const data = {
    generator: `Earshot (${APP_URL})`,
    source: meta.name ?? null,
    duration: meta.duration != null ? round3(toSeconds(meta.duration)) : null,
    language: meta.language ?? null,
    task: meta.task ?? 'transcribe',
    model: meta.model ?? null,
    createdAt: meta.createdAt ?? null,
    complete: meta.complete !== false,
    text: segs.map((s) => s.text).join(' '),
    segments: segs,
  };
  return `${JSON.stringify(data, null, 2)}\n`;
}

/** File name without extension, safe for downloads. */
export function safeBaseName(name, fallback = 'transcript') {
  const base = String(name ?? '')
    .replace(/\.[a-z0-9]{1,5}$/i, '')
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '-')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 80);
  return base || fallback;
}

// ---------------------------------------------------------------------------
// Audio
// ---------------------------------------------------------------------------

/** Root-mean-square of samples[from, to). */
export function rms(samples, from = 0, to = samples.length) {
  const a = Math.max(0, from | 0);
  const b = Math.min(samples.length, to | 0);
  if (b <= a) return 0;
  let sum = 0;
  for (let i = a; i < b; i++) sum += samples[i] * samples[i];
  return Math.sqrt(sum / (b - a));
}

/** Loudest frame RMS within [from, to), using frames of `frame` samples. */
export function peakFrameRms(samples, from, to, frame) {
  let peak = 0;
  for (let f = from; f < to; f += frame) {
    const r = rms(samples, f, Math.min(to, f + frame));
    if (r > peak) peak = r;
  }
  return peak;
}

/**
 * Split audio into windows of at most `maxSec` (Whisper's 30 s context), cutting at the
 * quietest short frame between `minSec` and `maxSec` so cuts land in pauses, not words.
 * Windows that are digital silence or too short are marked `skip` (Whisper tends to
 * invent text for silence). Returns [{ start, end, skip }] in samples.
 */
export function planWindows(samples, sampleRate = SAMPLE_RATE, opts = {}) {
  const {
    maxSec = 30,
    minSec = 20,
    frameSec = 0.05,
    silenceRms = 0.001,
    minWindowSec = 0.2,
  } = opts;
  const n = samples?.length | 0;
  const maxLen = Math.floor(maxSec * sampleRate);
  const minLen = Math.min(Math.floor(minSec * sampleRate), maxLen);
  const frame = Math.max(1, Math.round(frameSec * sampleRate));
  const windows = [];
  let pos = 0;
  while (n - pos > maxLen) {
    let bestCut = pos + maxLen;
    let bestRms = Infinity;
    for (let f = pos + minLen; f + frame <= pos + maxLen; f += frame) {
      const r = rms(samples, f, f + frame);
      if (r <= bestRms) { // "<=" prefers later cuts: longer windows, more context
        bestRms = r;
        bestCut = f + (frame >> 1);
      }
    }
    windows.push({ start: pos, end: bestCut });
    pos = bestCut;
  }
  if (n - pos > 0) windows.push({ start: pos, end: n });
  const minLenSamples = Math.round(minWindowSec * sampleRate);
  return windows.map((w) => ({
    ...w,
    skip: w.end - w.start < minLenSamples || peakFrameRms(samples, w.start, w.end, frame) < silenceRms,
  }));
}

/** Average channels into one (fallback when OfflineAudioContext is unavailable). */
export function mixdown(channels) {
  const list = (channels || []).filter(Boolean);
  if (!list.length) return new Float32Array(0);
  if (list.length === 1) return Float32Array.from(list[0]);
  const len = Math.min(...list.map((c) => c.length));
  const out = new Float32Array(len);
  for (const ch of list) for (let i = 0; i < len; i++) out[i] += ch[i];
  for (let i = 0; i < len; i++) out[i] /= list.length;
  return out;
}

/** Linear-interpolation resampler (fallback only; OfflineAudioContext sounds better). */
export function resampleLinear(data, fromRate, toRate) {
  if (!data || !data.length) return new Float32Array(0);
  if (fromRate === toRate) return Float32Array.from(data);
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(data.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, data.length - 1);
    const frac = pos - i0;
    out[i] = data[Math.min(i0, data.length - 1)] * (1 - frac) + data[i1] * frac;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Files and errors
// ---------------------------------------------------------------------------
const AUDIO_EXT = ['mp3', 'wav', 'm4a', 'aac', 'ogg', 'oga', 'opus', 'flac', 'weba', 'webm', 'mp4', 'm4v', 'mov', 'mkv', '3gp', 'caf', 'aiff', 'aif'];
const VIDEO_EXT = ['mp4', 'm4v', 'mov', 'mkv', '3gp'];

export function fileExtension(name) {
  const m = /\.([a-z0-9]{1,5})$/i.exec(String(name ?? ''));
  return m ? m[1].toLowerCase() : '';
}

/** True for things we can try to decode: audio/*, video/*, or a known extension. */
export function isMediaFile(name, type) {
  const t = String(type ?? '').toLowerCase();
  if (t.startsWith('audio/') || t.startsWith('video/')) return true;
  return AUDIO_EXT.includes(fileExtension(name));
}

/** 'video' when the file probably has pictures (player choice), otherwise 'audio'. */
export function mediaKind(name, type) {
  const t = String(type ?? '').toLowerCase();
  if (t.startsWith('video/')) return 'video';
  if (t.startsWith('audio/')) return 'audio';
  return VIDEO_EXT.includes(fileExtension(name)) ? 'video' : 'audio';
}

/** Errors where switching to the CPU would not help (no connection, blocked download, 404...). */
export function isNetworkError(message) {
  return /failed to fetch|networkerror|network error|load failed|err_internet|err_network|err_connection|could not locate file|unable to fetch|status(?: code)?:? ?(4\d\d|5\d\d)|\b(404|429|500|502|503|504)\b|timed? ?out|offline/i
    .test(String(message ?? ''));
}
