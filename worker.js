// Earshot speech engine: a module Web Worker that runs Whisper with transformers.js.
// The main thread owns the UI and the GPU/CPU fallback decision; this worker only
// loads a model in the mode it is told to use and transcribes audio it is sent.
// (After an ONNX Runtime WebGPU failure the runtime in this context is unusable, so
// the main thread terminates this worker and starts a fresh one in wasm mode.)

import {
  pipeline,
  env,
  BaseStreamer,
  LogitsProcessor,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
import { SAMPLE_RATE, loadOptions, planWindows, normalizeSegments, pickLanguage } from './core.js';

const TAG = '[earshot]';
const TIME_PRECISION = 0.02; // Whisper timestamp tokens step: 30 s / 1500 positions

env.allowLocalModels = false; // GitHub Pages has no /models folder; go straight to the Hub
env.useBrowserCache = true; // keep models in Cache Storage so later visits work offline

let asr = null;
let asrKey = '';
let currentId = 0;
let stage = 'init';

const post = (msg) => self.postMessage(msg);

function errorMessage(err) {
  if (!err) return 'Unknown error';
  if (typeof err === 'string') return err;
  if (typeof err === 'number') return `Runtime error code ${err}`;
  return err.message || String(err);
}

self.addEventListener('message', async (event) => {
  const msg = event.data || {};
  if (msg.type !== 'run') return;
  currentId = msg.id;
  try {
    await run(msg);
  } catch (err) {
    console.error(TAG, `failed during "${stage}"`, err);
    post({ type: 'error', id: msg.id, stage, message: errorMessage(err) });
  }
});

self.addEventListener('unhandledrejection', (event) => {
  console.error(TAG, 'unhandled rejection in worker', event.reason);
  post({ type: 'error', id: currentId, stage, message: errorMessage(event.reason) });
});

// ---------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------
async function load(id, modelKey, mode) {
  const key = `${modelKey}:${mode}`;
  if (asr && asrKey === key) {
    post({ type: 'load', id, status: 'warm' });
    return asr;
  }
  if (asr) {
    try {
      await asr.dispose();
    } catch (err) {
      console.warn(TAG, 'could not dispose previous model', err);
    }
    asr = null;
    asrKey = '';
  }

  const opts = loadOptions(modelKey, mode);
  console.info(TAG, `loading ${opts.repo} on ${opts.device}`, opts.dtype);
  const t0 = performance.now();
  let lastPost = 0;
  post({ type: 'load', id, status: 'start' });

  asr = await pipeline('automatic-speech-recognition', opts.repo, {
    device: opts.device,
    dtype: opts.dtype,
    progress_callback: (p) => {
      if (!p) return;
      if (p.status === 'progress_total') {
        const now = performance.now();
        const progress = Number(p.progress) || 0;
        if (progress < 100 && now - lastPost < 100) return; // throttle, but always send 100%
        lastPost = now;
        post({ type: 'load', id, status: 'progress', progress, loaded: p.loaded || 0, total: p.total || 0 });
      } else if (p.status === 'ready') {
        post({ type: 'load', id, status: 'ready' });
      }
    },
  });

  asrKey = key;
  console.info(TAG, `model ready in ${Math.round(performance.now() - t0)} ms`);
  post({ type: 'load', id, status: 'ready' });
  return asr;
}

// ---------------------------------------------------------------------------
// Language detection
// transformers.js 4.3.2 does not detect the language itself (it falls back to
// English with a warning), so we do what Whisper does: run the decoder for one
// step after <|startoftranscript|> and compare the language-token logits.
// ---------------------------------------------------------------------------
class LanguageProbe extends LogitsProcessor {
  constructor(langTokens) {
    super();
    this.langTokens = langTokens; // [[code, tokenId], ...]
    this.allowed = new Set(langTokens.map(([, id]) => id));
    this.result = null;
  }

  _call(input_ids, logits) {
    const row = logits[0].data;
    this.result = pickLanguage(this.langTokens.map(([code, id]) => [code, row[id]]));
    // Only language tokens may be chosen at this step.
    for (let i = 0; i < row.length; i++) if (!this.allowed.has(i)) row[i] = -Infinity;
    return logits;
  }
}

async function detectLanguage(model, samples) {
  const gc = model.model?.generation_config || {};
  const langToId = gc.lang_to_id;
  const sot = gc.decoder_start_token_id;
  if (!langToId || sot == null) throw new Error('Model has no language tokens');
  const langTokens = Object.entries(langToId).map(([tok, id]) => [tok.slice(2, -2), Number(id)]);
  const probe = new LanguageProbe(langTokens);
  const { input_features } = await model.processor(samples);
  await model.model.generate({
    inputs: input_features,
    decoder_input_ids: [sot],
    max_new_tokens: 1,
    return_timestamps: false,
    logits_processor: [probe],
  });
  if (!probe.result) throw new Error('Language probe saw no logits');
  return probe.result;
}

// ---------------------------------------------------------------------------
// Live segments while a window is being transcribed.
// generate() calls put() with the prompt first, then once per new token, and
// end() when a decoding pass finishes. With timestamps on, transformers.js may
// run several passes per 30 s window (a "seek" loop): a pass that stops in the
// middle of a segment is retried from the end of the last complete segment, and
// its timestamps restart from there. We follow that so live times stay right.
// (WhisperTextStreamer's callbacks attach a segment's last word to the next
// segment and keep its start/end toggle across passes, so we track tokens here.)
// ---------------------------------------------------------------------------
class SegmentStreamer extends BaseStreamer {
  constructor(tokenizer, { offset, length, onUpdate }) {
    super();
    this.tokenizer = tokenizer;
    this.tsBegin = Number(tokenizer.timestamp_begin);
    this.special = new Set((tokenizer.all_special_ids || []).map(Number));
    this.offset = offset; // window start (s)
    this.length = length; // window length (s)
    this.onUpdate = onUpdate;
    this.expectPrompt = true;
    this.passes = 0;
    this.passOffset = 0; // seek position inside the window (s)
    this.lastClosed = 0; // end of last complete segment in this pass (s, pass-relative)
    this.latest = 0; // furthest time seen (s, window-relative)
    this.closed = [];
    this.open = null; // { start, tokens, text }
    this.lastEmit = 0;
  }

  put(value) {
    const tokens = value && value[0] ? value[0] : [];
    if (this.expectPrompt) {
      // The prompt (<|startoftranscript|><|lang|><|task|>) starts every pass.
      this.expectPrompt = false;
      this.passes += 1;
      if (this.passes > 1) this.passOffset += this.lastClosed;
      this.lastClosed = 0;
      this.open = null; // an unfinished segment is decoded again by the next pass
      return;
    }
    for (const t of tokens) {
      const id = Number(t);
      if (id >= this.tsBegin) {
        const time = (id - this.tsBegin) * TIME_PRECISION;
        if (this.open) {
          const text = this.decode(this.open.tokens);
          if (text) this.closed.push({ start: this.open.start, end: this.passOffset + time, text });
          this.open = null;
          this.lastClosed = time;
        } else {
          this.open = { start: this.passOffset + time, tokens: [], text: '' };
        }
        this.latest = Math.max(this.latest, this.passOffset + time);
      } else if (!this.special.has(id)) {
        if (!this.open) this.open = { start: this.passOffset + this.lastClosed, tokens: [], text: '' };
        this.open.tokens.push(id);
      }
    }
    this.emit(false);
  }

  end() {
    this.expectPrompt = true;
    this.emit(true);
  }

  decode(tokens) {
    try {
      return this.tokenizer.decode(tokens, { skip_special_tokens: true }).replace(/\s+/g, ' ').trim();
    } catch (err) {
      console.warn(TAG, 'decode failed', err);
      return '';
    }
  }

  emit(force) {
    const now = performance.now();
    if (!force && now - this.lastEmit < 150) return;
    this.lastEmit = now;
    const clamp = (s) => Math.min(Math.max(0, s), this.length);
    const segments = this.closed.map((s) => ({
      start: this.offset + clamp(s.start),
      end: this.offset + clamp(s.end),
      text: s.text,
    }));
    if (this.open && this.open.tokens.length) {
      const text = this.decode(this.open.tokens);
      if (text) segments.push({ start: this.offset + clamp(this.open.start), end: null, text, open: true });
    }
    this.onUpdate({ segments, processed: this.offset + clamp(this.latest) });
  }
}

// ---------------------------------------------------------------------------
// Transcription
// ---------------------------------------------------------------------------
async function run({ id, audio, model, mode, language, task }) {
  stage = 'load';
  if (!(audio instanceof Float32Array) || audio.length === 0) throw new Error('No audio samples received.');
  const engine = await load(id, model, mode);

  stage = 'plan';
  const duration = audio.length / SAMPLE_RATE;
  const windows = planWindows(audio, SAMPLE_RATE);
  console.info(TAG, `${duration.toFixed(1)} s of audio in ${windows.length} window(s); ${windows.filter((w) => w.skip).length} silent`);
  post({ type: 'plan', id, windows: windows.length, duration });

  const gc = engine.model?.generation_config || {};
  const multilingual = Boolean(gc.lang_to_id) && gc.is_multilingual !== false;
  let lang = multilingual && language && language !== 'auto' ? language : null;

  if (multilingual && !lang) {
    stage = 'detect';
    const target = windows.find((w) => !w.skip);
    if (target) {
      post({ type: 'stage', id, stage: 'detecting' });
      try {
        const t0 = performance.now();
        const found = await detectLanguage(engine, audio.subarray(target.start, target.end));
        lang = found.code;
        console.info(TAG, `detected language "${found.code}" (p=${found.probability.toFixed(2)}) in ${Math.round(performance.now() - t0)} ms`);
        post({ type: 'language', id, code: found.code, probability: found.probability, detected: true });
      } catch (err) {
        console.warn(TAG, 'language detection failed; assuming English', err);
        lang = 'en';
        post({ type: 'language', id, code: 'en', detected: false, fallback: true });
      }
    }
  } else if (lang) {
    post({ type: 'language', id, code: lang, detected: false });
  }

  stage = 'transcribe';
  post({ type: 'stage', id, stage: 'transcribing' });
  const t0 = performance.now();

  for (let i = 0; i < windows.length; i++) {
    const w = windows[i];
    const startSec = w.start / SAMPLE_RATE;
    const endSec = w.end / SAMPLE_RATE;
    if (w.skip) {
      post({ type: 'window', id, index: i, segments: [], processed: endSec, skipped: true });
      continue;
    }

    const streamer = new SegmentStreamer(engine.tokenizer, {
      offset: startSec,
      length: endSec - startSec,
      onUpdate: (live) => post({ type: 'partial', id, index: i, segments: live.segments, processed: live.processed }),
    });

    // Each window is <= 30 s, so this is the same single-chunk call that was verified
    // in the browser; chunk/stride stay as a safety net if a window were ever longer.
    const options = { return_timestamps: true, chunk_length_s: 30, stride_length_s: 5, streamer };
    if (multilingual) {
      options.language = lang || 'en';
      options.task = task === 'translate' ? 'translate' : 'transcribe';
    }

    const out = await engine(audio.subarray(w.start, w.end), options);
    const chunks = Array.isArray(out?.chunks) && out.chunks.length
      ? out.chunks
      : (out?.text ? [{ timestamp: [0, null], text: out.text }] : []);
    const segments = normalizeSegments(chunks, startSec, endSec - startSec);
    post({ type: 'window', id, index: i, segments, processed: endSec });
  }

  stage = 'done';
  const elapsedMs = performance.now() - t0;
  console.info(TAG, `transcribed ${duration.toFixed(1)} s in ${(elapsedMs / 1000).toFixed(1)} s on ${mode}`);
  post({ type: 'done', id, language: lang, elapsedMs });
}
