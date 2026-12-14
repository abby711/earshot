# Earshot

Free speech to text that runs entirely in your browser. It's the free version of paid transcription apps: drop in a recording, interview, lecture or video and get an editable transcript with clickable timestamps, then export TXT, SRT, VTT or JSON. Nothing is uploaded.

**Live:** https://abby711.github.io/earshot/

![Earshot: speech to text, right in your browser](og-image.png)

## What it does

- **Files:** MP3, WAV, M4A, OGG, WebM, MP4 and MOV (anything your browser can decode), by drag and drop or file picker.
- **Microphone:** record with a live level meter and timer, then transcribe the recording.
- **Try a sample:** JFK's 1961 inaugural address excerpt (public domain), fetched from Hugging Face at runtime.
- **Long files:** audio is split into windows of up to 30 seconds, cut at the quietest moment near each boundary so words aren't chopped. Progress is the real share of audio processed, with a time estimate, and text appears while it's being written. Cancel stops the model immediately and keeps whatever was finished.
- **Models:** Whisper Tiny, Base (default) or Small. Sizes are shown honestly for your device's mode, and models already in the browser cache are marked "saved".
- **Language:** detected automatically (Whisper's own method: one decoder step scored over the 99 language tokens), or picked from the list. "English translation" uses Whisper's translate task.
- **Transcript:** each line has a timestamp that seeks the audio or video player; the line that's playing is highlighted; every line is editable in place; search highlights matches (CSS Custom Highlight API, so editable text is never rewritten).
- **Export:** copy to clipboard, TXT, SRT, WebVTT and JSON.
- **Keeps your work:** the last transcript (with edits) is saved in `localStorage`, so a refresh doesn't lose it. "Clear transcript" removes it.

## How it works

```
 main thread (app.js)                         module worker (worker.js)
 ─────────────────────                        ──────────────────────────
 decode file (AudioContext)                   transformers.js 4.3.2 (jsDelivr ESM bundle)
 → mono 16 kHz (OfflineAudioContext)  ──────▶  pipeline('automatic-speech-recognition')
 Float32Array, transferred                     ├─ ONNX Runtime Web, WebGPU  (Fast mode)
                                               └─ ONNX Runtime Web, wasm    (Compatibility mode)
 progress, live text, segments        ◀──────  plan 30 s windows → detect language →
 UI, player, editing, search, export           transcribe each window with a streamer
```

1. **app.js** (main thread) decodes the file with `AudioContext.decodeAudioData`, mixes down to mono and resamples to 16 kHz with an `OfflineAudioContext`, then transfers the `Float32Array` to the worker.
2. **worker.js** (a module Web Worker) loads Whisper with transformers.js. On WebGPU it uses an fp32 encoder and a 4-bit (q4) merged decoder; on the CPU it uses the 8-bit (q8) files.
3. The worker plans windows (`planWindows` in `core.js`), detects the language once, and transcribes each window with `return_timestamps: true`. A small streamer reads tokens as they're generated, including the timestamp tokens, so the page can show live segments and the percent of audio done. It also follows transformers.js's "seek" passes inside a window, so live timestamps stay right.
4. **GPU or CPU:** the page asks for a WebGPU adapter. If there is none it starts in Compatibility mode. If WebGPU fails while loading or running, the ONNX Runtime in that worker can't be trusted any more, so the page terminates the worker, starts a fresh one in wasm mode, retries once, and tells you it switched.
5. **core.js** holds the pure logic (timestamp formatting, SRT/VTT/TXT/JSON, segment clean-up, window planning, search matching, model sizes). It's DOM-free and unit-tested in Node.

Files: `index.html`, `style.css`, `app.js`, `worker.js`, `core.js`, `icon.svg`, `og-image.png`. No build step, no framework, no server.

### Speed and download size

| Model | Fast mode (GPU) download | Compatibility mode (CPU) download |
| --- | --- | --- |
| Tiny | about 120 MB | about 45 MB |
| Base (default) | about 210 MB | about 80 MB |
| Small | about 590 MB | about 250 MB |

The model downloads once and is kept in the browser's Cache Storage, so later visits start in seconds and work offline. GitHub Pages isn't cross-origin isolated, so the CPU path runs single-threaded and is much slower than the GPU path; Tiny is the best pick there.

Add `?mode=cpu` to the address to force Compatibility mode (handy for testing the CPU path).

## Privacy

- Your audio is decoded and transcribed inside your browser. It is never uploaded, and there is no server or analytics.
- The page downloads the engine (transformers.js) from cdn.jsdelivr.net, the Whisper model files from huggingface.co, and fonts from Google Fonts. "Try a sample" downloads the sample clip from huggingface.co.
- Transcripts are stored only in your browser's `localStorage`. The audio itself is not stored.

## Run it locally

```sh
git clone https://github.com/abby711/earshot.git
cd earshot
python3 -m http.server 8000
# open http://localhost:8000
```

It needs to be served over http(s) (not opened as a file) because it uses a module worker. WebGPU needs a secure context: `localhost` counts.

## Credits and licences

- **Earshot** code: MIT, see [LICENSE](LICENSE).
- **Whisper** speech models by OpenAI ([github.com/openai/whisper](https://github.com/openai/whisper)): the code and model weights are released under the MIT licence; the Hugging Face model cards list Apache-2.0. ONNX conversions from [onnx-community/whisper-tiny](https://huggingface.co/onnx-community/whisper-tiny), [whisper-base](https://huggingface.co/onnx-community/whisper-base) and [whisper-small](https://huggingface.co/onnx-community/whisper-small).
- **[Transformers.js](https://github.com/huggingface/transformers.js)** 4.3.2 by Hugging Face: Apache-2.0.
- **[ONNX Runtime Web](https://onnxruntime.ai/)** by Microsoft (bundled in Transformers.js): MIT.
- **Fonts:** Libre Franklin and Zilla Slab, SIL Open Font License, via Google Fonts.
- **Sample audio:** John F. Kennedy's inaugural address, 20 January 1961 (public domain), from the Transformers.js docs dataset.

Part of [Abbozle](https://abby711.github.io/abbozle/), little apps by abby711.
