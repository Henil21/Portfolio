/* Indic-Lekhan in the browser.
   A port of sherpa-onnx's streaming Zipformer2 transducer path to onnxruntime-web:
   kaldi-compatible fbank (kaldi-native-fbank defaults used by sherpa-onnx),
   chunked encoder with zero-initialised caches, greedy search with one symbol per frame.
   Needs window.ort (onnxruntime-web) loaded first. */
(function () {
  "use strict";

  const REV = "d13a34654cf84f5db266d3e36737f9f22e1183f4";
  const BASE = "https://huggingface.co/Henil1/indic-lekhan/resolve/" + REV + "/";
  const SIZES = {
    "320ms/encoder.int8.onnx": 26601373, "640ms/encoder.int8.onnx": 26600262,
    "decoder.int8.onnx": 1052689, "joiner.int8.onnx": 781479, "tokens.txt": 20578,
  };
  const SR = 16000;
  const BLANK = 0, UNK = 2, FIRST_TEXT_ID = 7; // 3..6 are <hi> <ta> <te> <ur>

  /* ---------- downloads, kept in the Cache API between visits ---------- */
  async function getBytes(path, onProgress) {
    const url = BASE + path;
    let cache = null;
    try {
      cache = await caches.open("indic-lekhan-" + REV.slice(0, 8));
      const hit = await cache.match(url);
      if (hit) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        onProgress && onProgress(buf.length, buf.length);
        return buf;
      }
    } catch (e) { cache = null; }
    const res = await fetch(url);
    if (!res.ok) throw new Error("Download failed (" + res.status + ") for " + path);
    const key = path.replace(/^(320ms|640ms)\/(decoder|joiner-..|tokens)/, "$2").replace(/joiner-..\./, "joiner.");
    const total = Number(res.headers.get("content-length")) || SIZES[path] || SIZES[key] || 0;
    const reader = res.body.getReader();
    const parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got += value.length;
      onProgress && onProgress(got, total);
    }
    const buf = new Uint8Array(got);
    let off = 0;
    for (const p of parts) { buf.set(p, off); off += p.length; }
    if (cache) { try { await cache.put(url, new Response(buf)); } catch (e) { /* quota or private mode */ } }
    return buf;
  }

  /* ---------- fbank: 25 ms povey window, 10 ms shift, 512-point FFT, 80 mel bins ---------- */
  const FL = 400, FS = 160, NFFT = 512, NBIN = 80;
  const povey = new Float32Array(FL);
  for (let i = 0; i < FL; i++) povey[i] = Math.pow(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FL - 1)), 0.85);
  const melScale = (f) => 1127 * Math.log(1 + f / 700);
  const mel = (function () {
    const lo = melScale(20), hi = melScale(SR / 2 - 400), d = (hi - lo) / (NBIN + 1);
    const w = SR / NFFT, banks = [];
    for (let b = 0; b < NBIN; b++) {
      const l = lo + b * d, c = lo + (b + 1) * d, r = lo + (b + 2) * d;
      let first = -1; const ws = [];
      for (let i = 0; i < NFFT / 2; i++) {
        const m = melScale(w * i);
        if (m > l && m < r) {
          if (first < 0) first = i;
          ws.push(m <= c ? (m - l) / (c - l) : (r - m) / (r - c));
        }
      }
      banks.push({ first, w: Float32Array.from(ws) });
    }
    return banks;
  })();
  const rev = new Uint16Array(NFFT), cosT = new Float32Array(NFFT / 2), sinT = new Float32Array(NFFT / 2);
  for (let i = 0, bits = Math.log2(NFFT); i < NFFT; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    rev[i] = r;
  }
  for (let i = 0; i < NFFT / 2; i++) { cosT[i] = Math.cos((-2 * Math.PI * i) / NFFT); sinT[i] = Math.sin((-2 * Math.PI * i) / NFFT); }
  const re = new Float32Array(NFFT), im = new Float32Array(NFFT), frame = new Float32Array(FL), power = new Float32Array(NFFT / 2 + 1);
  const EPS = 1.1920928955078125e-7;

  function fftPower() {
    for (let i = 0; i < NFFT; i++) { const j = rev[i]; if (j > i) { const t = re[i]; re[i] = re[j]; re[j] = t; } }
    im.fill(0);
    for (let size = 2; size <= NFFT; size <<= 1) {
      const half = size >> 1, step = NFFT / size;
      for (let s = 0; s < NFFT; s += size) {
        for (let k = 0; k < half; k++) {
          const a = s + k, b = a + half, c = cosT[k * step], d = sinT[k * step];
          const tr = re[b] * c - im[b] * d, ti = re[b] * d + im[b] * c;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
      }
    }
    for (let k = 0; k <= NFFT / 2; k++) power[k] = re[k] * re[k] + im[k] * im[k];
  }

  function computeFrame(wav, n, f, out) {
    const start = f * FS + FS / 2 - FL / 2;
    let mean = 0;
    for (let s = 0; s < FL; s++) {
      let i = start + s;
      while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - 1 - i;
      frame[s] = wav[i]; mean += wav[i];
    }
    mean /= FL;
    for (let s = 0; s < FL; s++) frame[s] -= mean;
    for (let s = FL - 1; s > 0; s--) frame[s] -= 0.97 * frame[s - 1];
    frame[0] -= 0.97 * frame[0];
    re.fill(0);
    for (let s = 0; s < FL; s++) re[s] = frame[s] * povey[s];
    fftPower();
    for (let b = 0; b < NBIN; b++) {
      const { first, w } = mel[b];
      let e = 0;
      for (let k = 0; k < w.length; k++) e += w[k] * power[first + k];
      out[b] = Math.log(Math.max(e, EPS));
    }
  }

  function framesReady(n) {
    let k = Math.floor((n + FS / 2) / FS);
    while (k > 0 && (k - 1) * FS + FS / 2 - FL / 2 + FL > n) k--;
    return k;
  }

  /* ---------- model ---------- */
  function zeros(meta) {
    const shape = meta.shape.map((d) => (typeof d === "number" ? d : 1));
    const size = shape.reduce((a, b) => a * b, 1);
    return meta.type === "int64"
      ? new ort.Tensor("int64", new BigInt64Array(size), shape)
      : new ort.Tensor("float32", new Float32Array(size), shape);
  }

  async function session(bytes) {
    return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  }

  class Model {
    static async load(chunk, lang, onProgress) {
      if (typeof ort === "undefined") throw new Error("onnxruntime-web did not load.");
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      const files = [chunk + "/encoder.int8.onnx", chunk + "/decoder.int8.onnx", chunk + "/joiner-" + lang + ".int8.onnx", chunk + "/tokens.txt"];
      const totals = files.map((f) => SIZES[f] || SIZES[f.replace(/^.*\/(decoder|tokens)/, "$1").replace(/^.*\/joiner-..\./, "joiner.")] || 0);
      const got = files.map(() => 0);
      const tell = () => onProgress && onProgress(got.reduce((a, b) => a + b, 0), totals.reduce((a, b) => a + b, 0));
      const bytes = await Promise.all(files.map((f, i) => getBytes(f, (g, t) => { got[i] = g; if (t) totals[i] = t; tell(); })));
      const m = new Model();
      m.chunk = chunk;
      m.lang = lang;
      m.encoder = await session(bytes[0]);
      m.decoder = await session(bytes[1]);
      m.joiners = { [lang]: await session(bytes[2]) };
      m.tokens = [];
      for (const line of new TextDecoder().decode(bytes[3]).split("\n")) {
        const i = line.lastIndexOf(" ");
        if (i > 0) m.tokens[Number(line.slice(i + 1))] = line.slice(0, i);
      }
      const meta = m.encoder.inputMetadata;
      m.stateMeta = meta.filter((x) => x.name !== "x");
      m.T = meta.find((x) => x.name === "x").shape[1];
      m.shift = 0; // set from the first encoder output (frames out x 4)
      return m;
    }

    async useLanguage(lang, onProgress) {
      if (!this.joiners[lang]) this.joiners[lang] = await session(await getBytes(this.chunk + "/joiner-" + lang + ".int8.onnx", onProgress));
      this.lang = lang;
    }

    text(ids) {
      let s = "";
      for (const id of ids) if (id >= FIRST_TEXT_ID && this.tokens[id] !== undefined) s += this.tokens[id];
      return s.replace(/▁/g, " ").replace(/\s+/g, " ").trim();
    }

    createStream() { return new Stream(this); }
  }

  class Stream {
    constructor(model) {
      this.m = model;
      this.joiner = model.joiners[model.lang];
      this.wav = new Float32Array(SR * 30);
      this.n = 0;
      this.feats = [];
      this.processed = 0;
      this.states = {};
      for (const meta of model.stateMeta) this.states[meta.name] = zeros(meta);
      this.hyp = [-1, BLANK];
      this.decOut = null;
      this.busy = Promise.resolve();
      this.encoderMs = 0;
      this.computeMs = 0;
      this.chunks = 0;
    }

    get text() { return this.m.text(this.hyp); }
    get seconds() { return this.n / SR; }

    accept(samples) {
      if (this.n + samples.length > this.wav.length) {
        const bigger = new Float32Array(Math.max(this.wav.length * 2, this.n + samples.length));
        bigger.set(this.wav.subarray(0, this.n));
        this.wav = bigger;
      }
      this.wav.set(samples, this.n);
      this.n += samples.length;
      const ready = framesReady(this.n);
      for (let f = this.feats.length; f < ready; f++) {
        const out = new Float32Array(NBIN);
        computeFrame(this.wav, this.n, f, out);
        this.feats.push(out);
      }
      const run = this.busy.catch(() => {}).then(() => this.pump());
      this.busy = run;
      return run.then(() => this.text);
    }

    finish() {
      return this.accept(new Float32Array(SR)); // 1 s of silence flushes the last chunk, as in the model card
    }

    async runDecoder() {
      const y = new BigInt64Array(this.hyp.slice(-2).map((v) => BigInt(v)));
      const out = await this.m.decoder.run({ y: new ort.Tensor("int64", y, [1, 2]) });
      this.decOut = out.decoder_out;
    }

    async pump() {
      const t0 = performance.now();
      try { await this.decode(); } finally { this.computeMs += performance.now() - t0; }
    }

    async decode() {
      const m = this.m;
      if (!this.decOut) await this.runDecoder();
      while (this.processed + m.T < this.feats.length) {
        const x = new Float32Array(m.T * NBIN);
        for (let t = 0; t < m.T; t++) x.set(this.feats[this.processed + t], t * NBIN);
        const feeds = { x: new ort.Tensor("float32", x, [1, m.T, NBIN]) };
        for (const meta of m.stateMeta) feeds[meta.name] = this.states[meta.name];
        const t0 = performance.now();
        const out = await m.encoder.run(feeds);
        this.encoderMs += performance.now() - t0;
        this.chunks++;
        for (const meta of m.stateMeta) this.states[meta.name] = out["new_" + meta.name];
        const enc = out.encoder_out, frames = enc.dims[1], dim = enc.dims[2];
        if (!m.shift) m.shift = frames * 4;
        this.processed += m.shift;
        for (let t = 0; t < frames; t++) {
          const e = new ort.Tensor("float32", enc.data.slice(t * dim, (t + 1) * dim), [1, dim]);
          const logit = (await this.joiner.run({ encoder_out: e, decoder_out: this.decOut })).logit.data;
          let y = 0, best = -Infinity;
          for (let k = 0; k < logit.length; k++) if (logit[k] > best) { best = logit[k]; y = k; }
          if (y !== BLANK && y !== UNK) {
            this.hyp.push(y);
            await this.runDecoder();
          }
        }
      }
    }
  }

  /* ---------- audio helpers ---------- */
  async function decodeFile(file) {
    const data = await file.arrayBuffer();
    const ctx = new (self.AudioContext || self.webkitAudioContext)();
    let buf;
    try { buf = await ctx.decodeAudioData(data); } finally { ctx.close && ctx.close(); }
    const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(buf.duration * SR)), SR);
    const src = off.createBufferSource();
    src.buffer = buf;
    src.connect(off.destination);
    src.start();
    return (await off.startRendering()).getChannelData(0).slice();
  }

  function resampler(from) {
    if (from === SR) return (x) => x;
    // Linear interpolation across block edges; pos may sit in [-1, 0), between the previous block's last sample and x[0].
    const ratio = from / SR;
    let pos = 0, prev = 0;
    return (x) => {
      const out = [];
      while (pos <= x.length - 1) {
        const i = Math.floor(pos), f = pos - i;
        const a = i < 0 ? prev : x[i];
        out.push(f === 0 ? a : a + (x[i + 1] - a) * f);
        pos += ratio;
      }
      pos -= x.length;
      prev = x[x.length - 1];
      return Float32Array.from(out);
    };
  }

  const WORKLET = "registerProcessor('lk-tap',class extends AudioWorkletProcessor{process(i){const c=i[0]&&i[0][0];if(c)this.port.postMessage(c.slice(0));return true}})";

  async function startMic(onSamples) {
    const media = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    let ctx;
    try { ctx = new AudioContext({ sampleRate: SR }); ctx.createMediaStreamSource(media); }
    catch (e) { if (ctx) ctx.close(); ctx = new AudioContext(); }
    const src = ctx.createMediaStreamSource(media);
    const toSR = resampler(ctx.sampleRate);
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await ctx.audioWorklet.addModule(url);
    const node = new AudioWorkletNode(ctx, "lk-tap");
    let pending = [], count = 0;
    node.port.onmessage = (ev) => {
      pending.push(ev.data); count += ev.data.length;
      if (count >= ctx.sampleRate * 0.1) {
        const joined = new Float32Array(count);
        let o = 0;
        for (const p of pending) { joined.set(p, o); o += p.length; }
        pending = []; count = 0;
        onSamples(toSR(joined));
      }
    };
    src.connect(node);
    const sink = ctx.createGain();
    sink.gain.value = 0;
    node.connect(sink).connect(ctx.destination);
    return {
      rate: ctx.sampleRate,
      stop() { media.getTracks().forEach((t) => t.stop()); ctx.close(); URL.revokeObjectURL(url); },
    };
  }

  self.Lekhan = { Model, decodeFile, startMic, SR, REV, BASE };
})();
