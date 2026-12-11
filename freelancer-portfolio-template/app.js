{
  const $ = (id) => document.getElementById(id);

  /* ---------- colours resolved from CSS (light-dark() needs a probe element) ---------- */
  const probe = document.createElement("i");
  probe.style.display = "none";
  document.body.append(probe);
  function rgb(varName) {
    probe.style.color = "var(" + varName + ")";
    const m = getComputedStyle(probe).color.match(/[\d.]+/g) || [0, 0, 0];
    return m.slice(0, 3).map(Number);
  }
  function ramp() {
    const a = rgb("--spec0"), b = rgb("--spec1"), c = rgb("--spec2");
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255, u = t < 0.72 ? t / 0.72 : (t - 0.72) / 0.28, from = t < 0.72 ? a : b, to = t < 0.72 ? b : c;
      for (let k = 0; k < 3; k++) lut[i * 3 + k] = from[k] + (to[k] - from[k]) * u;
    }
    return lut;
  }
  let LUT = ramp();

  function paint(canvas, cols, bins, value) {
    const W = canvas.clientWidth, H = canvas.clientHeight, dpr = Math.min(2, window.devicePixelRatio || 1);
    if (!W || !H) return;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    const off = document.createElement("canvas");
    off.width = Math.max(1, cols);
    off.height = bins;
    const ctx = off.getContext("2d"), img = ctx.createImageData(off.width, bins);
    for (let x = 0; x < cols; x++) {
      for (let b = 0; b < bins; b++) {
        const t = Math.max(0, Math.min(255, Math.round(value(x, b) * 255)));
        const p = ((bins - 1 - b) * off.width + x) * 4;
        img.data[p] = LUT[t * 3]; img.data[p + 1] = LUT[t * 3 + 1]; img.data[p + 2] = LUT[t * 3 + 2]; img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    const g = canvas.getContext("2d");
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = "high";
    g.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  /* ---------- hero: a generated log-mel spectrogram of four spoken greetings ---------- */
  const melScale = (f) => 1127 * Math.log(1 + f / 700);
  const ML = melScale(20), MH = melScale(7600), MD = (MH - ML) / 81;
  const binOf = (hz) => (melScale(hz) - ML) / MD - 1;
  let heroCache = null;
  function heroField(F) {
    if (heroCache && heroCache.F === F) return heroCache.v;
    let s = 20261211;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
    const v = new Float32Array(F * 80);
    for (let i = 0; i < v.length; i++) v[i] = 0.06 + 0.07 * rnd();
    const words = [[0.04, 0.24, 3], [0.28, 0.48, 3], [0.52, 0.72, 4], [0.79, 0.93, 2]];
    for (const [a, b, syl] of words) {
      const x0 = Math.floor(a * F), x1 = Math.floor(b * F), len = (x1 - x0) / syl;
      for (let k = 0; k < syl; k++) {
        const s0 = x0 + k * len, burst = rnd() > 0.4 ? len * 0.12 : 0, f0a = 130 + 70 * rnd(), f0b = f0a * (0.85 + 0.2 * rnd());
        const F1 = [450 + 350 * rnd(), 450 + 350 * rnd()], F2 = [900 + 1300 * rnd(), 900 + 1300 * rnd()], F3 = 2400 + 600 * rnd();
        for (let x = Math.floor(s0); x < Math.floor(s0 + len); x++) {
          const t = (x - s0) / len, col = x * 80;
          if (x - s0 < burst) {
            for (let bn = 34; bn < 80; bn++) v[col + bn] = Math.max(v[col + bn], 0.14 + 0.3 * rnd() * (bn / 80));
            continue;
          }
          const env = Math.sin(Math.PI * Math.min(1, Math.max(0, (t - 0.12) / 0.86))) ** 0.6;
          const f0 = f0a + (f0b - f0a) * t, f1 = F1[0] + (F1[1] - F1[0]) * t, f2 = F2[0] + (F2[1] - F2[0]) * t;
          for (let h = 1; h * f0 < 5200; h++) {
            const hz = h * f0;
            const form = Math.exp(-(((hz - f1) / 160) ** 2)) + 0.8 * Math.exp(-(((hz - f2) / 260) ** 2)) + 0.45 * Math.exp(-(((hz - F3) / 340) ** 2));
            const amp = env * (0.35 + 0.65 * Math.min(1, form)) * Math.pow(0.93, h);
            const c = binOf(hz), w = 0.55 + c / 70;
            for (let bn = Math.max(0, Math.floor(c - 3)); bn < Math.min(80, Math.ceil(c + 3)); bn++) {
              v[col + bn] = Math.max(v[col + bn], 0.12 + amp * Math.exp(-(((bn - c) / w) ** 2)));
            }
          }
        }
      }
    }
    heroCache = { F, v };
    return v;
  }
  const hero = $("heroSpec");
  function drawHero() {
    if (!hero) return;
    const F = Math.max(60, Math.ceil(hero.clientWidth / 3));
    const v = heroField(F);
    paint(hero, F, 80, (x, b) => v[x * 80 + b]);
  }
  const heroRO = new ResizeObserver(drawHero);
  if (hero) heroRO.observe(hero);

  /* ---------- live demo ---------- */
  const SAMPLES = {
    hi: [[3480, 4.0], [3481, 4.8], [3482, 3.7]],
    ta: [[3980, 6.1], [3981, 4.5], [3982, 5.5]],
    te: [[4480, 6.0], [4481, 6.1], [4488, 6.4]],
    ur: [],
  };
  const NAMES = { hi: "Hindi", ta: "Tamil", te: "Telugu", ur: "Urdu" };
  const st = { lang: "hi", chunk: "320ms", models: {}, stream: null, mic: null, busy: false };
  const live = $("liveSpec");
  let drawQueued = false;

  const status = (t) => { $("status").textContent = t; };
  const progress = (g, t) => {
    $("prog").style.width = t ? Math.min(100, (100 * g) / t).toFixed(1) + "%" : "0";
    if (t) status("Downloading the model: " + (g / 1e6).toFixed(1) + " of " + (t / 1e6).toFixed(1) + " MB");
  };

  function setPressed(group, v) {
    for (const b of $(group).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.v === v));
  }

  function renderSamples() {
    const box = $("samples");
    const list = SAMPLES[st.lang];
    if (!list.length) {
      box.innerHTML = '<p class="status">No Urdu sample yet. Use the microphone or upload a file.</p>';
      return;
    }
    box.innerHTML = list.map(([idx, sec], i) => `<button type="button" data-idx="${idx}" data-label="${NAMES[st.lang]} sentence ${i + 1}">Sentence ${i + 1}<span>${sec.toFixed(1)} s</span></button>`).join("");
  }

  function setLang(lang) {
    st.lang = lang;
    setPressed("lang", lang);
    const t = $("text");
    t.className = "text " + lang;
    t.dir = lang === "ur" ? "rtl" : "ltr";
    renderSamples();
  }

  async function model() {
    let m = st.models[st.chunk];
    if (!m) {
      if (!window.Lekhan || !window.ort) throw new Error("The inference library did not load. Check your connection and reload.");
      m = await Lekhan.Model.load(st.chunk, st.lang, progress);
      st.models[st.chunk] = m;
    }
    if (m.lang !== st.lang) {
      status("Loading the " + NAMES[st.lang] + " joiner");
      await m.useLanguage(st.lang, progress);
    }
    $("prog").style.width = "100%";
    return m;
  }

  function showStats(s) {
    const sec = s.seconds, comp = s.computeMs / 1000;
    $("sAudio").textContent = sec.toFixed(1) + " s";
    $("sTime").textContent = comp.toFixed(2) + " s";
    $("sRtf").textContent = sec > 0.5 ? (comp / sec).toFixed(2) + "x" : "n/a";
    $("sChunks").textContent = String(s.chunks);
  }

  function drawLive() {
    drawQueued = false;
    const s = st.stream;
    if (!s) return;
    const cols = Math.max(50, Math.ceil(live.clientWidth / 2));
    const feats = s.feats, start = Math.max(0, feats.length - cols);
    paint(live, cols, 80, (x, b) => {
      const f = feats[start + x];
      return f ? (f[b] + 13) / 17 : 0;
    });
  }
  const queueDraw = () => { if (!drawQueued) { drawQueued = true; requestAnimationFrame(drawLive); } };
  const liveRO = new ResizeObserver(queueDraw);
  liveRO.observe(live);

  function reset() {
    $("text").textContent = "";
    $("ref").hidden = true;
    $("liveNote").hidden = true;
  }

  function lock(on) {
    st.busy = on;
    for (const b of document.querySelectorAll("#samples button, #lang button, #chunk button")) b.disabled = on;
    $("file").disabled = on;
  }

  const norm = (s) => s.toLowerCase().replace(/[।॥,.?!"'“”‘’:;()\-]/g, " ").split(/\s+/).filter(Boolean);
  function wer(ref, hyp) {
    const a = norm(ref), b = norm(hyp);
    let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
    for (let i = 1; i <= a.length; i++) {
      const cur = [i];
      for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = cur;
    }
    return a.length ? prev[b.length] / a.length : 0;
  }

  async function runAudio(wav, label, ref) {
    const m = await model();
    reset();
    const s = (st.stream = m.createStream());
    status("Decoding " + label);
    for (let i = 0; i < wav.length; i += 8000) {
      $("text").textContent = await s.accept(wav.subarray(i, i + 8000));
      showStats(s);
      queueDraw();
    }
    $("text").textContent = await s.finish();
    showStats(s);
    queueDraw();
    if (ref) {
      $("ref").hidden = false;
      $("ref").textContent = "Reference: " + ref + "  (word error rate " + Math.round(100 * wer(ref, s.text)) + "%)";
    }
    status("Done. " + label + ", " + NAMES[st.lang] + ", " + st.chunk.replace("ms", " ms") + " chunks.");
  }

  async function fetchRetry(u, as) {
    for (let i = 0; ; i++) {
      try {
        const r = await fetch(u);
        if (r.ok) return as === "blob" ? await r.blob() : await r.json();
        if (i >= 2) throw new Error("Hugging Face answered " + r.status + ". Try again in a moment.");
      } catch (e) {
        if (i >= 2) throw e;
      }
      await new Promise((r) => setTimeout(r, 800 * (i + 1)));
    }
  }

  async function guarded(fn) {
    if (st.busy) return;
    lock(true);
    try { await fn(); }
    catch (e) {
      const msg = e && e.message ? e.message : String(e);
      status(/failed to fetch|networkerror|load failed/i.test(msg) ? "Could not reach Hugging Face. Check your connection and try again." : msg);
    }
    finally { lock(false); }
  }

  $("lang").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b && !st.busy && !st.mic) setLang(b.dataset.v);
  });
  $("chunk").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b && !st.busy && !st.mic) { st.chunk = b.dataset.v; setPressed("chunk", st.chunk); }
  });

  $("samples").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-idx]");
    if (!b) return;
    guarded(async () => {
      await model();
      status("Fetching the sample from Hugging Face");
      const u = "https://datasets-server.huggingface.co/rows?dataset=Henil1/universal-Indicasr-Bench-main&config=default&split=test&length=1&offset=" + b.dataset.idx;
      const row = (await fetchRetry(u)).rows[0].row;
      const wav = await Lekhan.decodeFile(await fetchRetry(row.audio[0].src, "blob"));
      await runAudio(wav, b.dataset.label, row.transcript);
    });
  });

  $("file").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (!f) return;
    guarded(async () => {
      await model();
      status("Reading " + f.name);
      let wav = await Lekhan.decodeFile(f);
      if (wav.length > 120 * 16000) { wav = wav.subarray(0, 120 * 16000); }
      await runAudio(wav, f.name);
    });
  });

  const meter = (x) => {
    let e = 0;
    for (let i = 0; i < x.length; i++) e += x[i] * x[i];
    $("meter").style.width = Math.min(100, Math.sqrt(e / Math.max(1, x.length)) * 400) + "%";
  };

  async function stopMic() {
    const mic = st.mic, s = st.stream;
    st.mic = null;
    mic.stop();
    $("mic").classList.remove("on");
    $("micLabel").textContent = "Start microphone";
    $("meter").style.width = "0";
    status("Finishing the last chunk");
    $("text").textContent = await s.finish();
    showStats(s);
    status("Done. " + NAMES[st.lang] + ", " + st.chunk.replace("ms", " ms") + " chunks, mic at " + mic.rate + " Hz.");
    lock(false);
  }

  $("mic").addEventListener("click", async () => {
    if (st.mic) return stopMic();
    if (st.busy) return;
    lock(true);
    try {
      const m = await model();
      reset();
      const s = (st.stream = m.createStream());
      st.mic = await Lekhan.startMic((x) => {
        meter(x);
        s.accept(x).then((t) => { $("text").textContent = t; showStats(s); }).catch((e) => status(String(e)));
        queueDraw();
      });
      $("mic").classList.add("on");
      $("micLabel").textContent = "Stop and finish";
      status("Listening. Speak " + NAMES[st.lang] + "; text appears every " + st.chunk.replace("ms", " ms") + ".");
    } catch (e) {
      st.mic = null;
      lock(false);
      const name = e && e.name;
      status(name === "NotAllowedError" ? "Microphone access was blocked. Allow it in the address bar, or try a sample." :
        name === "NotFoundError" ? "No microphone found. Try a sample or an audio file." : (e && e.message) || String(e));
    }
  });

  setLang("hi");

  /* ---------- gpt-oss dumbbells ---------- */
  const LO = 40, HI = 65, pos = (v) => ((v - LO) / (HI - LO)) * 100;
  const groups = [
    ["LoRA adapter in Unsloth, 4-bit base", [["Hindi", 45.75, 50.75], ["English", 56.25, 60.25]]],
    ["Merged model, Q8_0 GGUF in llama.cpp", [["Hindi", 49.75, 51.5], ["English", 56.25, 58.5]]],
  ];
  if ($("dumb")) $("dumb").innerHTML = groups.map(([title, rows]) => `<div><h4>${title}</h4>${rows.map(([lang, a, b]) => `
    <div class="row" title="${lang}: ${a}% base, ${b}% fine-tuned">
      <b>${lang}</b>
      <div class="track">
        <span class="span" style="left:${pos(a)}%;width:${pos(b) - pos(a)}%"></span>
        <span class="dot" style="left:${pos(a)}%"></span><span class="dot ft" style="left:${pos(b)}%"></span>
        <small style="position:absolute;top:50%;transform:translateY(-50%);right:calc(${100 - pos(a)}% + 12px);font-size:13px;white-space:nowrap;color:var(--soft)">${a}%</small>
        <small style="position:absolute;top:50%;transform:translateY(-50%);left:calc(${pos(b)}% + 12px);font-size:13px;white-space:nowrap;font-weight:600">${b}%</small>
      </div>
      <span class="gain">+${(b - a).toFixed(2).replace(/0$/, "")}</span>
    </div>`).join("")}</div>`).join("");
  const axis = document.querySelector(".axis span:nth-child(2)");
  if (axis) axis.style.cssText = "position:relative;display:block;height:18px";
  if (axis) axis.innerHTML = [40, 45, 50, 55, 60, 65].map((v) => `<em style="position:absolute;left:${pos(v)}%;transform:translateX(-50%);font-style:normal">${v}%</em>`).join("");

  /* ---------- live download counts ---------- */
  for (const el of document.querySelectorAll("[data-dl]")) {
    fetch("https://huggingface.co/api/" + el.dataset.dl)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => { if (j && typeof j.downloads === "number") el.textContent = j.downloads.toLocaleString("en-IN"); })
      .catch(() => {});
  }

  /* ---------- fade sections in as they scroll into view ---------- */
  const reveals = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
    }, { rootMargin: "0px 0px -6% 0px" });
    for (const el of reveals) io.observe(el);
  } else for (const el of reveals) el.classList.add("in");

  /* ---------- redraw on theme change ---------- */
  const retheme = () => { LUT = ramp(); drawHero(); queueDraw(); };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", retheme);
  const themeMO = new MutationObserver(retheme);
  themeMO.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}
