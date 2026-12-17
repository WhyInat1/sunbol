// Sunbol demo page. Talks to the Space's own server through the sunbol JS client.
// All text from the server or from files goes in with textContent, never innerHTML.
import { Sunbol, SunbolError } from "./vendor/sunbol/index.js";

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024; // the server's body limit
const MAX_RECORD_SECONDS = 120;
const SEND_AS_IS = new Set(["wav", "mp3", "flac", "ogg", "opus"]);
const VOICE_LABELS = { light: "Light voice (faster)", studio: "Studio voice (slower)" };
const FALLBACK_CONFIG = { languages: ["en"], voices: ["light"] };
const SAMPLES = {
  en: "Your payment of ₹2,50,000 is complete. Your OTP is 4 8 2 9.",
  hi: "आपका ₹2,50,000 का भुगतान हो गया है।",
};
const NO_SPEECH_CODES = new Set(["no_speech", "silence"]);
const NO_SPEECH_ADVICE =
  "Try again closer to the microphone, in a quieter place, and speak for at least a second or two.";

const $ = (id) => document.getElementById(id);
const el = {
  ready: $("ready"),
  readyText: $("ready-text"),
  sttLang: $("stt-lang"),
  record: $("record"),
  recordLabel: $("record-label"),
  recordSr: $("record-sr"),
  timer: $("timer"),
  file: $("file"),
  sttStatus: $("stt-status"),
  output: $("output"),
  meta: $("result-meta"),
  detected: $("detected"),
  copy: $("copy"),
  choice: $("choice"),
  warnings: $("warnings"),
  ttsText: $("tts-text"),
  ttsLang: $("tts-lang"),
  ttsVoice: $("tts-voice"),
  ttsVoiceField: $("tts-voice-field"),
  aiLabel: $("ai-label"),
  speak: $("speak"),
  ttsStatus: $("tts-status"),
  player: $("player"),
};

const base = new URL("./v1", document.baseURI).href;
const sb = new Sunbol({ baseURL: base, timeoutMs: 15 * 60 * 1000 });

const state = {
  ready: false,
  busy: false,
  speaking: false,
  langs: new Map(),
  config: FALLBACK_CONFIG,
  lastAudio: null,
  lastResultLang: null,
  ttsTouched: false,
  audioUrl: null,
  rec: null,
};

// ---------- small helpers ----------

function setStatus(node, text, { error = false, hint = null } = {}) {
  node.textContent = text || "";
  node.classList.toggle("is-error", Boolean(error));
  node.setAttribute("role", error ? "alert" : "status");
  if (hint) {
    const h = document.createElement("span");
    h.className = "hint";
    h.textContent = hint;
    node.append(h);
  }
}

function showError(node, err) {
  if (err instanceof SunbolError) {
    setStatus(node, err.message, { error: true, hint: err.hint });
  } else {
    setStatus(node, "Something went wrong on this page.", {
      error: true,
      hint: err && err.message ? String(err.message) : null,
    });
  }
}

function langName(code) {
  const l = state.langs.get(code);
  return l ? l.name : code;
}

function syncControls() {
  const canListen = state.ready && !state.busy;
  const recording = Boolean(state.rec);
  el.record.disabled = !(canListen || recording);
  el.file.disabled = !canListen || recording;
  el.sttLang.disabled = state.busy || recording;
  for (const b of el.choice.querySelectorAll("button")) b.disabled = !canListen || recording;
  el.speak.disabled = !state.ready || state.speaking;
}

// ---------- getting ready ----------

let pollDelay = 2000;
async function checkHealth() {
  try {
    const h = await sb.health({ timeoutMs: 8000 });
    if (h.status === "ok") {
      state.ready = true;
      el.ready.hidden = true;
      syncControls();
      return;
    }
    el.ready.classList.remove("is-error");
    el.readyText.textContent =
      "Getting ready. The speech models are loading, which can take a minute the first time.";
    pollDelay = 3000;
  } catch (err) {
    el.ready.classList.add("is-error");
    el.readyText.textContent =
      "Can't reach the demo server right now. It may be restarting; this page keeps trying on its own.";
    pollDelay = Math.min(pollDelay * 1.5, 15000);
  }
  state.ready = false;
  el.ready.hidden = false;
  syncControls();
  setTimeout(checkHealth, pollDelay);
}

// ---------- languages (space-config.json is the one source of what this demo offers) ----------

async function fetchJson(url) {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
}

function cleanConfig(c) {
  const langs = Array.isArray(c && c.languages) ? c.languages.filter((x) => typeof x === "string" && x) : [];
  const voices = Array.isArray(c && c.voices) ? c.voices.filter((x) => typeof x === "string" && VOICE_LABELS[x]) : [];
  return langs.length && voices.length ? { languages: langs, voices } : FALLBACK_CONFIG;
}

async function loadLanguages() {
  try {
    state.config = cleanConfig(await fetchJson("space-config.json"));
  } catch {
    state.config = FALLBACK_CONFIG; // English only: never offer more than the demo can do
  }
  let table = [];
  try {
    table = (await fetchJson("languages.json")).languages || [];
  } catch {
    table = [];
  }
  const byCode = new Map(table.map((l) => [l.code, l]));
  const offered = state.config.languages.map(
    (code) => byCode.get(code) || { code, name: code === "en" ? "English" : code, native: "", dir: "ltr", tts: {} },
  );

  el.sttLang.replaceChildren();
  if (offered.length > 1) el.sttLang.append(new Option("Detect automatically", "auto"));
  el.ttsLang.replaceChildren();
  for (const l of offered) {
    state.langs.set(l.code, l);
    const label = l.native && l.native !== l.name ? `${l.name} (${l.native})` : l.name;
    el.sttLang.append(new Option(label, l.code));
    el.ttsLang.append(new Option(label, l.code));
  }
  el.sttLang.selectedIndex = 0;
  el.ttsLang.value = state.config.languages[0];

  el.ttsVoice.replaceChildren(...state.config.voices.map((v) => new Option(VOICE_LABELS[v], v)));
  el.ttsVoiceField.hidden = state.config.voices.length < 2;
  onTtsLangChange();
}

function offersHindiUrduChoice() {
  return state.config.languages.includes("hi") && state.config.languages.includes("ur");
}

// ---------- results ----------

function setPlaceholder(text, advice = null) {
  el.output.replaceChildren();
  el.output.removeAttribute("lang");
  el.output.dir = "ltr";
  const p = document.createElement("span");
  p.className = "placeholder";
  p.dir = "ltr";
  p.lang = "en";
  p.textContent = text;
  el.output.append(p);
  if (advice) {
    const a = document.createElement("span");
    a.className = "advice";
    a.dir = "ltr";
    a.lang = "en";
    a.textContent = advice;
    el.output.append(a);
  }
}

function clearResult() {
  setPlaceholder("Your text will appear here.");
  el.meta.hidden = true;
  el.choice.hidden = true;
  el.warnings.hidden = true;
  el.warnings.replaceChildren();
}

function showResult(r, pinned) {
  const text = (r.text || "").trim();
  const warnings = Array.isArray(r.warnings) ? r.warnings : [];
  const noSpeech = warnings.some((w) => NO_SPEECH_CODES.has(w && w.code));
  const lang = r.language || null;
  state.lastResultLang = lang;

  if (text) {
    el.output.replaceChildren(document.createTextNode(text));
    const info = lang && state.langs.get(lang);
    el.output.dir = info && info.dir === "rtl" ? "rtl" : "auto";
    if (lang) el.output.lang = lang;
  } else if (noSpeech) {
    setPlaceholder("No speech heard.", NO_SPEECH_ADVICE);
  } else {
    setPlaceholder("Sunbol didn't find any words in this audio.");
  }

  if (text && lang) {
    const conf = typeof r.language_confidence === "number" ? Math.round(r.language_confidence * 100) : null;
    el.detected.textContent = pinned
      ? `Written as ${langName(lang)}.`
      : conf !== null
        ? `Heard as ${langName(lang)} (${conf}% sure).`
        : `Heard as ${langName(lang)}.`;
    el.meta.hidden = false;
  } else {
    el.meta.hidden = true;
  }

  const hiUr = text && (lang === "hi" || lang === "ur") && offersHindiUrduChoice();
  el.choice.hidden = !hiUr;
  if (hiUr) {
    for (const b of el.choice.querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.dataset.lang === lang));
    }
  }

  // The no-speech advice is already in the box; don't repeat the server's version of it.
  const rest = warnings.filter((w) => w && w.message && !(noSpeech && NO_SPEECH_CODES.has(w.code)));
  el.warnings.replaceChildren(
    ...rest.map((w) => {
      const li = document.createElement("li");
      li.textContent = w.message;
      return li;
    }),
  );
  el.warnings.hidden = rest.length === 0;
}

async function transcribe(blob, filename, languageOverride = null) {
  state.lastAudio = { blob, filename };
  state.busy = true;
  syncControls();
  const language = languageOverride || el.sttLang.value || state.config.languages[0];
  setStatus(el.sttStatus, "Writing it down...");
  const started = performance.now();
  try {
    const r = await sb.transcribe(blob, { language, filename });
    showResult(r, Boolean(languageOverride) || language !== "auto");
    const secs = ((performance.now() - started) / 1000).toFixed(1);
    setStatus(el.sttStatus, `Done in ${secs} s.`);
  } catch (err) {
    clearResult();
    showError(el.sttStatus, err);
  } finally {
    state.busy = false;
    syncControls();
  }
}

// ---------- audio conversion (any browser-readable audio -> 16 kHz mono WAV) ----------

function encodeWav(samples, rate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF");
  v.setUint32(4, 36 + samples.length * 2, true);
  w(8, "WAVE");
  w(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  w(36, "data");
  v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function toWav16k(blob) {
  const bytes = await blob.arrayBuffer();
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(bytes);
  } finally {
    ctx.close();
  }
  const rate = 16000;
  const length = Math.max(1, Math.ceil(decoded.duration * rate));
  const off = new OfflineAudioContext(1, length, rate);
  const src = off.createBufferSource();
  src.buffer = decoded; // the offline context mixes channels down to mono
  src.connect(off.destination);
  src.start();
  const rendered = await off.startRendering();
  return encodeWav(rendered.getChannelData(0), rate);
}

// ---------- recording ----------

function fmtTime(s) {
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

async function startRecording() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    const name = err && err.name;
    const msg =
      name === "NotAllowedError" || name === "SecurityError"
        ? "The microphone is blocked for this page."
        : name === "NotFoundError"
          ? "No microphone was found."
          : "The microphone could not be opened.";
    setStatus(el.sttStatus, msg, { error: true, hint: "Allow the microphone and try again, or upload a file instead." });
    return;
  }
  const chunks = [];
  const mr = new MediaRecorder(stream);
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const actx = new Ctx();
  const analyser = actx.createAnalyser();
  analyser.fftSize = 1024;
  actx.createMediaStreamSource(stream).connect(analyser);
  const data = new Float32Array(analyser.fftSize);
  const t0 = performance.now();
  const rec = { mr, stream, actx, raf: 0, stopTimer: 0 };
  state.rec = rec;

  const tick = () => {
    analyser.getFloatTimeDomainData(data);
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const level = Math.min(1, Math.sqrt(sum / data.length) * 6);
    el.record.style.setProperty("--level", level.toFixed(3));
    el.timer.textContent = `${fmtTime((performance.now() - t0) / 1000)} of ${fmtTime(MAX_RECORD_SECONDS)}`;
    rec.raf = requestAnimationFrame(tick);
  };
  tick();

  mr.addEventListener("dataavailable", (e) => e.data && e.data.size && chunks.push(e.data));
  mr.addEventListener("stop", async () => {
    cancelAnimationFrame(rec.raf);
    clearTimeout(rec.stopTimer);
    stream.getTracks().forEach((t) => t.stop());
    actx.close();
    state.rec = null;
    el.record.style.setProperty("--level", "0");
    el.record.setAttribute("aria-pressed", "false");
    el.recordLabel.textContent = "Record";
    el.recordSr.textContent = "Start recording";
    el.timer.textContent = "";
    syncControls();
    const blob = new Blob(chunks, { type: mr.mimeType || "audio/webm" });
    try {
      const wav = await toWav16k(blob);
      await transcribe(wav, "recording.wav");
    } catch (err) {
      setStatus(el.sttStatus, "The recording could not be read.", { error: true, hint: "Try recording again." });
    }
  });

  mr.start();
  rec.stopTimer = setTimeout(() => mr.state !== "inactive" && mr.stop(), MAX_RECORD_SECONDS * 1000);
  el.record.setAttribute("aria-pressed", "true");
  el.recordLabel.textContent = "Stop";
  el.recordSr.textContent = "Stop recording";
  setStatus(el.sttStatus, "Listening. Press stop when you're done.");
  syncControls();
}

el.record.addEventListener("click", () => {
  if (state.rec) {
    if (state.rec.mr.state !== "inactive") state.rec.mr.stop();
    return;
  }
  if (!state.ready || state.busy) return;
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    setStatus(el.sttStatus, "This browser can't record audio here.", { error: true, hint: "Upload a file instead." });
    return;
  }
  startRecording();
});

// ---------- upload ----------

el.file.addEventListener("change", async () => {
  const f = el.file.files && el.file.files[0];
  el.file.value = ""; // so picking the same file again still triggers a change
  if (!f || !state.ready || state.busy) return;
  if (f.size > MAX_UPLOAD_BYTES) {
    setStatus(el.sttStatus, `This file is ${(f.size / 1048576).toFixed(1)} MB; the demo takes up to 25 MB.`, {
      error: true,
      hint: "Trim it, or run Sunbol on your own computer for long files.",
    });
    return;
  }
  const ext = (f.name.split(".").pop() || "").toLowerCase();
  if (SEND_AS_IS.has(ext)) {
    await transcribe(f, f.name);
    return;
  }
  setStatus(el.sttStatus, "Reading the file...");
  let wav;
  try {
    wav = await toWav16k(f);
  } catch {
    setStatus(el.sttStatus, "This file type can't be read here.", { error: true, hint: "Try a WAV, MP3, FLAC or OGG file." });
    return;
  }
  await transcribe(wav, `${f.name.replace(/\.[^.]*$/, "") || "audio"}.wav`);
});

// ---------- Hindi / Urdu choice ----------

for (const b of el.choice.querySelectorAll("button")) {
  b.addEventListener("click", () => {
    if (!state.lastAudio || state.busy || !state.ready) return;
    transcribe(state.lastAudio.blob, state.lastAudio.filename, b.dataset.lang);
  });
}

// ---------- copy ----------

el.copy.addEventListener("click", async () => {
  const text = el.output.textContent || "";
  try {
    await navigator.clipboard.writeText(text);
    setStatus(el.sttStatus, "Copied.");
  } catch {
    const r = document.createRange();
    r.selectNodeContents(el.output);
    const sel = getSelection();
    sel.removeAllRanges();
    sel.addRange(r);
    setStatus(el.sttStatus, "Text selected. Press Ctrl+C or Cmd+C to copy.");
  }
});

// ---------- speak ----------

function onTtsLangChange() {
  const l = state.langs.get(el.ttsLang.value);
  const tts = (l && l.tts) || {};
  const known = Object.keys(tts).length > 0;
  for (const opt of el.ttsVoice.options) opt.disabled = known && !tts[opt.value];
  const sel = el.ttsVoice.selectedOptions[0];
  if (!sel || sel.disabled) {
    const first = [...el.ttsVoice.options].find((o) => !o.disabled);
    if (first) el.ttsVoice.value = first.value;
  }
  if (!state.ttsTouched) {
    el.ttsText.value = SAMPLES[el.ttsLang.value] || "";
  }
  el.ttsText.placeholder = `Type something in ${l ? l.name : "this language"}.`;
  el.ttsText.dir = l && l.dir === "rtl" ? "rtl" : "auto";
  el.ttsText.lang = el.ttsLang.value;
}

el.ttsLang.addEventListener("change", onTtsLangChange);
el.ttsText.addEventListener("input", () => {
  state.ttsTouched = el.ttsText.value.trim() !== "";
});

el.speak.addEventListener("click", async () => {
  const text = el.ttsText.value.trim();
  if (!text) {
    setStatus(el.ttsStatus, "Type something to read aloud first.", { error: true });
    el.ttsText.focus();
    return;
  }
  state.speaking = true;
  syncControls();
  const slow = el.ttsVoice.value === "studio";
  setStatus(
    el.ttsStatus,
    slow ? "Making the audio. The studio voice is slow on this small computer, so this can take a minute." : "Making the audio...",
  );
  try {
    const s = await sb.speak(text, { language: el.ttsLang.value, voice: el.ttsVoice.value });
    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    state.audioUrl = URL.createObjectURL(new Blob([s.audio], { type: s.contentType || "audio/wav" }));
    el.player.src = state.audioUrl;
    el.player.hidden = false;
    el.aiLabel.hidden = false; // shown whenever the player is
    el.aiLabel.dataset.marked = String(s.synthetic);
    setStatus(el.ttsStatus, "Ready. It plays below.");
    el.player.play().catch(() => setStatus(el.ttsStatus, "Ready. Press play to listen."));
  } catch (err) {
    showError(el.ttsStatus, err);
  } finally {
    state.speaking = false;
    syncControls();
  }
});

// ---------- start ----------

syncControls();
loadLanguages();
checkHealth();
