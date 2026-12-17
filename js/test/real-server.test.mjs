// Optional tests against a real `sunbol serve`. Skipped unless SUNBOL_PYTHON
// points at a Python that has sunbol[server] installed, for example:
//   SUNBOL_PYTHON=../.venv/bin/python npm test
// The server gets a fresh SUNBOL_HOME and SUNBOL_OFFLINE=1, so nothing is
// downloaded. Transcription and speech run only with SUNBOL_REAL_MODELS=1
// (the models must already be in that cache).
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { Sunbol, InvalidArgument, Unauthorized, SPEED_AUTO_MESSAGE, SPEED_AUTO_HINT } from "../dist/index.js";

const PY = process.env.SUNBOL_PYTHON;
const skip = PY ? false : "set SUNBOL_PYTHON to run against a real sunbol serve";
const withModels = process.env.SUNBOL_REAL_MODELS === "1";

let proc;
let home;
let base;
let key = process.env.SUNBOL_API_KEY || null;
let log = "";

async function freePort() {
  const s = createServer();
  await new Promise((ok) => s.listen(0, "127.0.0.1", ok));
  const p = s.address().port;
  await new Promise((ok) => s.close(ok));
  return p;
}

/** Look for the key file `sunbol serve` wrote under SUNBOL_HOME. */
function findKey(dir, depth = 0) {
  if (depth > 3) return null;
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    const st = statSync(p);
    if (st.isDirectory()) {
      const k = findKey(p, depth + 1);
      if (k) return k;
    } else if (/key/i.test(name) && st.size > 8 && st.size < 512) {
      return readFileSync(p, "utf8").trim();
    }
  }
  return null;
}

function silenceWav(seconds = 1, rate = 16000) {
  const n = seconds * rate;
  const b = Buffer.alloc(44 + n * 2);
  b.write("RIFF", 0); b.writeUInt32LE(36 + n * 2, 4); b.write("WAVE", 8);
  b.write("fmt ", 12); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22);
  b.writeUInt32LE(rate, 24); b.writeUInt32LE(rate * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34);
  b.write("data", 36); b.writeUInt32LE(n * 2, 40);
  return new Uint8Array(b);
}

before(async () => {
  if (skip) return;
  home = mkdtempSync(join(tmpdir(), "sunbol-js-"));
  const port = await freePort();
  base = `http://127.0.0.1:${port}/v1`;
  const env = { ...process.env, SUNBOL_HOME: process.env.SUNBOL_HOME_FOR_TESTS || home };
  if (!withModels) env.SUNBOL_OFFLINE = "1";
  proc = spawn(PY, ["-m", "sunbol", "serve", "--host", "127.0.0.1", "--port", String(port)], { env, stdio: ["ignore", "pipe", "pipe"] });
  proc.stdout.on("data", (d) => (log += d));
  proc.stderr.on("data", (d) => (log += d));
  const c = new Sunbol({ baseURL: base, timeoutMs: 2000 });
  const deadline = Date.now() + 60_000;
  for (;;) {
    try {
      const h = await c.health();
      if (h.status === "ok" || h.status === "starting") break;
    } catch {
      /* not up yet */
    }
    if (proc.exitCode !== null) throw new Error(`sunbol serve exited early:\n${log}`);
    if (Date.now() > deadline) throw new Error(`sunbol serve did not start in 60 s:\n${log}`);
    await new Promise((ok) => setTimeout(ok, 300));
  }
  key ??= findKey(env.SUNBOL_HOME);
});

after(() => {
  if (proc && proc.exitCode === null) proc.kill("SIGTERM");
  if (home) rmSync(home, { recursive: true, force: true });
});

test("real server: health answers", { skip }, async () => {
  const h = await new Sunbol({ baseURL: base }).health();
  assert.ok(["ok", "starting"].includes(h.status));
});

test("real server: a missing key is refused with 401", { skip }, async () => {
  if (!key) return; // a server with no key accepts anything on loopback
  await assert.rejects(new Sunbol({ baseURL: base, apiKey: "wrong" }).models.list(), Unauthorized);
});

test("real server: models list", { skip }, async () => {
  const m = await new Sunbol({ baseURL: base, apiKey: key }).models.list();
  assert.ok(Array.isArray(m.data));
});

test('real server: HTTP refuses speed "auto" with the same words', { skip }, async () => {
  // Sent with raw fetch: the client would refuse it before sending.
  const fd = new FormData();
  fd.append("file", new Blob([silenceWav()]), "s.wav");
  fd.append("model", "sunbol");
  fd.append("speed", "auto");
  const res = await fetch(`${base}/audio/transcriptions`, {
    method: "POST",
    body: fd,
    headers: key ? { authorization: `Bearer ${key}` } : {},
  });
  assert.equal(res.status, 400);
  const body = await res.json();
  assert.equal(body.error.code, "INVALID_ARGUMENT");
  assert.equal(body.error.param, "speed");
  assert.equal(body.error.hint, SPEED_AUTO_HINT);
  assert.equal(body.error.message, `${SPEED_AUTO_MESSAGE} (${SPEED_AUTO_HINT})`);
  await assert.rejects(new Sunbol({ baseURL: base, apiKey: key }).transcribe(silenceWav(), { speed: "auto" }), InvalidArgument);
});

test("real server: one second of silence gives no words", { skip: skip || (withModels ? false : "set SUNBOL_REAL_MODELS=1") }, async () => {
  const r = await new Sunbol({ baseURL: base, apiKey: key }).transcribe(silenceWav(), { language: "en" });
  assert.equal(r.text.trim(), "");
  assert.ok(r.warnings.some((w) => ["no_speech", "silence"].includes(w.code)));
});

test("real server: English speech comes back as WAV", { skip: skip || (withModels ? false : "set SUNBOL_REAL_MODELS=1") }, async () => {
  const s = await new Sunbol({ baseURL: base, apiKey: key }).speak("Hello from Sunbol.", { language: "en" });
  assert.equal(new TextDecoder().decode(new Uint8Array(s.audio, 0, 4)), "RIFF");
  assert.equal(s.synthetic, true);
});
