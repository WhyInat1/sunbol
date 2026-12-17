// Client tests against a small fake server (no models, no network).
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";

import Sunbol, {
  Sunbol as NamedSunbol,
  SunbolError,
  InvalidArgument,
  Unauthorized,
  NotFound,
  TooLarge,
  ModelUnavailable,
  ServerError,
  ConnectionError,
  TimeoutError,
  Cancelled,
  SPEED_AUTO_MESSAGE,
  SPEED_AUTO_HINT,
  checkSpeed,
} from "../dist/index.js";

const KEY = "sb-test-key";
let server;
let base;
const seen = []; // every request the fake server received
let nextReply = null; // optional one-shot override: {status, body, type}

function wav(n = 8) {
  return new Uint8Array([0x52, 0x49, 0x46, 0x46, ...new Array(n).fill(0)]);
}

before(async () => {
  server = createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const raw = Buffer.concat(chunks);
    const rec = { method: req.method, url: req.url, headers: req.headers, raw };
    if ((req.headers["content-type"] || "").startsWith("multipart/form-data")) {
      const r = new Request("http://x/", { method: "POST", headers: { "content-type": req.headers["content-type"] }, body: raw });
      const fd = await r.formData();
      rec.form = {};
      for (const [k, v] of fd.entries()) rec.form[k] = typeof v === "string" ? v : { name: v.name, size: v.size };
    } else if (raw.length && (req.headers["content-type"] || "").includes("json")) {
      rec.json = JSON.parse(raw.toString("utf8"));
    }
    seen.push(rec);

    const send = (status, body, type = "application/json") => {
      res.writeHead(status, { "content-type": type });
      res.end(typeof body === "string" || body instanceof Uint8Array ? body : JSON.stringify(body));
    };
    if (nextReply) {
      const r = nextReply;
      nextReply = null;
      if (r.delayMs) await new Promise((ok) => setTimeout(ok, r.delayMs));
      return send(r.status, r.body, r.type);
    }
    if (req.url === "/health") return send(200, { status: "ok" });
    if (req.headers.authorization !== `Bearer ${KEY}`) {
      return send(401, { error: { code: "UNAUTHORIZED", message: "missing or wrong API key", hint: "use the key sunbol serve printed", param: null, type: "auth" } });
    }
    if (req.url === "/v1/models") return send(200, { object: "list", data: [{ id: "sunbol", object: "model" }] });
    if (req.url === "/v1/audio/transcriptions") {
      if (rec.form?.response_format === "text") return send(200, "namaste", "text/plain");
      return send(200, {
        text: "ನಮಸ್ಕಾರ",
        language: rec.form?.language === "auto" || !rec.form?.language ? "kn" : rec.form.language,
        language_confidence: 0.97,
        segments: [{ start: 0, end: 1.2, text: "ನಮಸ್ಕಾರ" }],
        warnings: [],
        speed: { value: null, kind: null, source: "off" },
      });
    }
    if (req.url === "/v1/audio/speech") {
      res.writeHead(200, {
        "content-type": "audio/wav",
        "x-sunbol-synthetic": "true",
        "x-sunbol-language": rec.json?.language ?? "",
        "x-sunbol-voice": "af_heart",
        "x-sunbol-warnings": JSON.stringify(["normalised_numbers"]),
      });
      return res.end(wav());
    }
    return send(404, { error: { code: "NOT_FOUND", message: "no such route" } });
  });
  await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
  base = `http://127.0.0.1:${server.address().port}/v1`;
});

after(() => new Promise((ok) => server.close(ok)));

const client = () => new Sunbol({ baseURL: base, apiKey: KEY });

test("default and named exports are the same class", () => {
  assert.equal(Sunbol, NamedSunbol);
  assert.equal(new Sunbol().baseURL, "http://127.0.0.1:8000/v1");
  assert.equal(new Sunbol({ baseURL: "http://h:1/v1///" }).baseURL, "http://h:1/v1");
});

test("transcribe uploads multipart with the key and returns the typed result", async () => {
  seen.length = 0;
  const r = await client().transcribe(wav(), { language: "kn", script: "native", filename: "call.wav" });
  assert.equal(r.text, "ನಮಸ್ಕಾರ");
  assert.equal(r.language, "kn");
  assert.equal(r.language_confidence, 0.97);
  assert.deepEqual(r.warnings, []);
  const req = seen.at(-1);
  assert.equal(req.method, "POST");
  assert.equal(req.url, "/v1/audio/transcriptions");
  assert.equal(req.headers.authorization, `Bearer ${KEY}`);
  assert.equal(req.form.language, "kn");
  assert.equal(req.form.script, "native");
  assert.equal(req.form.model, "sunbol");
  assert.equal(req.form.file.name, "call.wav");
  assert.equal(req.form.file.size, 12);
  assert.equal("speed" in req.form, false, "speed is not sent unless given");
});

test("OpenAI-style namespaces work the same way", async () => {
  const r = await client().audio.transcriptions.create({ file: new Blob([wav()]), language: "auto" });
  assert.equal(r.language, "kn");
  const m = await client().models.list();
  assert.deepEqual(m.data.map((x) => x.id), ["sunbol"]);
  const s = await client().audio.speech.create({ input: "नमस्ते", language: "hi" });
  assert.equal(new Uint8Array(s.audio)[0], 0x52);
});

test("accepts Blob, ArrayBuffer, Uint8Array and a typed-array view", async () => {
  const bytes = wav();
  for (const f of [new Blob([bytes]), bytes.buffer.slice(0), bytes, new Uint8Array(bytes.buffer, 4, 8)]) {
    seen.length = 0;
    await client().transcribe(f);
    assert.equal(seen.length, 1);
  }
  assert.equal(seen.at(-1).form.file.size, 8);
});

test('speed "auto" is refused before anything is sent, in every spelling', async () => {
  for (const v of ["auto", "AUTO", " Auto ", "a u t o"]) {
    seen.length = 0;
    await assert.rejects(
      client().transcribe(wav(), { speed: v }),
      (e) => {
        assert.ok(e instanceof InvalidArgument);
        assert.ok(e instanceof SunbolError);
        assert.equal(e.code, "INVALID_ARGUMENT");
        assert.equal(e.param, "speed");
        assert.equal(e.hint, SPEED_AUTO_HINT);
        assert.equal(e.message, `${SPEED_AUTO_MESSAGE} (${SPEED_AUTO_HINT})`);
        assert.equal(String(e), `error [INVALID_ARGUMENT]: ${SPEED_AUTO_MESSAGE} (${SPEED_AUTO_HINT})`);
        return true;
      },
    );
    assert.equal(seen.length, 0, "no request reached the server");
  }
});

test("speed must be off or a number from 1 to 10", async () => {
  assert.equal(checkSpeed(undefined), null);
  assert.equal(checkSpeed("off"), "off");
  assert.equal(checkSpeed(" OFF "), "off");
  assert.equal(checkSpeed(1), "1");
  assert.equal(checkSpeed(2.5), "2.5");
  assert.equal(checkSpeed("3"), "3");
  assert.equal(checkSpeed(10), "10");
  for (const bad of [0, 0.5, 11, -2, NaN, Infinity, "fast", true, {}]) {
    seen.length = 0;
    await assert.rejects(client().transcribe(wav(), { speed: bad }), InvalidArgument);
    assert.equal(seen.length, 0);
  }
  await client().transcribe(wav(), { speed: 2, speed_kind: "resampled" });
  assert.equal(seen.at(-1).form.speed, "2");
  assert.equal(seen.at(-1).form.speed_kind, "resampled");
  await client().transcribe(wav(), { speed: "off" });
  assert.equal(seen.at(-1).form.speed, "off");
});

test("response_format text returns the text", async () => {
  const r = await client().transcribe(wav(), { response_format: "text" });
  assert.equal(r.text, "namaste");
  assert.deepEqual(r.warnings, []);
});

test("speak posts JSON and returns WAV bytes", async () => {
  seen.length = 0;
  const s = await client().speak("₹2,50,000", { language: "hi", voice: "studio" });
  assert.equal(s.contentType, "audio/wav");
  assert.ok(s.audio.byteLength > 4);
  assert.equal(s.synthetic, true, "the AI-generated mark is exposed");
  assert.equal(s.language, "hi");
  assert.equal(s.voice, "af_heart");
  assert.deepEqual(s.warningCodes, ["normalised_numbers"]);
  assert.deepEqual(seen.at(-1).json, { model: "sunbol", input: "₹2,50,000", voice: "studio", language: "hi", response_format: "wav" });
});

test("speak refuses empty text and a missing language without a request", async () => {
  seen.length = 0;
  await assert.rejects(client().speak("   ", { language: "hi" }), (e) => e instanceof InvalidArgument && e.param === "input");
  await assert.rejects(client().speak("hi", { language: "" }), (e) => e instanceof InvalidArgument && e.param === "language");
  await assert.rejects(client().transcribe(undefined), (e) => e instanceof InvalidArgument && e.param === "file");
  await assert.rejects(client().transcribe("call.mp3"), (e) => e instanceof InvalidArgument && e.param === "file");
  assert.equal(seen.length, 0);
});

test("server errors become typed errors with code, hint, param and status", async () => {
  const cases = [
    [400, { error: { code: "INVALID_ARGUMENT", message: "bad language", hint: "use a code such as hi", param: "language", type: "invalid_request_error" } }, InvalidArgument, "INVALID_ARGUMENT"],
    [404, { error: { code: "NOT_FOUND", message: "no such voice" } }, NotFound, "NOT_FOUND"],
    [413, { error: { code: "TOO_LARGE", message: "file over 25 MB" } }, TooLarge, "TOO_LARGE"],
    [503, { error: { code: "MODEL_UNAVAILABLE", message: "Kannada model not installed", hint: "see Status in the README" } }, ModelUnavailable, "MODEL_UNAVAILABLE"],
    [503, "", ModelUnavailable, "MODEL_UNAVAILABLE"],
    [500, "<html>boom</html>", ServerError, "SERVER"],
    [418, { error: { code: "SOMETHING_NEW", message: "new code" } }, SunbolError, "SOMETHING_NEW"],
  ];
  for (const [status, body, Cls, code] of cases) {
    nextReply = { status, body, type: typeof body === "string" ? "text/html" : "application/json" };
    await assert.rejects(client().transcribe(wav()), (e) => {
      assert.ok(e instanceof Cls, `${status} -> ${Cls.name}, got ${e.constructor.name}`);
      assert.equal(e.code, code);
      assert.equal(e.status, status);
      if (typeof body === "object") {
        assert.equal(e.message, body.error.message);
        assert.equal(e.hint, body.error.hint ?? null);
        assert.equal(e.param, body.error.param ?? null);
      }
      return true;
    });
  }
});

test("a wrong key gives Unauthorized", async () => {
  const bad = new Sunbol({ baseURL: base, apiKey: "wrong" });
  await assert.rejects(bad.models.list(), (e) => e instanceof Unauthorized && e.status === 401 && e.hint === "use the key sunbol serve printed");
  const none = new Sunbol({ baseURL: base });
  await assert.rejects(none.speak("x", { language: "en" }), Unauthorized);
});

test("health reports ok, and starting while models load", async () => {
  assert.deepEqual(await client().health(), { status: "ok" });
  nextReply = { status: 503, body: { status: "starting" } };
  assert.deepEqual(await client().health(), { status: "starting" });
  nextReply = { status: 500, body: "nope", type: "text/plain" };
  await assert.rejects(client().health(), ServerError);
});

test("a JSON endpoint that answers non-JSON is an error, not a silent value", async () => {
  nextReply = { status: 200, body: "<html></html>", type: "text/html" };
  await assert.rejects(client().models.list(), (e) => e instanceof SunbolError && e.code === "SERVER");
});

test("no server gives ConnectionError", async () => {
  const s = createServer();
  await new Promise((ok) => s.listen(0, "127.0.0.1", ok));
  const port = s.address().port;
  await new Promise((ok) => s.close(ok));
  const c = new Sunbol({ baseURL: `http://127.0.0.1:${port}/v1` });
  await assert.rejects(c.health(), (e) => e instanceof ConnectionError && e.code === "CONNECTION" && /sunbol serve/.test(e.hint));
});

test("timeout and cancel are told apart", async () => {
  nextReply = { status: 200, body: { status: "ok" }, delayMs: 300 };
  await assert.rejects(client().health({ timeoutMs: 50 }), (e) => e instanceof TimeoutError && e.code === "TIMEOUT");
  await new Promise((ok) => setTimeout(ok, 300));
  const ctrl = new AbortController();
  nextReply = { status: 200, body: { status: "ok" }, delayMs: 300 };
  const p = client().health({ signal: ctrl.signal });
  setTimeout(() => ctrl.abort(), 20);
  await assert.rejects(p, (e) => e instanceof Cancelled && e.code === "CANCELLED");
  await new Promise((ok) => setTimeout(ok, 300));
  const pre = new AbortController();
  pre.abort();
  await assert.rejects(client().health({ signal: pre.signal }), Cancelled);
});

test("custom fetch and headers are used", async () => {
  const calls = [];
  const fake = async (url, init) => {
    calls.push({ url, init });
    return new Response(JSON.stringify({ object: "list", data: [] }), { status: 200, headers: { "content-type": "application/json" } });
  };
  const c = new Sunbol({ baseURL: "http://example.invalid/v1", apiKey: "k", fetch: fake, headers: { "x-app": "demo" } });
  await c.models.list();
  assert.equal(calls[0].url, "http://example.invalid/v1/models");
  assert.equal(calls[0].init.headers.authorization, "Bearer k");
  assert.equal(calls[0].init.headers["x-app"], "demo");
});

test("the default fetch is called unbound (browsers throw Illegal invocation otherwise)", async () => {
  const real = globalThis.fetch;
  globalThis.fetch = function (url, init) {
    if (this !== undefined && this !== globalThis) throw new TypeError("Illegal invocation");
    return real(url, init);
  };
  try {
    const c = new Sunbol({ baseURL: base, apiKey: KEY });
    assert.deepEqual(await c.health(), { status: "ok" });
  } finally {
    globalThis.fetch = real;
  }
});

test("synthetic is false when the server does not mark the audio", async () => {
  const fake = async () => new Response(new Uint8Array([1, 2]), { status: 200, headers: { "content-type": "audio/wav", "x-sunbol-warnings": "not json" } });
  const c = new Sunbol({ baseURL: "http://example.invalid/v1", fetch: fake });
  const s = await c.speak("x", { language: "en" });
  assert.equal(s.synthetic, false);
  assert.equal(s.language, null);
  assert.deepEqual(s.warningCodes, []);
});
