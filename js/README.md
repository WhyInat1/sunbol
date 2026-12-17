# sunbol (JavaScript client)

A small typed client for a Sunbol server. Sunbol turns speech into text and
text into speech for Indian languages and English, on your own computer.
This package does no speech work itself: it talks to `sunbol serve` (the
Python server) or to any server that speaks the same OpenAI-style audio API.

It runs in the browser and in Node 18 or newer, has no runtime dependencies,
and ships its own TypeScript types.

This is an alpha (`0.1.0-alpha.1`). Read the Status note in the main README
before you rely on it.

## Start the server

```sh
pip install "sunbol[server,whisper]"
sunbol serve
```

`sunbol serve` listens on `127.0.0.1:8000` and prints a local key. There is no
account and no cloud API key: the key only guards your own server.

## Use it

```sh
npm i sunbol
```

```ts
import { Sunbol } from "sunbol";
import { readFile, writeFile } from "node:fs/promises";

const sb = new Sunbol({ apiKey: "the key sunbol serve printed" });

// Speech to text
const audio = new Blob([await readFile("call.mp3")]);
const r = await sb.transcribe(audio, { language: "en", filename: "call.mp3" });
console.log(r.text, r.language, r.language_confidence);
for (const w of r.warnings) console.log(w.code, w.message);

// Text to speech (WAV bytes); the Hindi voice is experimental
const s = await sb.speak("₹2,50,000 paid", { language: "hi" });
await writeFile("paid.wav", new Uint8Array(s.audio));
console.log(s.synthetic); // true: the server marks the audio as AI-generated
```

Speech from Sunbol is AI-generated. The server marks every WAV file in its
metadata and sends the header `X-Sunbol-Synthetic: true`, which the client
exposes as `synthetic`. Do not remove the mark; see "Responsible use" in the
main README.

In a browser, pass the `File` from an `<input type="file">` or a recorded
`Blob` straight to `transcribe`.

The OpenAI-style names work too, so code written for OpenAI's audio endpoints
reads the same:

```ts
await sb.audio.transcriptions.create({ file: audio, language: "en" });
await sb.audio.speech.create({ input: "नमस्ते", language: "hi" });
await sb.models.list();
await sb.health(); // { status: "ok" } or { status: "starting" } while models load
```

## Options

| Option | Default | What it does |
|---|---|---|
| `baseURL` | `http://127.0.0.1:8000/v1` | Server address, ending in `/v1` |
| `apiKey` | none | The key `sunbol serve` printed |
| `timeoutMs` | 600000 | Per request. Long audio takes a while |
| `fetch` | global `fetch` | Your own fetch, for tests or older runtimes |
| `headers` | none | Extra headers on every request |

Transcription options: `language` (`"auto"` or a code such as `"hi"`),
`script` (`"auto"`, `"native"` or `"roman"`), `speed`, `speed_kind`,
`response_format` (`"json"`, `"text"` or `"verbose_json"`), `filename`.

Word times are off by default; with timestamps off, the server leaves out the
`words` field. To get them, pass `response_format: "verbose_json"` and
`extra: { "timestamp_granularities[]": "word" }`. Word times are approximate.
For Indian languages the first word after a pause can be marked up to about
1.2 seconds early.

`speed` is `"off"` (the default) or a number from 1 to 10 that says how much
the audio was sped up, for example `2` for a recording saved at 2x. Sunbol
does not find the speed by itself in this version; the client refuses that
request before anything is uploaded.

## Errors

Every failure is a `SunbolError` with a string `code`, a `message`, and where
it helps a `hint` and the `param` that was wrong. Subclasses let you use
`instanceof`:

| Class | `code` | When |
|---|---|---|
| `InvalidArgument` | `INVALID_ARGUMENT` | A bad value (HTTP 400) |
| `Unauthorized` | `UNAUTHORIZED` | Missing or wrong key (401) |
| `NotFound` | `NOT_FOUND` | Unknown route, model or voice (404) |
| `TooLarge` | `TOO_LARGE` | Upload over the server limit (413) |
| `ModelUnavailable` | `MODEL_UNAVAILABLE` | Model missing or still loading (503) |
| `ConnectionError` | `CONNECTION` | The server could not be reached |
| `TimeoutError` | `TIMEOUT` | No answer within `timeoutMs` |
| `Cancelled` | `CANCELLED` | Your `AbortSignal` fired |
| `ServerError` | `SERVER` | Any other server failure |

```ts
import { ModelUnavailable } from "sunbol";
try {
  await sb.transcribe(audio, { language: "ta" });
} catch (e) {
  if (e instanceof ModelUnavailable) console.log(e.message, e.hint);
  else throw e;
}
```

## Develop

```sh
npm test            # builds, then runs the tests against a fake server
SUNBOL_PYTHON=/path/to/python npm test   # also runs against a real sunbol serve
npm run check-pack  # fails while release placeholders are left
```

MIT licensed.
