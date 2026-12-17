import {
  Cancelled,
  ConnectionError,
  InvalidArgument,
  SunbolError,
  TimeoutError,
  errorFromResponse,
} from "./errors.js";
import type {
  AudioInput,
  ClientOptions,
  Health,
  ModelList,
  RequestOptions,
  SpeechRequest,
  SpeechResult,
  Transcription,
  TranscriptionRequest,
} from "./types.js";

export const DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1";
const DEFAULT_TIMEOUT_MS = 10 * 60 * 1000;

/** Message and hint used when a caller asks Sunbol to find the speed itself. */
export const SPEED_AUTO_MESSAGE =
  'speed "auto" (Sunbol finding the speed by itself) is not in this version, because it is not yet reliable on noisy recordings. If you know how much the audio was sped up, pass that number instead, from 1 to 10: for example 2 for a recording saved at 2x';
export const SPEED_AUTO_HINT = "pass a number such as 2, or leave speed off";

/**
 * Check `speed` before anything is sent. Returns the form value to send,
 * or null when nothing needs sending. Throws InvalidArgument otherwise.
 */
export function checkSpeed(speed: unknown): string | null {
  if (speed === undefined || speed === null) return null;
  if (typeof speed === "string") {
    const s = speed.replace(/\s+/g, "").toLowerCase();
    if (s === "off" || s === "") return "off";
    if (s === "auto") {
      throw new InvalidArgument({
        code: "INVALID_ARGUMENT",
        message: `${SPEED_AUTO_MESSAGE} (${SPEED_AUTO_HINT})`,
        hint: SPEED_AUTO_HINT,
        param: "speed",
      });
    }
    const n = Number(s);
    if (s !== "" && Number.isFinite(n)) return checkSpeed(n);
  }
  if (typeof speed === "number" && Number.isFinite(speed) && speed >= 1 && speed <= 10) {
    return String(speed);
  }
  throw new InvalidArgument({
    code: "INVALID_ARGUMENT",
    message: `speed must be "off" or a number from 1 to 10, got ${JSON.stringify(speed)} (${SPEED_AUTO_HINT})`,
    hint: SPEED_AUTO_HINT,
    param: "speed",
  });
}

function toBlob(file: AudioInput): Blob {
  if (typeof Blob !== "undefined" && file instanceof Blob) return file;
  if (file instanceof ArrayBuffer) return new Blob([file]);
  if (ArrayBuffer.isView(file)) {
    const view = new Uint8Array(file.buffer, file.byteOffset, file.byteLength);
    return new Blob([view.slice()]);
  }
  throw new InvalidArgument({
    code: "INVALID_ARGUMENT",
    message: "file must be a Blob, File, ArrayBuffer or typed array",
    hint: "in Node, read the file first: new Blob([await readFile(path)])",
    param: "file",
  });
}

function trimSlash(s: string): string {
  return s.replace(/\/+$/, "");
}

/**
 * Client for a Sunbol server (`sunbol serve`) or anything that speaks the
 * same OpenAI-style audio API. It runs in browsers and in Node 18+.
 *
 * ```ts
 * const sb = new Sunbol({ apiKey: "the key sunbol serve printed" });
 * const r = await sb.transcribe(new Blob([bytes]), { language: "kn" });
 * console.log(r.text, r.language_confidence, r.warnings);
 * ```
 */
export class Sunbol {
  readonly baseURL: string;
  readonly apiKey: string | null;
  readonly timeoutMs: number;
  private readonly fetchImpl: typeof fetch;
  private readonly headers: Record<string, string>;

  /** OpenAI-style namespaces, so code written for the OpenAI client reads the same. */
  readonly audio: {
    transcriptions: { create: (req: TranscriptionRequest, opts?: RequestOptions) => Promise<Transcription> };
    speech: { create: (req: SpeechRequest, opts?: RequestOptions) => Promise<SpeechResult> };
  };
  readonly models: { list: (opts?: RequestOptions) => Promise<ModelList> };

  constructor(options: ClientOptions = {}) {
    this.baseURL = trimSlash(options.baseURL ?? DEFAULT_BASE_URL);
    this.apiKey = options.apiKey ?? null;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    // Wrap the global fetch: browsers throw "Illegal invocation" when fetch is
    // called as a method of another object.
    const f =
      options.fetch ??
      (typeof fetch === "function" ? (input: RequestInfo | URL, init?: RequestInit) => fetch(input, init) : undefined);
    if (!f) {
      throw new SunbolError({
        code: "CONNECTION",
        message: "no fetch() available in this runtime",
        hint: "use Node 18 or newer, or pass options.fetch",
      });
    }
    this.fetchImpl = f;
    this.headers = { ...(options.headers ?? {}) };
    this.audio = {
      transcriptions: { create: (req, opts) => this.createTranscription(req, opts) },
      speech: { create: (req, opts) => this.createSpeech(req, opts) },
    };
    this.models = { list: (opts) => this.listModels(opts) };
  }

  /** Speech to text. `file` is a Blob/File or raw bytes. */
  transcribe(
    file: AudioInput,
    options: Omit<TranscriptionRequest, "file"> = {},
    opts?: RequestOptions,
  ): Promise<Transcription> {
    return this.createTranscription({ ...options, file }, opts);
  }

  /** Text to speech. Resolves to WAV bytes. */
  speak(
    input: string,
    options: Omit<SpeechRequest, "input">,
    opts?: RequestOptions,
  ): Promise<SpeechResult> {
    return this.createSpeech({ ...options, input }, opts);
  }

  /** `GET /health`: `{status: "ok"}` when ready, `{status: "starting"}` while models load. */
  async health(opts?: RequestOptions): Promise<Health> {
    const root = this.baseURL.replace(/\/v1$/, "");
    const res = await this.send(`${root}/health`, { method: "GET" }, opts);
    const body = (await this.readJson(res)) as Health;
    if (!res.ok && !(body && typeof body.status === "string")) {
      throw errorFromResponse(res.status, body);
    }
    return body;
  }

  private async listModels(opts?: RequestOptions): Promise<ModelList> {
    const res = await this.send(`${this.baseURL}/models`, { method: "GET" }, opts);
    return (await this.parse(res)) as ModelList;
  }

  private async createTranscription(
    req: TranscriptionRequest,
    opts?: RequestOptions,
  ): Promise<Transcription> {
    if (!req || req.file === undefined || req.file === null) {
      throw new InvalidArgument({
        code: "INVALID_ARGUMENT",
        message: "file is required",
        hint: "pass the recording as a Blob, File or bytes",
        param: "file",
      });
    }
    // Checked first, so a refused value never uploads anything.
    const speed = checkSpeed(req.speed);
    const form = new FormData();
    form.append("file", toBlob(req.file), req.filename ?? "audio.wav");
    form.append("model", req.model ?? "sunbol");
    const fields: Record<string, string | undefined> = {
      language: req.language,
      script: req.script,
      speed: speed ?? undefined,
      speed_kind: req.speed_kind,
      response_format: req.response_format,
      ...(req.extra ?? {}),
    };
    for (const [k, v] of Object.entries(fields)) {
      if (v !== undefined && v !== null) form.append(k, String(v));
    }
    const res = await this.send(
      `${this.baseURL}/audio/transcriptions`,
      { method: "POST", body: form },
      opts,
    );
    if (req.response_format === "text") {
      if (!res.ok) throw errorFromResponse(res.status, await this.readJson(res));
      const text = await res.text();
      return { text, warnings: [] };
    }
    const body = (await this.parse(res)) as Transcription;
    if (!Array.isArray(body.warnings)) body.warnings = [];
    return body;
  }

  private async createSpeech(req: SpeechRequest, opts?: RequestOptions): Promise<SpeechResult> {
    if (!req || typeof req.input !== "string" || !req.input.trim()) {
      throw new InvalidArgument({
        code: "INVALID_ARGUMENT",
        message: "input text is empty",
        hint: "type something to read aloud",
        param: "input",
      });
    }
    if (!req.language) {
      throw new InvalidArgument({
        code: "INVALID_ARGUMENT",
        message: "language is required for speech",
        hint: 'pass a language code such as "hi" or "en"',
        param: "language",
      });
    }
    const payload = {
      model: req.model ?? "sunbol",
      input: req.input,
      voice: req.voice ?? "auto",
      language: req.language,
      response_format: req.response_format ?? "wav",
    };
    const res = await this.send(
      `${this.baseURL}/audio/speech`,
      {
        method: "POST",
        body: JSON.stringify(payload),
        headers: { "content-type": "application/json" },
      },
      opts,
    );
    if (!res.ok) throw errorFromResponse(res.status, await this.readJson(res));
    let warningCodes: string[] = [];
    const rawWarnings = res.headers.get("x-sunbol-warnings");
    if (rawWarnings) {
      try {
        const parsed: unknown = JSON.parse(rawWarnings);
        if (Array.isArray(parsed)) warningCodes = parsed.filter((x): x is string => typeof x === "string");
      } catch {
        /* not JSON: ignore */
      }
    }
    return {
      audio: await res.arrayBuffer(),
      contentType: res.headers.get("content-type") ?? "audio/wav",
      synthetic: (res.headers.get("x-sunbol-synthetic") ?? "").trim().toLowerCase() === "true",
      language: res.headers.get("x-sunbol-language"),
      voice: res.headers.get("x-sunbol-voice"),
      warningCodes,
    };
  }

  private async send(url: string, init: RequestInit, opts?: RequestOptions): Promise<Response> {
    const headers: Record<string, string> = {
      accept: "application/json",
      ...this.headers,
      ...((init.headers as Record<string, string>) ?? {}),
    };
    if (this.apiKey) headers.authorization = `Bearer ${this.apiKey}`;

    const timeoutMs = opts?.timeoutMs ?? this.timeoutMs;
    const ctrl = new AbortController();
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      ctrl.abort();
    }, timeoutMs);
    const outer = opts?.signal;
    const onAbort = () => ctrl.abort();
    if (outer) {
      if (outer.aborted) ctrl.abort();
      else outer.addEventListener("abort", onAbort, { once: true });
    }
    try {
      return await this.fetchImpl(url, { ...init, headers, signal: ctrl.signal });
    } catch (err) {
      if (timedOut) {
        throw new TimeoutError({
          code: "TIMEOUT",
          message: `no answer from the server within ${Math.round(timeoutMs / 1000)} s`,
          hint: "long audio takes longer; raise timeoutMs",
          cause: err,
        });
      }
      if (outer?.aborted) {
        throw new Cancelled({ code: "CANCELLED", message: "request cancelled", cause: err });
      }
      throw new ConnectionError({
        code: "CONNECTION",
        message: `could not reach the Sunbol server at ${url}`,
        hint: "start it with `sunbol serve`, or check baseURL",
        cause: err,
      });
    } finally {
      clearTimeout(timer);
      outer?.removeEventListener("abort", onAbort);
    }
  }

  private async readJson(res: Response): Promise<unknown> {
    const text = await res.text();
    if (!text) return null;
    try {
      return JSON.parse(text);
    } catch {
      return text;
    }
  }

  private async parse(res: Response): Promise<unknown> {
    const body = await this.readJson(res);
    if (!res.ok) throw errorFromResponse(res.status, body);
    if (body === null || typeof body !== "object") {
      throw new SunbolError({
        code: "SERVER",
        message: "the server sent a reply that is not JSON",
        hint: "check that baseURL points at a Sunbol server and ends in /v1",
        status: res.status,
      });
    }
    return body;
  }
}

export default Sunbol;
