/** Shapes of the Sunbol HTTP API (v0.1). Field names match the server JSON. */

/** A language code such as "hi", "kn", "ta", "en", or "auto" to detect it. */
export type LanguageCode = string;

/** How Indian-language text is written: "auto" keeps Hinglish in Roman letters. */
export type Script = "auto" | "native" | "roman";

/**
 * How much the audio was sped up. "off" (default) means normal speed.
 * A number from 1 to 10 tells Sunbol the factor, for example 2 for a
 * recording saved at 2x. Sunbol does not guess the speed in this version.
 */
export type Speed = "off" | number;

/** How the audio was sped up, when `speed` is a number. */
export type SpeedKind = "auto" | "stretched" | "resampled";

export type TranscriptionFormat = "json" | "text" | "verbose_json";

/** Audio you can upload: a Blob/File (browser or Node 20+), or raw bytes. */
export type AudioInput = Blob | ArrayBuffer | ArrayBufferView;

export interface TranscriptionRequest {
  file: AudioInput;
  /** File name sent with the upload. Helps the server pick a decoder. Default "audio.wav". */
  filename?: string;
  model?: string;
  language?: LanguageCode;
  script?: Script;
  speed?: Speed;
  speed_kind?: SpeedKind;
  response_format?: TranscriptionFormat;
  /** Extra form fields passed through unchanged. */
  extra?: Record<string, string>;
}

export interface Segment {
  start: number;
  end: number;
  text: string;
  [key: string]: unknown;
}

export interface Word {
  start: number;
  end: number;
  word: string;
  [key: string]: unknown;
}

/** A named warning, for example `no_speech` or `xlit_unavailable`. */
export interface Warning {
  code: string;
  message: string;
  [key: string]: unknown;
}

export interface SpeedInfo {
  value: number | null;
  kind: SpeedKind | string | null;
  source: "caller" | "off" | string;
}

export interface Transcription {
  text: string;
  language?: LanguageCode;
  language_confidence?: number;
  segments?: Segment[];
  words?: Word[];
  warnings: Warning[];
  speed?: SpeedInfo;
  [key: string]: unknown;
}

export type Voice = "auto" | "studio" | "light" | (string & {});

export interface SpeechRequest {
  input: string;
  language: LanguageCode;
  voice?: Voice;
  model?: string;
  response_format?: "wav";
}

export interface SpeechResult {
  /** WAV bytes. Sunbol marks them as AI-generated in the WAV metadata. */
  audio: ArrayBuffer;
  contentType: string;
  /**
   * True when the server says the audio is AI-generated speech
   * (`X-Sunbol-Synthetic: true`). Sunbol's server always sends it.
   */
  synthetic: boolean;
  /** Language the server used, from `X-Sunbol-Language`, when sent. */
  language: string | null;
  /** Voice the server used, from `X-Sunbol-Voice`, when sent. */
  voice: string | null;
  /** Warning codes from `X-Sunbol-Warnings`, when sent. */
  warningCodes: string[];
}

export interface Model {
  id: string;
  object?: string;
  owned_by?: string;
  [key: string]: unknown;
}

export interface ModelList {
  object?: string;
  data: Model[];
}

export interface Health {
  status: "ok" | "starting" | (string & {});
  [key: string]: unknown;
}

export interface ClientOptions {
  /** Server address including `/v1`. Default "http://127.0.0.1:8000/v1". */
  baseURL?: string;
  /** The key `sunbol serve` printed. Optional when the server has no key. */
  apiKey?: string | null;
  /** Per-request timeout. Default 10 minutes; long audio can take a while. */
  timeoutMs?: number;
  /** Custom fetch, for tests or older runtimes. Defaults to the global fetch. */
  fetch?: typeof fetch;
  /** Extra headers on every request. */
  headers?: Record<string, string>;
}

export interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
}
