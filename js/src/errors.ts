/**
 * Typed errors. Every failure from the client is a SunbolError (or a
 * subclass) with a string `code`, so callers can branch on `err.code`
 * or on `instanceof`. Codes match the Python library and the HTTP API.
 */

export type SunbolErrorCode =
  | "INVALID_ARGUMENT"
  | "UNAUTHORIZED"
  | "NOT_FOUND"
  | "TOO_LARGE"
  | "TOO_LONG"
  | "AUDIO_DECODE"
  | "MODEL_UNAVAILABLE"
  | "OFFLINE"
  | "CONNECTION"
  | "TIMEOUT"
  | "CANCELLED"
  | "SERVER"
  | (string & {});

export interface SunbolErrorInit {
  code: SunbolErrorCode;
  message: string;
  hint?: string | null;
  param?: string | null;
  status?: number | null;
  type?: string | null;
  cause?: unknown;
}

export class SunbolError extends Error {
  readonly code: SunbolErrorCode;
  readonly hint: string | null;
  readonly param: string | null;
  /** HTTP status when the error came from the server, else null. */
  readonly status: number | null;
  readonly type: string | null;

  constructor(init: SunbolErrorInit) {
    super(init.message);
    this.name = new.target.name;
    this.code = init.code;
    this.hint = init.hint ?? null;
    this.param = init.param ?? null;
    this.status = init.status ?? null;
    this.type = init.type ?? null;
    if (init.cause !== undefined) {
      (this as { cause?: unknown }).cause = init.cause;
    }
  }

  /** Same shape the CLI prints: `error [CODE]: message`. */
  override toString(): string {
    return `error [${this.code}]: ${this.message}`;
  }
}

/** A bad value was passed (HTTP 400). */
export class InvalidArgument extends SunbolError {}
/** Missing or wrong API key (HTTP 401). */
export class Unauthorized extends SunbolError {}
/** Unknown route, model or voice (HTTP 404). */
export class NotFound extends SunbolError {}
/** Upload over the server's size limit (HTTP 413). */
export class TooLarge extends SunbolError {}
/** Audio longer than the server allows. */
export class TooLong extends SunbolError {}
/** The audio could not be read. */
export class AudioDecodeError extends SunbolError {}
/** The model for this language is not available or still loading (HTTP 503). */
export class ModelUnavailable extends SunbolError {}
/** The server is in offline mode and needs a download it cannot make. */
export class Offline extends SunbolError {}
/** The server could not be reached at all. */
export class ConnectionError extends SunbolError {}
/** The request took longer than `timeoutMs`. */
export class TimeoutError extends SunbolError {}
/** The caller aborted the request. */
export class Cancelled extends SunbolError {}
/** Any other server failure (HTTP 5xx). */
export class ServerError extends SunbolError {}

const BY_CODE: Record<string, typeof SunbolError> = {
  INVALID_ARGUMENT: InvalidArgument,
  UNAUTHORIZED: Unauthorized,
  NOT_FOUND: NotFound,
  TOO_LARGE: TooLarge,
  TOO_LONG: TooLong,
  AUDIO_DECODE: AudioDecodeError,
  MODEL_UNAVAILABLE: ModelUnavailable,
  OFFLINE: Offline,
  CONNECTION: ConnectionError,
  TIMEOUT: TimeoutError,
  CANCELLED: Cancelled,
  SERVER: ServerError,
};

const BY_STATUS: Record<number, SunbolErrorCode> = {
  400: "INVALID_ARGUMENT",
  401: "UNAUTHORIZED",
  403: "UNAUTHORIZED",
  404: "NOT_FOUND",
  413: "TOO_LARGE",
  503: "MODEL_UNAVAILABLE",
};

/** Build the right subclass for a code. Unknown codes give a plain SunbolError. */
export function errorFor(init: SunbolErrorInit): SunbolError {
  const Cls = BY_CODE[init.code] ?? SunbolError;
  return new Cls(init);
}

/** Turn a non-2xx HTTP response body into a typed error. */
export function errorFromResponse(status: number, body: unknown): SunbolError {
  const e =
    body && typeof body === "object" && "error" in body
      ? ((body as { error: unknown }).error as Record<string, unknown> | null)
      : null;
  const str = (v: unknown): string | null => (typeof v === "string" && v ? v : null);
  const code =
    str(e?.code) ?? BY_STATUS[status] ?? (status >= 500 ? "SERVER" : "INVALID_ARGUMENT");
  const message =
    str(e?.message) ??
    (typeof body === "string" && body.trim() ? body.trim().slice(0, 500) : `HTTP ${status}`);
  return errorFor({
    code,
    message,
    hint: str(e?.hint),
    param: str(e?.param),
    type: str(e?.type),
    status,
  });
}
