import type {
  AnalyzeRequest,
  AnalyzeResponse,
  ErrorResponse,
  HealthResponse,
  PapersResponse,
  PublicConfigResponse,
  ReadinessResponse,
  ScopeUpdateResponse,
  SearchRequest,
  SearchResponse,
  SessionResponse,
  SessionStateResponse,
  TurnsResponse,
  UploadProgress,
  UploadResponse,
} from './types';

export const DEFAULT_TIMEOUT_MS = 180_000;
export const FAST_TIMEOUT_MS = 15_000;

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;
  readonly isAborted: boolean;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId: string | null = null,
    isAborted = false,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.isAborted = isAborted;
  }
}

export function isAbortError(err: unknown): boolean {
  return (
    (err instanceof ApiError && err.isAborted) ||
    (err instanceof DOMException && err.name === 'AbortError')
  );
}

export function resolveApiBaseUrl(raw?: string): string {
  const value = (raw ?? import.meta.env.VITE_API_BASE_URL ?? '').trim();
  if (!value) {
    return '';
  }
  return value.replace(/\/+$/, '');
}

interface RequestOptions {
  sessionId?: string;
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
}

export interface UploadOptions {
  signal?: AbortSignal;
  onProgress?: (progress: UploadProgress) => void;
  timeoutMs?: number;
}

function parseErrorPayload(
  status: number,
  rawText: string,
  headerReqId: string | null,
): ApiError {
  let code = 'API_ERROR';
  let message = `Request failed (HTTP ${status}).`;
  let requestId = headerReqId;

  if (rawText) {
    try {
      const parsed = JSON.parse(rawText) as Partial<ErrorResponse>;
      if (parsed && typeof parsed === 'object' && parsed.error) {
        if (typeof parsed.error.code === 'string' && parsed.error.code) {
          code = parsed.error.code;
        }
        if (typeof parsed.error.message === 'string' && parsed.error.message) {
          message = parsed.error.message;
        }
        if (typeof parsed.error.request_id === 'string' && parsed.error.request_id) {
          requestId = parsed.error.request_id;
        }
      }
    } catch {
      // Keep sanitized fallback message when response body is not JSON.
    }
  }

  return new ApiError(status, code, message, requestId);
}

function combineSignals(
  userSignal: AbortSignal | undefined,
  timeoutMs: number,
): { signal: AbortSignal; cleanup: () => void; didTimeout: () => boolean } {
  const controller = new AbortController();
  let timedOut = false;

  const onUserAbort = () => {
    controller.abort(userSignal?.reason);
  };

  if (userSignal) {
    if (userSignal.aborted) {
      controller.abort(userSignal.reason);
    } else {
      userSignal.addEventListener('abort', onUserAbort, { once: true });
    }
  }

  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const cleanup = () => {
    window.clearTimeout(timer);
    if (userSignal) {
      userSignal.removeEventListener('abort', onUserAbort);
    }
  };

  return {
    signal: controller.signal,
    cleanup,
    didTimeout: () => timedOut,
  };
}

export class ResearchXApiClient {
  readonly baseUrl: string;
  private readonly defaultTimeoutMs: number;

  constructor(baseUrl?: string, defaultTimeoutMs = DEFAULT_TIMEOUT_MS) {
    this.baseUrl = resolveApiBaseUrl(baseUrl);
    this.defaultTimeoutMs = defaultTimeoutMs;
  }

  private url(path: string): string {
    return `${this.baseUrl}${path}`;
  }

  private async request<T>(
    method: 'GET' | 'POST' | 'PUT' | 'DELETE',
    path: string,
    options: RequestOptions = {},
  ): Promise<T> {
    const headers: Record<string, string> = {};
    if (options.sessionId) {
      headers['X-Session-Id'] = options.sessionId;
    }
    if (options.body !== undefined) {
      headers['Content-Type'] = 'application/json';
    }

    const { signal, cleanup, didTimeout } = combineSignals(
      options.signal,
      options.timeoutMs ?? this.defaultTimeoutMs,
    );

    try {
      const response = await fetch(this.url(path), {
        method,
        headers,
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        signal,
      });

      const headerReqId = response.headers.get('X-Request-ID');
      if (response.status === 204) {
        return undefined as T;
      }

      if (!response.ok) {
        const text = await response.text().catch(() => '');
        throw parseErrorPayload(response.status, text, headerReqId);
      }

      return (await response.json()) as T;
    } catch (err) {
      if (err instanceof ApiError) {
        throw err;
      }
      if (didTimeout()) {
        throw new ApiError(
          504,
          'CLIENT_TIMEOUT',
          'The backend request timed out. Retry or select fewer papers.',
        );
      }
      if (options.signal?.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        throw new ApiError(0, 'ABORTED', 'Request cancelled.', null, true);
      }
      throw new ApiError(
        503,
        'BACKEND_UNAVAILABLE',
        'Cannot reach the ResearchX API backend. Verify it is running and reachable.',
      );
    } finally {
      cleanup();
    }
  }

  health(signal?: AbortSignal): Promise<HealthResponse> {
    return this.request<HealthResponse>('GET', '/healthz', {
      signal,
      timeoutMs: FAST_TIMEOUT_MS,
    });
  }

  ready(signal?: AbortSignal): Promise<ReadinessResponse> {
    return this.request<ReadinessResponse>('GET', '/readyz', {
      signal,
      timeoutMs: FAST_TIMEOUT_MS,
    });
  }

  getConfig(signal?: AbortSignal): Promise<PublicConfigResponse> {
    return this.request<PublicConfigResponse>('GET', '/api/v1/config', {
      signal,
      timeoutMs: FAST_TIMEOUT_MS,
    });
  }

  createSession(signal?: AbortSignal): Promise<SessionResponse> {
    return this.request<SessionResponse>('POST', '/api/v1/sessions', {
      signal,
      timeoutMs: FAST_TIMEOUT_MS,
    });
  }

  getSession(sessionId: string, signal?: AbortSignal): Promise<SessionStateResponse> {
    return this.request<SessionStateResponse>(
      'GET',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}`,
      { sessionId, signal, timeoutMs: FAST_TIMEOUT_MS },
    );
  }

  deleteSession(sessionId: string, signal?: AbortSignal): Promise<void> {
    return this.request<void>(
      'DELETE',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}`,
      { sessionId, signal, timeoutMs: FAST_TIMEOUT_MS },
    );
  }

  listPapers(sessionId: string, signal?: AbortSignal): Promise<PapersResponse> {
    return this.request<PapersResponse>(
      'GET',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/papers`,
      { sessionId, signal, timeoutMs: FAST_TIMEOUT_MS },
    );
  }

  uploadPapers(
    sessionId: string,
    files: File[],
    options: UploadOptions = {},
  ): Promise<UploadResponse> {
    const formData = new FormData();
    for (const file of files) {
      formData.append('files', file, file.name);
    }

    const endpoint = this.url(`/api/v1/sessions/${encodeURIComponent(sessionId)}/papers`);
    const timeoutMs = options.timeoutMs ?? this.defaultTimeoutMs;

    return new Promise<UploadResponse>((resolve, reject) => {
      if (options.signal?.aborted) {
        reject(new ApiError(0, 'ABORTED', 'Upload cancelled.', null, true));
        return;
      }

      const xhr = new XMLHttpRequest();
      let settled = false;

      const finish = (cb: () => void) => {
        if (settled) return;
        settled = true;
        if (options.signal) {
          options.signal.removeEventListener('abort', onAbort);
        }
        cb();
      };

      const onAbort = () => {
        xhr.abort();
        finish(() => reject(new ApiError(0, 'ABORTED', 'Upload cancelled.', null, true)));
      };

      if (options.signal) {
        options.signal.addEventListener('abort', onAbort, { once: true });
      }

      xhr.open('POST', endpoint, true);
      xhr.timeout = timeoutMs;
      xhr.setRequestHeader('X-Session-Id', sessionId);

      xhr.upload.onprogress = (event) => {
        if (!options.onProgress) return;
        const percent = event.lengthComputable && event.total > 0
          ? Math.min(100, Math.round((event.loaded / event.total) * 100))
          : null;
        options.onProgress({
          loaded: event.loaded,
          total: event.total,
          percent,
        });
      };

      xhr.onload = () => {
        const reqId = xhr.getResponseHeader('X-Request-ID');
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const data = JSON.parse(xhr.responseText) as UploadResponse;
            finish(() => resolve(data));
          } catch {
            finish(() =>
              reject(
                new ApiError(
                  502,
                  'INVALID_RESPONSE',
                  'The backend returned an unreadable upload response.',
                  reqId,
                ),
              ),
            );
          }
          return;
        }
        finish(() => reject(parseErrorPayload(xhr.status, xhr.responseText, reqId)));
      };

      xhr.onerror = () => {
        finish(() =>
          reject(
            new ApiError(
              503,
              'BACKEND_UNAVAILABLE',
              'Cannot reach the ResearchX API backend. Verify it is running and reachable.',
            ),
          ),
        );
      };

      xhr.ontimeout = () => {
        finish(() =>
          reject(
            new ApiError(
              504,
              'CLIENT_TIMEOUT',
              'The upload timed out. Retry with fewer or smaller PDFs.',
            ),
          ),
        );
      };

      xhr.onabort = () => {
        finish(() => reject(new ApiError(0, 'ABORTED', 'Upload cancelled.', null, true)));
      };

      xhr.send(formData);
    });
  }

  setScope(
    sessionId: string,
    paperIds: string[],
    signal?: AbortSignal,
  ): Promise<ScopeUpdateResponse> {
    return this.request<ScopeUpdateResponse>(
      'PUT',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/scope`,
      { sessionId, body: { paper_ids: paperIds }, signal, timeoutMs: FAST_TIMEOUT_MS },
    );
  }

  clearPapers(sessionId: string, signal?: AbortSignal): Promise<void> {
    return this.request<void>(
      'DELETE',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/papers`,
      { sessionId, signal, timeoutMs: FAST_TIMEOUT_MS },
    );
  }

  listTurns(sessionId: string, signal?: AbortSignal): Promise<TurnsResponse> {
    return this.request<TurnsResponse>(
      'GET',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/turns`,
      { sessionId, signal, timeoutMs: FAST_TIMEOUT_MS },
    );
  }

  clearTurns(sessionId: string, signal?: AbortSignal): Promise<void> {
    return this.request<void>(
      'DELETE',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/turns`,
      { sessionId, signal, timeoutMs: FAST_TIMEOUT_MS },
    );
  }

  search(
    sessionId: string,
    payload: SearchRequest,
    signal?: AbortSignal,
  ): Promise<SearchResponse> {
    return this.request<SearchResponse>(
      'POST',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/search`,
      { sessionId, body: payload, signal },
    );
  }

  analyze(
    sessionId: string,
    payload: AnalyzeRequest,
    signal?: AbortSignal,
  ): Promise<AnalyzeResponse> {
    return this.request<AnalyzeResponse>(
      'POST',
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/analyze`,
      { sessionId, body: payload, signal },
    );
  }
}

export const apiClient = new ResearchXApiClient();
