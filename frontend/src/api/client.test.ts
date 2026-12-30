import { describe, expect, it, vi } from 'vitest';
import { ApiError, ResearchXApiClient, resolveApiBaseUrl } from './client';

describe('resolveApiBaseUrl', () => {
  it('strips trailing slashes and defaults to empty string for proxy mode', () => {
    expect(resolveApiBaseUrl('')).toBe('');
    expect(resolveApiBaseUrl('   ')).toBe('');
    expect(resolveApiBaseUrl('http://127.0.0.1:8000///')).toBe('http://127.0.0.1:8000');
  });
});

describe('ResearchXApiClient', () => {
  it('attaches X-Session-Id header and parses JSON responses', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ papers: [], selected_scope: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    const client = new ResearchXApiClient('http://api.test');
    const data = await client.listPapers('sess-123');
    expect(data).toEqual({ papers: [], selected_scope: [] });
    expect(fetchSpy).toHaveBeenCalledWith(
      'http://api.test/api/v1/sessions/sess-123/papers',
      expect.objectContaining({
        method: 'GET',
        headers: { 'X-Session-Id': 'sess-123' },
      }),
    );
  });

  it('parses structured backend error responses and preserves request_id', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: {
            code: 'SESSION_NOT_FOUND',
            message: 'Session was not found or has expired.',
            request_id: 'req-abc',
          },
        }),
        { status: 404, headers: { 'X-Request-ID': 'req-abc' } },
      ),
    );

    const client = new ResearchXApiClient();
    await expect(client.getSession('missing')).rejects.toMatchObject({
      name: 'ApiError',
      status: 404,
      code: 'SESSION_NOT_FOUND',
      message: 'Session was not found or has expired.',
      requestId: 'req-abc',
    });
  });

  it('propagates AbortSignal cancellation as aborted ApiError', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementationOnce(
      (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'));
          });
        }),
    );

    const client = new ResearchXApiClient();
    const controller = new AbortController();
    const promise = client.search('s1', { query: 'test' }, controller.signal);
    controller.abort();

    try {
      await promise;
      expect.fail('Expected aborted ApiError');
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      expect((err as ApiError).isAborted).toBe(true);
      expect((err as ApiError).code).toBe('ABORTED');
    }
  });

  it('reports XHR upload progress and handles cancellation', async () => {
    const progressEvents: Array<number | null> = [];
    let abortCalled = false;

    class MockXHR {
      upload = {
        onprogress: null as ((ev: ProgressEvent) => void) | null,
      };
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      ontimeout: (() => void) | null = null;
      onabort: (() => void) | null = null;
      status = 200;
      responseText = '';
      timeout = 0;
      open = vi.fn();
      setRequestHeader = vi.fn();
      getResponseHeader = vi.fn(() => 'req-up-1');
      abort = vi.fn(() => {
        abortCalled = true;
        this.onabort?.();
      });
      send = vi.fn(() => {
        this.upload.onprogress?.({
          lengthComputable: true,
          loaded: 50,
          total: 100,
        } as ProgressEvent);
        this.upload.onprogress?.({
          lengthComputable: true,
          loaded: 100,
          total: 100,
        } as ProgressEvent);
        this.responseText = JSON.stringify({
          results: [],
          papers: [],
          selected_scope: [],
          had_error: false,
        });
        this.onload?.();
      });
    }

    vi.stubGlobal('XMLHttpRequest', MockXHR);
    const client = new ResearchXApiClient('http://api.test');
    const file = new File(['%PDF-1.4 test'], 'demo.pdf', { type: 'application/pdf' });

    const resp = await client.uploadPapers('sess-1', [file], {
      onProgress: (p) => progressEvents.push(p.percent),
    });
    expect(resp.had_error).toBe(false);
    expect(progressEvents).toEqual([50, 100]);

    // Test pre-aborted upload
    const ac = new AbortController();
    ac.abort();
    await expect(
      client.uploadPapers('sess-1', [file], { signal: ac.signal }),
    ).rejects.toMatchObject({ isAborted: true });
    expect(abortCalled).toBe(false);

    vi.unstubAllGlobals();
  });
});
