import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { ApiError, type ResearchXApiClient } from './api/client';
import type {
  PaperDTO,
  PublicConfigResponse,
  ReadinessResponse,
  UploadResponse,
} from './api/types';
import { App } from './App';

const CONFIG: PublicConfigResponse = {
  modes: ['Ask', 'Search', 'Summarize', 'Compare', 'Research gaps'],
  analysis_tasks: {
    Ask: 'Answer the question directly.',
    Summarize: 'Summarize each paper.',
    Compare: 'Compare papers by dimension.',
    'Research gaps': 'Identify gaps and limitations.',
  },
  ranking_options: ['MiniLM-L6', 'MiniLM-L12', 'Hybrid only'],
  max_upload_bytes: 30 * 1024 * 1024,
  max_upload_request_bytes: 64 * 1024 * 1024,
  max_files_per_upload: 20,
  max_papers_per_session: 20,
  max_analysis_papers: 8,
  max_turns_per_session: 20,
  max_question_chars: 1500,
  gemini_configured: true,
  gemini_model: 'gemini-3.1-flash-lite',
};

const READINESS: ReadinessResponse = {
  status: 'ready',
  active_sessions: 1,
  max_sessions: 64,
  gemini_configured: true,
  embed_cache_exists: true,
  rank_cache_exists: true,
};

const PAPER_ATLAS: PaperDTO = {
  id: 'p-atlas',
  name: 'Atlas.pdf',
  pages: 4,
  skipped: [2],
  passages: 12,
};

const PAPER_BEACON: PaperDTO = {
  id: 'p-beacon',
  name: 'Beacon.pdf',
  pages: 3,
  skipped: [],
  passages: 8,
};

function createMockClient(
  overrides: Partial<Record<keyof ResearchXApiClient, unknown>> = {},
): ResearchXApiClient {
  return {
    baseUrl: '',
    health: vi.fn().mockResolvedValue({ status: 'ok' }),
    ready: vi.fn().mockResolvedValue(READINESS),
    getConfig: vi.fn().mockResolvedValue(CONFIG),
    createSession: vi.fn().mockResolvedValue({
      session_id: '11111111-1111-1111-1111-111111111111',
      created_at: '2026-12-29T00:00:00Z',
      expires_at: '2026-12-29T01:00:00Z',
    }),
    getSession: vi.fn().mockResolvedValue({
      session_id: '11111111-1111-1111-1111-111111111111',
      created_at: '2026-12-29T00:00:00Z',
      expires_at: '2026-12-29T01:00:00Z',
      paper_count: 0,
      selected_scope: [],
      turn_count: 0,
    }),
    deleteSession: vi.fn().mockResolvedValue(undefined),
    listPapers: vi.fn().mockResolvedValue({ papers: [], selected_scope: [] }),
    uploadPapers: vi.fn().mockResolvedValue({
      results: [
        { filename: 'Atlas.pdf', status: 'indexed', message: 'Indexed', paper: PAPER_ATLAS },
        { filename: 'Beacon.pdf', status: 'indexed', message: 'Indexed', paper: PAPER_BEACON },
      ],
      papers: [PAPER_ATLAS, PAPER_BEACON],
      selected_scope: ['p-atlas', 'p-beacon'],
      had_error: false,
    } satisfies UploadResponse),
    setScope: vi.fn().mockImplementation(async (_sid: string, paperIds: string[]) => ({
      selected_scope: paperIds,
      turns_cleared: true,
    })),
    clearPapers: vi.fn().mockResolvedValue(undefined),
    listTurns: vi.fn().mockResolvedValue({ turns: [] }),
    clearTurns: vi.fn().mockResolvedValue(undefined),
    search: vi.fn().mockResolvedValue({
      turn: {
        mode: 'Search',
        question: 'accuracy',
        results: [
          {
            paper_id: 'p-atlas',
            name: 'Atlas.pdf',
            page: 1,
            text: 'Atlas achieved 83% accuracy.',
            score: 0.912,
          },
        ],
      },
      turn_count: 1,
      warning: null,
      persisted: true,
    }),
    analyze: vi.fn().mockResolvedValue({
      turn: {
        mode: 'Compare',
        question: '',
        answer: {
          findings: [
            {
              topic: 'Accuracy',
              statement: 'Atlas achieved 83% accuracy in a single city.',
              sources: [
                {
                  name: 'Atlas.pdf',
                  page: 1,
                  quote: 'Atlas achieved 83% accuracy.',
                  passage: 'Atlas achieved 83% accuracy. Only one city was studied.',
                },
              ],
            },
          ],
          missing: ['Beacon.pdf'],
          rejected: 1,
        },
      },
      turn_count: 1,
      persisted: true,
    }),
    ...overrides,
  } as unknown as ResearchXApiClient;
}

describe('App integration', () => {
  it('renders onboarding and Gemini notice when not configured', async () => {
    const client = createMockClient({
      getConfig: vi.fn().mockResolvedValue({ ...CONFIG, gemini_configured: false }),
    });
    render(<App client={client} />);

    expect(await screen.findByText('Start with your papers')).toBeInTheDocument();
    expect(
      screen.getByText(/Set GEMINI_API_KEY in \.env and restart the backend/i),
    ).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Ask Gemini/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Browse files' })).toBeEnabled();
  });

  it('shows unreachable error and recovers on retry', async () => {
    const user = userEvent.setup();
    const getConfig = vi
      .fn()
      .mockRejectedValueOnce(
        new ApiError(503, 'BACKEND_UNAVAILABLE', 'Cannot reach the ResearchX API backend.'),
      )
      .mockResolvedValueOnce(CONFIG);
    const client = createMockClient({ getConfig });
    render(<App client={client} />);

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Cannot reach the ResearchX API backend.',
    );
    await user.click(screen.getByRole('button', { name: /Retry connection/i }));
    expect(await screen.findByText('Start with your papers')).toBeInTheDocument();
  });

  it('shows an empty search result without dropping the selected paper', async () => {
    const user = userEvent.setup();
    sessionStorage.setItem('researchx.session_id', '11111111-1111-1111-1111-111111111111');
    const client = createMockClient({
      listPapers: vi.fn().mockResolvedValue({
        papers: [PAPER_ATLAS],
        selected_scope: ['p-atlas'],
      }),
      search: vi.fn().mockResolvedValue({
        turn: { mode: 'Search', question: 'unmatched topic', results: [] },
        turn_count: 1,
      }),
    });

    render(<App client={client} />);
    await user.click(await screen.findByRole('tab', { name: 'Search' }));
    await user.type(await screen.findByRole('textbox', { name: 'Search query' }), 'unmatched topic');
    await user.click(screen.getByRole('button', { name: 'Search passages' }));

    expect(await screen.findByText(/No matching passages found/i)).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: 'Atlas.pdf' })).toBeChecked();
  });

  it('supports upload, ranking scope rules, citations, notes export, and library clear', async () => {
    const user = userEvent.setup();
    const client = createMockClient();
    render(<App client={client} />);

    await screen.findByText('Start with your papers');

    const input = document.getElementById('pdf-upload-input') as HTMLInputElement;
    const f1 = new File(['%PDF-1.4 atlas'], 'Atlas.pdf', { type: 'application/pdf' });
    const f2 = new File(['%PDF-1.4 beacon'], 'Beacon.pdf', { type: 'application/pdf' });
    const bad = new File(['not a pdf'], 'notes.txt', { type: 'text/plain' });

    await user.upload(input, [f1, f2, bad]);
    // Client-side validation rejects non-PDF before upload (userEvent respects accept,
    // so check Atlas & Beacon queued).
    await user.click(screen.getByRole('button', { name: 'Index papers' }));

    expect(await screen.findByText('No text on PDF page 2')).toBeInTheDocument();
    expect(screen.getByText('2 of 2 selected')).toBeInTheDocument();

    // Switch to Search mode -> MiniLM-L12 disabled with 2 papers
    await user.click(screen.getByRole('tab', { name: 'Search' }));
    const l12 = screen.getByRole('radio', { name: 'MiniLM-L12' });
    expect(l12).toBeDisabled();

    // Uncheck Beacon -> single paper -> MiniLM-L12 enabled
    const scopeGroup = screen.getByRole('group', { name: /Select papers/i });
    await user.click(within(scopeGroup).getByLabelText(/Beacon\.pdf/i));
    expect(l12).toBeEnabled();
    await user.click(l12);

    // Search with MiniLM-L12 and custom limit
    const limitInput = screen.getByLabelText('Max passages');
    await user.clear(limitInput);
    await user.type(limitInput, '15');
    await user.type(screen.getByPlaceholderText(/Search for a concept/i), 'accuracy');
    await user.click(screen.getByRole('button', { name: 'Search passages' }));

    expect(await screen.findByText('Atlas achieved 83% accuracy.')).toBeInTheDocument();
    expect(screen.getByText('Score 0.912')).toBeInTheDocument();
    expect(client.search).toHaveBeenCalledWith(
      '11111111-1111-1111-1111-111111111111',
      {
        query: 'accuracy',
        paper_ids: ['p-atlas'],
        ranking: 'MiniLM-L12',
        limit: 15,
      },
      expect.any(AbortSignal),
    );

    // Compare with 1 paper shows warning and disables submit
    await user.click(screen.getByRole('tab', { name: 'Compare' }));
    expect(screen.getByText('Select at least two papers to compare.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Compare papers' })).toBeDisabled();

    // Select all -> Compare succeeds and citations expand
    await user.click(screen.getByRole('button', { name: 'Select all' }));
    await user.click(screen.getByRole('button', { name: 'Compare papers' }));

    const citationBtn = await screen.findByRole('button', {
      name: /Atlas\.pdf · PDF p\. 1/i,
    });
    await user.click(citationBtn);
    expect(
      screen.getByText('Atlas achieved 83% accuracy. Only one city was studied.'),
    ).toBeInTheDocument();
    expect(screen.getByText(/No findings passed the automated checks for/i)).toBeInTheDocument();
    expect(screen.getByText(/1 finding withheld during citation review/i)).toBeInTheDocument();

    // Download notes
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    await user.click(screen.getByRole('button', { name: /Download notes/i }));
    expect(clickSpy).toHaveBeenCalledTimes(1);

    // Two-step clear library confirmation
    await user.click(screen.getByRole('button', { name: /Clear library and history/i }));
    await user.click(screen.getByRole('button', { name: /Confirm clear/i }));
    await waitFor(() => {
      expect(client.clearPapers).toHaveBeenCalledTimes(1);
    });
    expect(await screen.findByText('Start with your papers')).toBeInTheDocument();
  });

  it('recovers from SESSION_NOT_FOUND by creating a fresh session', async () => {
    const user = userEvent.setup();
    const createSession = vi
      .fn()
      .mockResolvedValueOnce({
        session_id: '11111111-1111-1111-1111-111111111111',
        created_at: '2026-12-29T00:00:00Z',
        expires_at: '2026-12-29T01:00:00Z',
      })
      .mockResolvedValueOnce({
        session_id: '22222222-2222-2222-2222-222222222222',
        created_at: '2026-12-29T00:05:00Z',
        expires_at: '2026-12-29T01:05:00Z',
      });

    const uploadPapers = vi
      .fn()
      .mockRejectedValueOnce(
        new ApiError(404, 'SESSION_NOT_FOUND', 'Session was not found or has expired.'),
      );

    const client = createMockClient({ createSession, uploadPapers });
    render(<App client={client} />);
    await screen.findByText('Start with your papers');

    const input = document.getElementById('pdf-upload-input') as HTMLInputElement;
    await user.upload(
      input,
      new File(['%PDF-1.4 atlas'], 'Atlas.pdf', { type: 'application/pdf' }),
    );
    await user.click(screen.getByRole('button', { name: 'Index papers' }));

    expect(
      await screen.findByText('Your backend session expired. Started a fresh session.'),
    ).toBeInTheDocument();
    expect(screen.getByText('Session 22222222')).toBeInTheDocument();
  });

  it('supports keyboard navigation on mode tabs and cancelling in-flight queries', async () => {
    const user = userEvent.setup();
    const search = vi.fn().mockImplementation(
      (_sid: string, _payload: unknown, signal?: AbortSignal) =>
        new Promise((_resolve, reject) => {
          signal?.addEventListener('abort', () => {
            reject(new ApiError(0, 'ABORTED', 'Request cancelled.', null, true));
          });
        }),
    );

    const client = createMockClient({
      getSession: vi.fn().mockResolvedValue({
        session_id: '11111111-1111-1111-1111-111111111111',
        created_at: '2026-12-29T00:00:00Z',
        expires_at: '2026-12-29T01:00:00Z',
        paper_count: 1,
        selected_scope: ['p-atlas'],
        turn_count: 0,
      }),
      listPapers: vi.fn().mockResolvedValue({
        papers: [PAPER_ATLAS],
        selected_scope: ['p-atlas'],
      }),
      search,
    });
    window.sessionStorage.setItem(
      'researchx.session_id',
      '11111111-1111-1111-1111-111111111111',
    );

    render(<App client={client} />);
    const askTab = await screen.findByRole('tab', { name: 'Ask' });
    askTab.focus();
    await user.keyboard('{ArrowRight}');
    expect(screen.getByRole('tab', { name: 'Search' })).toHaveAttribute(
      'aria-selected',
      'true',
    );

    await user.type(screen.getByPlaceholderText(/Search for a concept/i), 'bias');
    await user.click(screen.getByRole('button', { name: 'Search passages' }));

    const cancelBtn = await screen.findByRole('button', { name: 'Stop waiting' });
    await user.click(cancelBtn);
    expect(
      await screen.findByText(/Stopped waiting for results\./i),
    ).toBeInTheDocument();
    expect(client.listTurns).toHaveBeenCalled();
  });

  it('serializes and coalesces rapid scope toggles so final user selection wins server-side', async () => {
    const user = userEvent.setup();
    let serverScope = ['p-atlas', 'p-beacon'];
    const calls: Array<{ ids: string[]; resolve: () => void }> = [];

    const setScope = vi.fn().mockImplementation(
      (_sid: string, paperIds: string[]) =>
        new Promise((resolve) => {
          calls.push({
            ids: [...paperIds],
            resolve: () => {
              serverScope = [...paperIds];
              resolve({ selected_scope: [...paperIds], turns_cleared: true });
            },
          });
        }),
    );

    const client = createMockClient({
      getSession: vi.fn().mockResolvedValue({
        session_id: '11111111-1111-1111-1111-111111111111',
        created_at: '2026-12-29T00:00:00Z',
        expires_at: '2026-12-29T01:00:00Z',
        paper_count: 2,
        selected_scope: ['p-atlas', 'p-beacon'],
        turn_count: 1,
      }),
      listPapers: vi.fn().mockResolvedValue({
        papers: [PAPER_ATLAS, PAPER_BEACON],
        selected_scope: ['p-atlas', 'p-beacon'],
      }),
      listTurns: vi.fn().mockResolvedValue({
        turns: [{ mode: 'Search', question: 'old', results: [] }],
      }),
      setScope,
    });
    window.sessionStorage.setItem(
      'researchx.session_id',
      '11111111-1111-1111-1111-111111111111',
    );

    render(<App client={client} />);
    await screen.findByText('2 of 2 selected');

    const scopeGroup = screen.getByRole('group', { name: /Select papers/i });
    const atlasBox = within(scopeGroup).getByLabelText(/Atlas\.pdf/i);
    const beaconBox = within(scopeGroup).getByLabelText(/Beacon\.pdf/i);

    // Rapid sequence while first PUT is pending:
    // 1. Uncheck Beacon -> [Atlas] (starts PUT #1)
    await user.click(beaconBox);
    // 2. Uncheck Atlas -> [] (coalesced while PUT #1 in flight)
    await user.click(atlasBox);
    // 3. Re-check Beacon -> [Beacon] (coalesced; replaces [])
    await user.click(beaconBox);

    // Strictly ONE PUT in flight — no overlapping HTTP requests.
    expect(calls).toHaveLength(1);
    expect(calls[0].ids).toEqual(['p-atlas']);
    // Dependent submit action is disabled while scope sync is pending.
    expect(screen.getByRole('button', { name: 'Ask Gemini' })).toBeDisabled();
    expect(screen.getByText(/Updating scope…/i)).toBeInTheDocument();

    // Resolve PUT #1 ([Atlas]). Intermediate [] must be skipped; only final [Beacon] sent next.
    calls[0].resolve();
    await waitFor(() => {
      expect(calls).toHaveLength(2);
    });
    expect(calls[1].ids).toEqual(['p-beacon']);

    // Resolve PUT #2 ([Beacon]). Server and UI must converge on [Beacon], turns cleared.
    calls[1].resolve();
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Ask Gemini' })).toBeEnabled();
    });
    expect(serverScope).toEqual(['p-beacon']);
    expect(beaconBox).toBeChecked();
    expect(atlasBox).not.toBeChecked();
    expect(screen.queryByRole('heading', { name: /Evidence & history/i })).not.toBeInTheDocument();
  });

  it('reverts optimistic scope back to server-confirmed value when PUT /scope fails', async () => {
    const user = userEvent.setup();
    const client = createMockClient({
      getSession: vi.fn().mockResolvedValue({
        session_id: '11111111-1111-1111-1111-111111111111',
        created_at: '2026-12-29T00:00:00Z',
        expires_at: '2026-12-29T01:00:00Z',
        paper_count: 2,
        selected_scope: ['p-atlas', 'p-beacon'],
        turn_count: 0,
      }),
      listPapers: vi.fn().mockResolvedValue({
        papers: [PAPER_ATLAS, PAPER_BEACON],
        selected_scope: ['p-atlas', 'p-beacon'],
      }),
      setScope: vi
        .fn()
        .mockRejectedValueOnce(new ApiError(500, 'INTERNAL_ERROR', 'Scope update failed.')),
    });
    window.sessionStorage.setItem(
      'researchx.session_id',
      '11111111-1111-1111-1111-111111111111',
    );

    render(<App client={client} />);
    await screen.findByText('2 of 2 selected');

    const scopeGroup = screen.getByRole('group', { name: /Select papers/i });
    const beaconBox = within(scopeGroup).getByLabelText(/Beacon\.pdf/i);
    await user.click(beaconBox);

    expect(await screen.findByRole('alert')).toHaveTextContent('Scope update failed.');
    expect(beaconBox).toBeChecked();
    expect(screen.getByText('2 of 2 selected')).toBeInTheDocument();
  });

  it('reconciles persisted turn after user stops waiting for an in-flight search', async () => {
    const user = userEvent.setup();
    const listTurns = vi
      .fn()
      .mockResolvedValueOnce({ turns: [] })
      .mockResolvedValueOnce({
        turns: [
          {
            mode: 'Search',
            question: 'bias',
            results: [
              {
                paper_id: 'p-atlas',
                name: 'Atlas.pdf',
                page: 1,
                text: 'Persisted after client stopped waiting.',
              },
            ],
          },
        ],
      });
    const search = vi.fn().mockImplementation(
      (_sid: string, _payload: unknown, signal?: AbortSignal) =>
        new Promise((_resolve, reject) => {
          signal?.addEventListener('abort', () => {
            reject(new ApiError(0, 'ABORTED', 'Request cancelled.', null, true));
          });
        }),
    );

    const client = createMockClient({
      getSession: vi.fn().mockResolvedValue({
        session_id: '11111111-1111-1111-1111-111111111111',
        created_at: '2026-12-29T00:00:00Z',
        expires_at: '2026-12-29T01:00:00Z',
        paper_count: 1,
        selected_scope: ['p-atlas'],
        turn_count: 0,
      }),
      listPapers: vi.fn().mockResolvedValue({
        papers: [PAPER_ATLAS],
        selected_scope: ['p-atlas'],
      }),
      listTurns,
      search,
    });
    window.sessionStorage.setItem(
      'researchx.session_id',
      '11111111-1111-1111-1111-111111111111',
    );

    render(<App client={client} />);
    await user.click(await screen.findByRole('tab', { name: 'Search' }));
    await user.type(screen.getByPlaceholderText(/Search for a concept/i), 'bias');
    await user.click(screen.getByRole('button', { name: 'Search passages' }));

    await user.click(await screen.findByRole('button', { name: 'Stop waiting' }));
    expect(
      await screen.findByText(/A completed turn was already saved on the server/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText('Persisted after client stopped waiting.'),
    ).toBeInTheDocument();
  });

  it('reconciles papers and turns after upload timeout or stop waiting', async () => {
    const user = userEvent.setup();
    const listPapers = vi
      .fn()
      .mockResolvedValue({ papers: [PAPER_ATLAS], selected_scope: ['p-atlas'] });
    const listTurns = vi.fn().mockResolvedValue({ turns: [] });
    const uploadPapers = vi
      .fn()
      .mockRejectedValueOnce(
        new ApiError(504, 'CLIENT_TIMEOUT', 'The upload timed out.'),
      );

    const client = createMockClient({ listPapers, listTurns, uploadPapers });
    render(<App client={client} />);
    await screen.findByText('Start with your papers');

    const input = document.getElementById('pdf-upload-input') as HTMLInputElement;
    await user.upload(
      input,
      new File(['%PDF-1.4 atlas'], 'Atlas.pdf', { type: 'application/pdf' }),
    );
    await user.click(screen.getByRole('button', { name: 'Index papers' }));

    expect(
      await screen.findByText(/The backend finished indexing 1 new paper/i),
    ).toBeInTheDocument();
    expect(screen.getByText('Library · 1')).toBeInTheDocument();
    expect(screen.getByText('1 of 1 selected')).toBeInTheDocument();
  });

  it('reconciles persisted turn after a query client timeout', async () => {
    const user = userEvent.setup();
    const listTurns = vi
      .fn()
      .mockResolvedValueOnce({ turns: [] })
      .mockResolvedValueOnce({
        turns: [
          {
            mode: 'Search',
            question: 'timeout query',
            results: [
              {
                paper_id: 'p-atlas',
                name: 'Atlas.pdf',
                page: 1,
                text: 'Recovered turn after browser timeout.',
              },
            ],
          },
        ],
      });
    const client = createMockClient({
      getSession: vi.fn().mockResolvedValue({
        session_id: '11111111-1111-1111-1111-111111111111',
        created_at: '2026-12-29T00:00:00Z',
        expires_at: '2026-12-29T01:00:00Z',
        paper_count: 1,
        selected_scope: ['p-atlas'],
        turn_count: 0,
      }),
      listPapers: vi.fn().mockResolvedValue({
        papers: [PAPER_ATLAS],
        selected_scope: ['p-atlas'],
      }),
      listTurns,
      search: vi
        .fn()
        .mockRejectedValueOnce(
          new ApiError(504, 'CLIENT_TIMEOUT', 'The backend request timed out.'),
        ),
    });
    window.sessionStorage.setItem(
      'researchx.session_id',
      '11111111-1111-1111-1111-111111111111',
    );

    render(<App client={client} />);
    await user.click(await screen.findByRole('tab', { name: 'Search' }));
    await user.type(screen.getByPlaceholderText(/Search for a concept/i), 'timeout query');
    await user.click(screen.getByRole('button', { name: 'Search passages' }));

    expect(
      await screen.findByText(/timed out in the browser.*already saved on the server/i),
    ).toBeInTheDocument();
    expect(screen.getByText('Recovered turn after browser timeout.')).toBeInTheDocument();
  });

  it('reconciles indexed papers when user stops waiting during upload', async () => {
    const user = userEvent.setup();
    const listPapers = vi
      .fn()
      .mockResolvedValue({ papers: [PAPER_ATLAS], selected_scope: ['p-atlas'] });
    const listTurns = vi.fn().mockResolvedValue({ turns: [] });
    const uploadPapers = vi.fn().mockImplementation(
      (_sid: string, _files: File[], opts?: { signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          opts?.signal?.addEventListener('abort', () => {
            reject(new ApiError(0, 'ABORTED', 'Upload cancelled.', null, true));
          });
        }),
    );

    const client = createMockClient({ listPapers, listTurns, uploadPapers });
    render(<App client={client} />);
    await screen.findByText('Start with your papers');

    const input = document.getElementById('pdf-upload-input') as HTMLInputElement;
    await user.upload(
      input,
      new File(['%PDF-1.4 atlas'], 'Atlas.pdf', { type: 'application/pdf' }),
    );
    await user.click(screen.getByRole('button', { name: 'Index papers' }));

    await user.click(await screen.findByRole('button', { name: 'Stop waiting' }));
    expect(
      await screen.findByText(/Stopped waiting for upload\. The backend finished indexing 1 new paper/i),
    ).toBeInTheDocument();
    expect(screen.getByText('Library · 1')).toBeInTheDocument();
    expect(screen.getByText('1 of 1 selected')).toBeInTheDocument();
  });

  it('discards non-persisted stale responses with a clear notice', async () => {
    const user = userEvent.setup();
    const client = createMockClient({
      getSession: vi.fn().mockResolvedValue({
        session_id: '11111111-1111-1111-1111-111111111111',
        created_at: '2026-12-29T00:00:00Z',
        expires_at: '2026-12-29T01:00:00Z',
        paper_count: 1,
        selected_scope: ['p-atlas'],
        turn_count: 0,
      }),
      listPapers: vi.fn().mockResolvedValue({
        papers: [PAPER_ATLAS],
        selected_scope: ['p-atlas'],
      }),
      search: vi.fn().mockResolvedValue({
        turn: { mode: 'Search', question: 'stale', results: [] },
        turn_count: 0,
        warning: null,
        persisted: false,
      }),
    });
    window.sessionStorage.setItem(
      'researchx.session_id',
      '11111111-1111-1111-1111-111111111111',
    );

    render(<App client={client} />);
    await user.click(await screen.findByRole('tab', { name: 'Search' }));
    await user.type(screen.getByPlaceholderText(/Search for a concept/i), 'stale');
    await user.click(screen.getByRole('button', { name: 'Search passages' }));

    expect(
      await screen.findByText(/Results were discarded because your library or selected scope changed/i),
    ).toBeInTheDocument();
  });
});
