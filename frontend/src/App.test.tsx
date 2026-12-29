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
    expect(screen.getByRole('button', { name: /Ask Gemini/i })).toBeDisabled();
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
    expect(screen.getByText(/No verified coverage for/i)).toBeInTheDocument();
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

    const cancelBtn = await screen.findByRole('button', { name: 'Cancel' });
    await user.click(cancelBtn);
    expect(await screen.findByText('Request cancelled.')).toBeInTheDocument();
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
