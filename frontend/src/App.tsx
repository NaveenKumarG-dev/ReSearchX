import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ApiError,
  apiClient,
  isAbortError,
  type ResearchXApiClient,
} from './api/client';
import type {
  PaperDTO,
  PublicConfigResponse,
  RankingOption,
  ReadinessResponse,
  TurnDTO,
  UploadFileResult,
  UploadProgress,
  WorkspaceMode,
} from './api/types';
import { Banner } from './components/Banner';
import { Composer } from './components/Composer';
import { HistoryList } from './components/HistoryList';
import { IconAlert, IconInfo, IconRefresh, IconX } from './components/Icons';
import { ModeTabs } from './components/ModeTabs';
import { Onboarding } from './components/Onboarding';
import { ScopeSelector } from './components/ScopeSelector';
import { Sidebar } from './components/Sidebar';
import {
  clearStoredSessionId,
  readStoredSessionId,
  writeStoredSessionId,
} from './lib/session';
import { getScopeIssue, resolveRanking } from './lib/validation';

interface Notice {
  level: 'info' | 'warning' | 'error';
  message: string;
}

export interface AppProps {
  client?: ResearchXApiClient;
}

function sameIdSet(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false;
  const setA = new Set(a);
  return b.every((id) => setA.has(id));
}

export function App({ client = apiClient }: AppProps) {
  const [bootState, setBootState] = useState<'loading' | 'ready' | 'error'>('loading');
  const [bootError, setBootError] = useState<string | null>(null);
  const [config, setConfig] = useState<PublicConfigResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [papers, setPapers] = useState<PaperDTO[]>([]);
  const [selectedScope, setSelectedScope] = useState<string[]>([]);
  const [turns, setTurns] = useState<TurnDTO[]>([]);

  const [mode, setMode] = useState<WorkspaceMode>('Ask');
  const [questions, setQuestions] = useState<Partial<Record<WorkspaceMode, string>>>({});
  const [ranking, setRanking] = useState<RankingOption>('MiniLM-L6');
  const [searchLimit, setSearchLimit] = useState<number>(10);

  const [notice, setNotice] = useState<Notice | null>(null);
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);
  const [importResults, setImportResults] = useState<UploadFileResult[]>([]);

  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);
  const [isBusy, setIsBusy] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const initStartedRef = useRef(false);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const queryAbortRef = useRef<AbortController | null>(null);
  const scopeSeqRef = useRef(0);
  const querySeqRef = useRef(0);

  const effectiveRanking = resolveRanking(ranking, selectedScope.length);
  const currentQuestion = questions[mode] ?? '';
  const scopeIssue = config
    ? getScopeIssue(mode, selectedScope.length, config.max_analysis_papers)
    : null;

  const cancelInFlightQuery = useCallback(() => {
    querySeqRef.current += 1;
    if (queryAbortRef.current) {
      queryAbortRef.current.abort();
      queryAbortRef.current = null;
    }
    setIsBusy(false);
    setElapsedSeconds(0);
  }, []);

  const cancelInFlightUpload = useCallback(() => {
    if (uploadAbortRef.current) {
      uploadAbortRef.current.abort();
      uploadAbortRef.current = null;
    }
    setIsUploading(false);
    setUploadProgress(null);
  }, []);

  const createFreshSession = useCallback(
    async (reason?: string) => {
      const created = await client.createSession();
      writeStoredSessionId(created.session_id);
      setSessionId(created.session_id);
      setPapers([]);
      setSelectedScope([]);
      setTurns([]);
      setImportResults([]);
      setNotice(null);
      if (reason) {
        setSessionNotice(reason);
      }
      return created.session_id;
    },
    [client],
  );

  const handleSessionExpired = useCallback(async () => {
    cancelInFlightQuery();
    cancelInFlightUpload();
    clearStoredSessionId();
    try {
      await createFreshSession('Your backend session expired. Started a fresh session.');
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.message
          : 'Failed to create a fresh session on the backend.';
      setNotice({ level: 'error', message: msg });
    }
  }, [cancelInFlightQuery, cancelInFlightUpload, createFreshSession]);

  const bootstrap = useCallback(async () => {
    setBootState('loading');
    setBootError(null);
    setNotice(null);

    try {
      const cfg = await client.getConfig();
      setConfig(cfg);
      if (!cfg.modes.includes('Ask') && cfg.modes.length > 0) {
        setMode(cfg.modes[0]);
      }

      // Best-effort readiness snapshot for configuration details.
      client.ready().then(setReadiness).catch(() => setReadiness(null));

      const stored = readStoredSessionId();
      if (stored) {
        try {
          await client.getSession(stored);
          const [paperResp, turnResp] = await Promise.all([
            client.listPapers(stored),
            client.listTurns(stored),
          ]);
          setSessionId(stored);
          setPapers(paperResp.papers);
          setSelectedScope(paperResp.selected_scope);
          setTurns(turnResp.turns);
          setBootState('ready');
          return;
        } catch (err) {
          if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
            clearStoredSessionId();
            await createFreshSession(
              'Your previous backend session expired. Started a fresh session.',
            );
            setBootState('ready');
            return;
          }
          throw err;
        }
      }

      await createFreshSession();
      setBootState('ready');
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Cannot reach the ResearchX API backend. Verify it is running.';
      setBootError(message);
      setBootState('error');
    }
  }, [client, createFreshSession]);

  useEffect(() => {
    if (initStartedRef.current) return;
    initStartedRef.current = true;
    void bootstrap();
  }, [bootstrap]);

  useEffect(() => {
    return () => {
      uploadAbortRef.current?.abort();
      queryAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!isBusy) {
      setElapsedSeconds(0);
      return;
    }
    const start = Date.now();
    const id = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - start) / 1000));
    }, 500);
    return () => window.clearInterval(id);
  }, [isBusy]);

  useEffect(() => {
    if (!mobileSidebarOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMobileSidebarOpen(false);
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [mobileSidebarOpen]);

  const handleRetryBootstrap = () => {
    initStartedRef.current = true;
    void bootstrap();
  };

  const handleNewSession = async () => {
    const oldId = sessionId;
    cancelInFlightQuery();
    cancelInFlightUpload();
    setNotice(null);
    setSessionNotice(null);
    try {
      if (oldId) {
        await client.deleteSession(oldId).catch(() => undefined);
      }
      clearStoredSessionId();
      await createFreshSession('Started a fresh isolated session.');
      client.ready().then(setReadiness).catch(() => undefined);
    } catch (err) {
      setNotice({
        level: 'error',
        message:
          err instanceof ApiError ? err.message : 'Unable to start a new session.',
      });
    }
  };

  const handleUpload = async (files: File[]): Promise<boolean> => {
    if (!sessionId || files.length === 0) return false;
    cancelInFlightQuery();
    setNotice(null);
    setImportResults([]);

    const controller = new AbortController();
    uploadAbortRef.current = controller;
    setIsUploading(true);
    setUploadProgress({ loaded: 0, total: 0, percent: 0 });

    try {
      const resp = await client.uploadPapers(sessionId, files, {
        signal: controller.signal,
        onProgress: (progress) => setUploadProgress(progress),
      });

      const prevIds = papers.map((p) => p.id);
      const nextIds = resp.papers.map((p) => p.id);
      setPapers(resp.papers);
      setSelectedScope(resp.selected_scope);
      setImportResults(resp.results);

      if (!sameIdSet(prevIds, nextIds)) {
        setTurns([]);
      }
      if (resp.had_error) {
        setNotice({
          level: 'warning',
          message:
            'One or more files could not be indexed. Check the import summary in the sidebar.',
        });
      }
      return !resp.had_error;
    } catch (err) {
      if (isAbortError(err)) {
        setNotice({
          level: 'info',
          message: 'Upload cancelled.',
        });
        return false;
      }
      if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
        await handleSessionExpired();
        return false;
      }
      setNotice({
        level: 'error',
        message: err instanceof ApiError ? err.message : 'Upload failed.',
      });
      return false;
    } finally {
      if (uploadAbortRef.current === controller) {
        uploadAbortRef.current = null;
      }
      setIsUploading(false);
      setUploadProgress(null);
    }
  };

  const handleScopeChange = async (nextIds: string[]) => {
    if (!sessionId) return;
    if (sameIdSet(nextIds, selectedScope)) return;

    const seq = ++scopeSeqRef.current;
    const prevScope = selectedScope;
    setSelectedScope(nextIds);
    setNotice(null);

    try {
      const updated = await client.setScope(sessionId, nextIds);
      if (seq !== scopeSeqRef.current) return;
      setSelectedScope(updated.selected_scope);
      if (updated.turns_cleared) {
        cancelInFlightQuery();
        setTurns([]);
      }
    } catch (err) {
      if (seq !== scopeSeqRef.current) return;
      if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
        await handleSessionExpired();
        return;
      }
      setSelectedScope(prevScope);
      setNotice({
        level: 'error',
        message: err instanceof ApiError ? err.message : 'Could not update paper scope.',
      });
    }
  };

  const handleClearLibrary = async () => {
    if (!sessionId) return;
    cancelInFlightQuery();
    setNotice(null);
    try {
      await client.clearPapers(sessionId);
      setPapers([]);
      setSelectedScope([]);
      setTurns([]);
      setImportResults([]);
      setSessionNotice(null);
    } catch (err) {
      if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
        await handleSessionExpired();
        return;
      }
      setNotice({
        level: 'error',
        message: err instanceof ApiError ? err.message : 'Could not clear the library.',
      });
    }
  };

  const handleClearTurns = async () => {
    if (!sessionId) return;
    cancelInFlightQuery();
    setNotice(null);
    try {
      await client.clearTurns(sessionId);
      setTurns([]);
    } catch (err) {
      if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
        await handleSessionExpired();
        return;
      }
      setNotice({
        level: 'error',
        message:
          err instanceof ApiError ? err.message : 'Could not clear conversation history.',
      });
    }
  };

  const handleSubmit = async () => {
    if (!sessionId || !config) return;
    const trimmed = currentQuestion.trim();

    if (mode === 'Search' && !trimmed) {
      setNotice({ level: 'warning', message: 'Enter a search term.' });
      return;
    }
    if (mode === 'Ask' && !trimmed) {
      setNotice({ level: 'warning', message: 'Enter a research question.' });
      return;
    }

    setNotice(null);
    setSessionNotice(null);
    cancelInFlightQuery();

    const controller = new AbortController();
    queryAbortRef.current = controller;
    const seq = ++querySeqRef.current;
    setIsBusy(true);

    try {
      if (mode === 'Search') {
        const resp = await client.search(
          sessionId,
          {
            query: trimmed,
            paper_ids: selectedScope,
            ranking: effectiveRanking,
            limit: searchLimit,
          },
          controller.signal,
        );
        if (seq !== querySeqRef.current) return;
        if (resp.warning) {
          setNotice({ level: 'warning', message: resp.warning });
        }
        if (resp.persisted !== false) {
          setTurns((prev) =>
            [...prev, resp.turn].slice(-config.max_turns_per_session),
          );
        } else {
          setNotice({
            level: 'info',
            message:
              'Results were discarded because your library or selected scope changed while searching.',
          });
        }
      } else {
        const resp = await client.analyze(
          sessionId,
          {
            mode,
            question: trimmed,
            paper_ids: selectedScope,
          },
          controller.signal,
        );
        if (seq !== querySeqRef.current) return;
        if (resp.persisted !== false) {
          setTurns((prev) =>
            [...prev, resp.turn].slice(-config.max_turns_per_session),
          );
        } else {
          setNotice({
            level: 'info',
            message:
              'Results were discarded because your library or selected scope changed while running analysis.',
          });
        }
      }
    } catch (err) {
      if (seq !== querySeqRef.current || isAbortError(err)) {
        if (isAbortError(err)) {
          setNotice({ level: 'info', message: 'Request cancelled.' });
        }
        return;
      }
      if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
        await handleSessionExpired();
        return;
      }
      if (err instanceof ApiError && (err.status === 400 || err.status === 422)) {
        setNotice({ level: 'warning', message: err.message });
      } else {
        setNotice({
          level: 'error',
          message: err instanceof ApiError ? err.message : 'Request failed.',
        });
      }
    } finally {
      if (seq === querySeqRef.current) {
        queryAbortRef.current = null;
        setIsBusy(false);
      }
    }
  };

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      {mobileSidebarOpen ? (
        <div
          className="sidebar-backdrop"
          aria-hidden="true"
          onClick={() => setMobileSidebarOpen(false)}
        />
      ) : null}

      <Sidebar
        config={config}
        readiness={readiness}
        sessionId={sessionId}
        papers={papers}
        selectedScope={selectedScope}
        isUploading={isUploading}
        uploadProgress={uploadProgress}
        importResults={importResults}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        onUpload={handleUpload}
        onCancelUpload={cancelInFlightUpload}
        onClearLibrary={handleClearLibrary}
        onNewSession={handleNewSession}
        onDismissImportResults={() => setImportResults([])}
      />

      <main id="main-content" className="main-column">
        <div className="main-inner">
          <Banner
            onOpenLibrary={() => setMobileSidebarOpen(true)}
            paperCount={papers.length}
            mobileOpen={mobileSidebarOpen}
          />

          {bootState === 'loading' ? (
            <div className="status-panel" role="status" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              <span>Connecting to ResearchX backend…</span>
            </div>
          ) : null}

          {bootState === 'error' ? (
            <div className="banner-alert is-error" role="alert">
              <IconAlert width={18} height={18} />
              <div className="banner-alert-body">
                <p>{bootError ?? 'Backend unavailable.'}</p>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleRetryBootstrap}
                >
                  <IconRefresh width={14} height={14} />
                  <span>Retry connection</span>
                </button>
              </div>
            </div>
          ) : null}

          {sessionNotice ? (
            <div className="banner-alert is-warning" role="status">
              <IconAlert width={16} height={16} />
              <span className="banner-alert-text">{sessionNotice}</span>
              <button
                type="button"
                className="icon-btn"
                aria-label="Dismiss session notice"
                onClick={() => setSessionNotice(null)}
              >
                <IconX width={15} height={15} />
              </button>
            </div>
          ) : null}

          {notice ? (
            <div
              className={`banner-alert is-${notice.level}`}
              role={notice.level === 'error' ? 'alert' : 'status'}
            >
              {notice.level === 'info' ? (
                <IconInfo width={16} height={16} />
              ) : (
                <IconAlert width={16} height={16} />
              )}
              <span className="banner-alert-text">{notice.message}</span>
              <button
                type="button"
                className="icon-btn"
                aria-label="Dismiss message"
                onClick={() => setNotice(null)}
              >
                <IconX width={15} height={15} />
              </button>
            </div>
          ) : null}

          {bootState === 'ready' && config ? (
            <>
              {!config.gemini_configured ? (
                <div className="banner-alert is-info" role="status">
                  <IconInfo width={16} height={16} />
                  <span className="banner-alert-text">
                    Local search is available. Set GEMINI_API_KEY in .env and restart the backend to enable analysis.
                  </span>
                </div>
              ) : null}

              <ModeTabs
                modes={config.modes}
                activeMode={mode}
                onSelect={(nextMode) => {
                  setMode(nextMode);
                  setNotice(null);
                }}
              />

              <div
                id="workspace-panel"
                role="tabpanel"
                aria-labelledby={`mode-tab-${mode.replace(/\s+/g, '-')}`}
                className="workspace-panel"
              >
                <ScopeSelector
                  papers={papers}
                  selectedIds={selectedScope}
                  mode={mode}
                  maxAnalysisPapers={config.max_analysis_papers}
                  scopeIssue={scopeIssue}
                  disabled={isUploading}
                  onChange={(ids) => {
                    void handleScopeChange(ids);
                  }}
                />

                <Composer
                  mode={mode}
                  question={currentQuestion}
                  ranking={effectiveRanking}
                  searchLimit={searchLimit}
                  config={config}
                  scopeCount={selectedScope.length}
                  scopeIssue={scopeIssue}
                  isBusy={isBusy}
                  elapsedSeconds={elapsedSeconds}
                  onQuestionChange={(value) =>
                    setQuestions((prev) => ({ ...prev, [mode]: value }))
                  }
                  onRankingChange={setRanking}
                  onLimitChange={setSearchLimit}
                  onSubmit={() => {
                    void handleSubmit();
                  }}
                  onCancel={() => {
                    cancelInFlightQuery();
                    setNotice({ level: 'info', message: 'Request cancelled.' });
                  }}
                />

                {papers.length === 0 ? (
                  <Onboarding />
                ) : (
                  <HistoryList
                    turns={turns}
                    isBusy={isBusy}
                    onClear={() => {
                      void handleClearTurns();
                    }}
                  />
                )}
              </div>
            </>
          ) : null}
        </div>
      </main>
    </div>
  );
}
