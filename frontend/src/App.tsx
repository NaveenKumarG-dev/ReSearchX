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
  const [isScopeSyncing, setIsScopeSyncing] = useState(false);
  const [isBusy, setIsBusy] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [uploadHost, setUploadHost] = useState<HTMLDivElement | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const initStartedRef = useRef(false);
  const activeSessionIdRef = useRef<string | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const queryAbortRef = useRef<AbortController | null>(null);
  const querySeqRef = useRef(0);
  const reconcileSeqRef = useRef(0);
  const papersRef = useRef<PaperDTO[]>([]);
  const turnsRef = useRef<TurnDTO[]>([]);

  // Serialized & coalesced scope synchronization state.
  // At most one PUT /scope is in flight at any time so the final user selection
  // always wins on the FastAPI backend.
  const confirmedScopeRef = useRef<string[]>([]);
  const desiredScopeRef = useRef<string[]>([]);
  const scopeInFlightRef = useRef(false);
  const scopeRunTokenRef = useRef(0);

  useEffect(() => {
    activeSessionIdRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    papersRef.current = papers;
  }, [papers]);

  useEffect(() => {
    turnsRef.current = turns;
  }, [turns]);

  const effectiveRanking = resolveRanking(ranking, selectedScope.length);
  const currentQuestion = questions[mode] ?? '';
  const scopeIssue = config
    ? getScopeIssue(mode, selectedScope.length, config.max_analysis_papers)
    : null;

  const setScopeImmediate = useCallback((nextScope: string[]) => {
    confirmedScopeRef.current = nextScope;
    desiredScopeRef.current = nextScope;
    setSelectedScope(nextScope);
  }, []);

  const invalidateScopeSync = useCallback(() => {
    scopeRunTokenRef.current += 1;
    scopeInFlightRef.current = false;
    setIsScopeSyncing(false);
  }, []);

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
      invalidateScopeSync();
      reconcileSeqRef.current += 1;
      const created = await client.createSession();
      writeStoredSessionId(created.session_id);
      activeSessionIdRef.current = created.session_id;
      setSessionId(created.session_id);
      setPapers([]);
      papersRef.current = [];
      setScopeImmediate([]);
      setTurns([]);
      turnsRef.current = [];
      setImportResults([]);
      setNotice(null);
      if (reason) {
        setSessionNotice(reason);
      }
      return created.session_id;
    },
    [client, invalidateScopeSync, setScopeImmediate],
  );

  const handleSessionExpired = useCallback(async () => {
    cancelInFlightQuery();
    cancelInFlightUpload();
    invalidateScopeSync();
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
  }, [cancelInFlightQuery, cancelInFlightUpload, createFreshSession, invalidateScopeSync]);

  const reconcileSessionState = useCallback(
    async (
      targetSessionId: string,
      options: {
        syncPapers: boolean;
        reason: 'aborted' | 'timeout';
        prevTurnCount: number;
        prevPaperIds: string[];
      },
    ) => {
      const seq = ++reconcileSeqRef.current;
      const initialVerb =
        options.reason === 'timeout'
          ? options.syncPapers
            ? 'The upload timed out in the browser.'
            : 'The request timed out in the browser.'
          : options.syncPapers
            ? 'Stopped waiting for upload.'
            : 'Stopped waiting for results.';

      setNotice({
        level: options.reason === 'timeout' ? 'warning' : 'info',
        message: `${initialVerb} The backend may still finish this operation — syncing session state…`,
      });

      try {
        if (options.syncPapers) {
          const [paperResp, turnResp] = await Promise.all([
            client.listPapers(targetSessionId),
            client.listTurns(targetSessionId),
          ]);
          if (
            seq !== reconcileSeqRef.current ||
            activeSessionIdRef.current !== targetSessionId
          ) {
            return;
          }
          const prevSet = new Set(options.prevPaperIds);
          const addedCount = paperResp.papers.filter((p) => !prevSet.has(p.id)).length;
          invalidateScopeSync();
          setPapers(paperResp.papers);
          papersRef.current = paperResp.papers;
          setScopeImmediate(paperResp.selected_scope);
          setTurns(turnResp.turns);
          turnsRef.current = turnResp.turns;

          if (addedCount > 0) {
            setNotice({
              level: 'info',
              message: `${initialVerb} The backend finished indexing ${addedCount} new ${addedCount === 1 ? 'paper' : 'papers'}. Library and scope have been synced.`,
            });
          } else {
            setNotice({
              level: options.reason === 'timeout' ? 'warning' : 'info',
              message: `${initialVerb} Library and history are synced with the current server state.`,
            });
          }
        } else {
          const turnResp = await client.listTurns(targetSessionId);
          if (
            seq !== reconcileSeqRef.current ||
            activeSessionIdRef.current !== targetSessionId
          ) {
            return;
          }
          setTurns(turnResp.turns);
          turnsRef.current = turnResp.turns;

          if (turnResp.turns.length > options.prevTurnCount) {
            setNotice({
              level: 'info',
              message: `${initialVerb} A completed turn was already saved on the server. History has been synced.`,
            });
          } else {
            setNotice({
              level: options.reason === 'timeout' ? 'warning' : 'info',
              message: `${initialVerb} The backend may still finish processing; history is synced with the current server state.`,
            });
          }
        }
      } catch (err) {
        if (
          seq !== reconcileSeqRef.current ||
          activeSessionIdRef.current !== targetSessionId
        ) {
          return;
        }
        if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
          await handleSessionExpired();
          return;
        }
        setNotice({
          level: 'warning',
          message: `${initialVerb} Could not sync current server state automatically. Refresh or run a new query to verify.`,
        });
      }
    },
    [client, handleSessionExpired, invalidateScopeSync, setScopeImmediate],
  );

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

      client.ready().then(setReadiness).catch(() => setReadiness(null));

      const stored = readStoredSessionId();
      if (stored) {
        try {
          await client.getSession(stored);
          const [paperResp, turnResp] = await Promise.all([
            client.listPapers(stored),
            client.listTurns(stored),
          ]);
          activeSessionIdRef.current = stored;
          setSessionId(stored);
          setPapers(paperResp.papers);
          papersRef.current = paperResp.papers;
          setScopeImmediate(paperResp.selected_scope);
          setTurns(turnResp.turns);
          turnsRef.current = turnResp.turns;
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
  }, [client, createFreshSession, setScopeImmediate]);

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
    const trigger = document.querySelector<HTMLButtonElement>('.mobile-library-btn');
    const main = document.getElementById('main-content');
    const small = window.matchMedia('(max-width: 960px)');
    const close = () => setMobileSidebarOpen(false);
    small.addEventListener('change', close);
    if (main) main.inert = true;
    document.querySelector<HTMLButtonElement>('.sidebar-close-btn')?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMobileSidebarOpen(false);
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      small.removeEventListener('change', close);
      if (main) main.inert = false;
      trigger?.focus();
    };
  }, [mobileSidebarOpen]);

  const handleRetryBootstrap = () => {
    initStartedRef.current = true;
    void bootstrap();
  };

  const handleNewSession = async () => {
    const oldId = sessionId;
    cancelInFlightQuery();
    cancelInFlightUpload();
    invalidateScopeSync();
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
    const targetSessionId = sessionId;
    const prevPaperIds = papersRef.current.map((p) => p.id);
    const prevTurnCount = turnsRef.current.length;

    cancelInFlightQuery();
    invalidateScopeSync();
    reconcileSeqRef.current += 1;
    setNotice(null);
    setImportResults([]);

    const controller = new AbortController();
    uploadAbortRef.current = controller;
    setIsUploading(true);
    setUploadProgress({ loaded: 0, total: 0, percent: 0 });

    try {
      const resp = await client.uploadPapers(targetSessionId, files, {
        signal: controller.signal,
        onProgress: (progress) => setUploadProgress(progress),
      });

      if (activeSessionIdRef.current !== targetSessionId) return false;
      const nextIds = resp.papers.map((p) => p.id);
      setPapers(resp.papers);
      papersRef.current = resp.papers;
      setScopeImmediate(resp.selected_scope);
      setImportResults(resp.results);

      if (!sameIdSet(prevPaperIds, nextIds)) {
        setTurns([]);
        turnsRef.current = [];
      }
      if (resp.had_error) {
        setNotice({
          level: 'warning',
          message:
            'One or more files could not be indexed. Check the import summary beside the uploader.',
        });
      }
      return !resp.had_error;
    } catch (err) {
      if (isAbortError(err)) {
        // Explicit user cancellation handles reconciliation in handleCancelUpload.
        return false;
      }
      if (err instanceof ApiError && err.code === 'CLIENT_TIMEOUT') {
        await reconcileSessionState(targetSessionId, {
          syncPapers: true,
          reason: 'timeout',
          prevTurnCount,
          prevPaperIds,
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
        setIsUploading(false);
        setUploadProgress(null);
      }
    }
  };

  const handleCancelUpload = () => {
    if (!sessionId || !uploadAbortRef.current) return;
    const targetSessionId = sessionId;
    const prevPaperIds = papersRef.current.map((p) => p.id);
    const prevTurnCount = turnsRef.current.length;
    cancelInFlightUpload();
    void reconcileSessionState(targetSessionId, {
      syncPapers: true,
      reason: 'aborted',
      prevTurnCount,
      prevPaperIds,
    });
  };

  const flushScopeQueue = useCallback(
    async (targetSessionId: string, token: number) => {
      try {
        while (token === scopeRunTokenRef.current) {
          const targetScope = [...desiredScopeRef.current];
          if (sameIdSet(targetScope, confirmedScopeRef.current)) {
            setSelectedScope(confirmedScopeRef.current);
            break;
          }

          const updated = await client.setScope(targetSessionId, targetScope);
          if (
            token !== scopeRunTokenRef.current ||
            activeSessionIdRef.current !== targetSessionId
          ) {
            return;
          }

          confirmedScopeRef.current = updated.selected_scope;
          if (updated.turns_cleared) {
            cancelInFlightQuery();
            setTurns([]);
            turnsRef.current = [];
          }

          // Only stop once the server matches the latest user-desired selection;
          // if the user toggled again during the PUT, loop and send one final PUT.
          if (sameIdSet(desiredScopeRef.current, targetScope)) {
            setSelectedScope(updated.selected_scope);
            break;
          }
        }
      } catch (err) {
        if (
          token !== scopeRunTokenRef.current ||
          activeSessionIdRef.current !== targetSessionId
        ) {
          return;
        }
        if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
          await handleSessionExpired();
          return;
        }
        // Revert optimistic UI back to the last server-confirmed scope.
        desiredScopeRef.current = confirmedScopeRef.current;
        setSelectedScope(confirmedScopeRef.current);
        setNotice({
          level: 'error',
          message: err instanceof ApiError ? err.message : 'Could not update paper scope.',
        });
      } finally {
        if (token === scopeRunTokenRef.current) {
          scopeInFlightRef.current = false;
          setIsScopeSyncing(false);
        }
      }
    },
    [cancelInFlightQuery, client, handleSessionExpired],
  );

  const handleScopeChange = (nextIds: string[]) => {
    if (!sessionId) return;
    if (sameIdSet(nextIds, desiredScopeRef.current)) return;

    desiredScopeRef.current = [...nextIds];
    setSelectedScope([...nextIds]);
    setNotice(null);

    if (scopeInFlightRef.current) {
      // A PUT is already in flight; it will coalesce and send desiredScopeRef next.
      return;
    }

    const token = ++scopeRunTokenRef.current;
    scopeInFlightRef.current = true;
    setIsScopeSyncing(true);
    void flushScopeQueue(sessionId, token);
  };

  const handleClearLibrary = async () => {
    if (!sessionId) return;
    cancelInFlightQuery();
    invalidateScopeSync();
    reconcileSeqRef.current += 1;
    setNotice(null);
    try {
      await client.clearPapers(sessionId);
      setPapers([]);
      papersRef.current = [];
      setScopeImmediate([]);
      setTurns([]);
      turnsRef.current = [];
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
    reconcileSeqRef.current += 1;
    setNotice(null);
    try {
      await client.clearTurns(sessionId);
      setTurns([]);
      turnsRef.current = [];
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

  const handleCancelQuery = () => {
    if (!sessionId || !queryAbortRef.current) return;
    const targetSessionId = sessionId;
    const prevTurnCount = turnsRef.current.length;
    cancelInFlightQuery();
    void reconcileSessionState(targetSessionId, {
      syncPapers: false,
      reason: 'aborted',
      prevTurnCount,
      prevPaperIds: [],
    });
  };

  const handleSubmit = async () => {
    if (!sessionId || !config || scopeInFlightRef.current) return;
    const trimmed = currentQuestion.trim();

    if (mode === 'Search' && !trimmed) {
      setNotice({ level: 'warning', message: 'Enter a search term.' });
      return;
    }
    if (mode === 'Ask' && !trimmed) {
      setNotice({ level: 'warning', message: 'Enter a research question.' });
      return;
    }

    const targetSessionId = sessionId;
    const prevTurnCount = turnsRef.current.length;

    setNotice(null);
    setSessionNotice(null);
    cancelInFlightQuery();
    reconcileSeqRef.current += 1;

    const controller = new AbortController();
    queryAbortRef.current = controller;
    const seq = ++querySeqRef.current;
    setIsBusy(true);

    try {
      if (mode === 'Search') {
        const resp = await client.search(
          targetSessionId,
          {
            query: trimmed,
            paper_ids: confirmedScopeRef.current,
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
          setTurns((prev) => {
            const next = [...prev, resp.turn].slice(-config.max_turns_per_session);
            turnsRef.current = next;
            return next;
          });
        } else {
          setNotice({
            level: 'info',
            message:
              'Results were discarded because your library or selected scope changed while searching.',
          });
        }
      } else {
        const resp = await client.analyze(
          targetSessionId,
          {
            mode,
            question: trimmed,
            paper_ids: confirmedScopeRef.current,
          },
          controller.signal,
        );
        if (seq !== querySeqRef.current) return;
        if (resp.persisted !== false) {
          setTurns((prev) => {
            const next = [...prev, resp.turn].slice(-config.max_turns_per_session);
            turnsRef.current = next;
            return next;
          });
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
        return;
      }
      if (err instanceof ApiError && err.code === 'CLIENT_TIMEOUT') {
        await reconcileSessionState(targetSessionId, {
          syncPapers: false,
          reason: 'timeout',
          prevTurnCount,
          prevPaperIds: [],
        });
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
        uploadHost={papers.length || mobileSidebarOpen ? null : uploadHost}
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
        onCancelUpload={handleCancelUpload}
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
                {papers.length === 0 ? (
                  <Onboarding mode={mode} uploadRef={setUploadHost} />
                ) : (
                  <>
                    <ScopeSelector
                      papers={papers}
                      selectedIds={selectedScope}
                      mode={mode}
                      maxAnalysisPapers={config.max_analysis_papers}
                      scopeIssue={scopeIssue}
                      disabled={isUploading}
                      onChange={handleScopeChange}
                    />

                    <Composer
                      mode={mode}
                      question={currentQuestion}
                      ranking={effectiveRanking}
                      searchLimit={searchLimit}
                      config={config}
                      scopeCount={selectedScope.length}
                      scopeIssue={scopeIssue}
                      isScopeSyncing={isScopeSyncing}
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
                      onCancel={handleCancelQuery}
                    />

                    <HistoryList
                      turns={turns}
                      isBusy={isBusy}
                      onClear={() => {
                        void handleClearTurns();
                      }}
                    />
                  </>
                )}
              </div>
            </>
          ) : null}
        </div>
      </main>
    </div>
  );
}
