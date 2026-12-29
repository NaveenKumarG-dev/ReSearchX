import { useRef, useState, type DragEvent } from 'react';
import type {
  PaperDTO,
  PublicConfigResponse,
  ReadinessResponse,
  UploadFileResult,
  UploadProgress,
} from '../api/types';
import { formatBytes, validatePdfBatch, type FileValidationIssue } from '../lib/validation';
import {
  IconAlert,
  IconCheck,
  IconChevron,
  IconFile,
  IconInfo,
  IconRefresh,
  IconTrash,
  IconUpload,
  IconX,
} from './Icons';

interface SidebarProps {
  config: PublicConfigResponse | null;
  readiness: ReadinessResponse | null;
  sessionId: string | null;
  papers: PaperDTO[];
  selectedScope: string[];
  isUploading: boolean;
  uploadProgress: UploadProgress | null;
  importResults: UploadFileResult[];
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onUpload: (files: File[]) => Promise<boolean>;
  onCancelUpload: () => void;
  onClearLibrary: () => Promise<void>;
  onNewSession: () => Promise<void>;
  onDismissImportResults: () => void;
}

export function Sidebar({
  config,
  readiness,
  sessionId,
  papers,
  selectedScope,
  isUploading,
  uploadProgress,
  importResults,
  mobileOpen,
  onCloseMobile,
  onUpload,
  onCancelUpload,
  onClearLibrary,
  onNewSession,
  onDismissImportResults,
}: SidebarProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [stagedFiles, setStagedFiles] = useState<File[]>([]);
  const [validationIssues, setValidationIssues] = useState<FileValidationIssue[]>([]);
  const [batchIssue, setBatchIssue] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [systemOpen, setSystemOpen] = useState(false);

  const scopeSet = new Set(selectedScope);
  const maxPapers = config?.max_papers_per_session ?? 20;
  const maxFileBytes = config?.max_upload_bytes ?? 30 * 1024 * 1024;
  const maxFiles = config?.max_files_per_upload ?? 20;

  const ingestFileList = (incomingList: FileList | File[]) => {
    const incoming = Array.from(incomingList);
    if (incoming.length === 0 || !config) return;

    const result = validatePdfBatch(incoming, stagedFiles, papers.length, config);
    setStagedFiles((prev) => [...prev, ...result.accepted]);
    setValidationIssues(result.rejected);
    setBatchIssue(result.batchIssue);
    if (inputRef.current) {
      inputRef.current.value = '';
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setDragActive(false);
    if (isUploading || !config) return;
    ingestFileList(event.dataTransfer.files);
  };

  const removeStaged = (index: number) => {
    setStagedFiles((prev) => prev.filter((_, i) => i !== index));
    setBatchIssue(null);
  };

  const handleIndexClick = async () => {
    if (stagedFiles.length === 0 || isUploading) return;
    setValidationIssues([]);
    setBatchIssue(null);
    const ok = await onUpload(stagedFiles);
    if (ok) {
      setStagedFiles([]);
    }
  };

  const handleConfirmClear = async () => {
    await onClearLibrary();
    setConfirmClear(false);
    setStagedFiles([]);
    setValidationIssues([]);
    setBatchIssue(null);
  };

  return (
    <aside
      id="library-sidebar"
      className={`sidebar${mobileOpen ? ' is-open' : ''}`}
      aria-label="Personal paper library"
    >
      <div className="sidebar-inner">
        <div className="sidebar-brand-row">
          <div>
            <div className="brand">ResearchX</div>
            <div className="kicker">Personal library</div>
          </div>
          <button
            type="button"
            className="icon-btn sidebar-close-btn"
            aria-label="Close library sidebar"
            onClick={onCloseMobile}
          >
            <IconX width={18} height={18} />
          </button>
        </div>

        <div className="session-bar">
          <span
            className="session-id"
            title={sessionId ? `Active session: ${sessionId}` : 'No active session'}
          >
            Session {sessionId ? sessionId.slice(0, 8) : '—'}
          </span>
          <button
            type="button"
            className="text-btn"
            onClick={onNewSession}
            disabled={isUploading}
            title="Start a fresh isolated session"
          >
            <IconRefresh width={13} height={13} />
            <span>New session</span>
          </button>
        </div>

        <section className="sidebar-section" aria-labelledby="upload-heading">
          <h2 id="upload-heading" className="section-label">
            Add papers
          </h2>

          <div
            className={`dropzone${dragActive ? ' is-active' : ''}${isUploading || !config ? ' is-disabled' : ''}`}
            onDragEnter={(e) => {
              e.preventDefault();
              if (!isUploading && config) setDragActive(true);
            }}
            onDragOver={(e) => {
              e.preventDefault();
              if (!isUploading && config) setDragActive(true);
            }}
            onDragLeave={(e) => {
              e.preventDefault();
              setDragActive(false);
            }}
            onDrop={handleDrop}
          >
            <input
              ref={inputRef}
              id="pdf-upload-input"
              type="file"
              accept=".pdf,application/pdf"
              multiple
              className="sr-only"
              disabled={isUploading || !config}
              onChange={(e) => {
                if (e.target.files) {
                  ingestFileList(e.target.files);
                }
              }}
            />
            <IconUpload width={20} height={20} className="dropzone-icon" />
            <p className="dropzone-text">
              Drop PDF files here or{' '}
              <label htmlFor="pdf-upload-input" className="dropzone-link">
                browse
              </label>
            </p>
            <p className="dropzone-hint">
              Up to {formatBytes(maxFileBytes)} each · max {maxFiles} files
            </p>
          </div>

          {batchIssue ? (
            <p className="sidebar-notice is-warning" role="alert">
              <IconAlert width={14} height={14} />
              <span>{batchIssue}</span>
            </p>
          ) : null}

          {validationIssues.length > 0 ? (
            <ul className="import-list" aria-label="Rejected files">
              {validationIssues.map((issue, idx) => (
                <li key={`${issue.filename}-${idx}`} className="import-item is-error">
                  <div className="import-item-top">
                    <span className="import-status">Skipped</span>
                    <span className="import-name">{issue.filename}</span>
                  </div>
                  <p className="import-message">{issue.reason}</p>
                </li>
              ))}
            </ul>
          ) : null}

          {stagedFiles.length > 0 ? (
            <div className="staged-block">
              <div className="staged-header">
                <span className="helper-text">
                  {stagedFiles.length} queued ({formatBytes(stagedFiles.reduce((s, f) => s + f.size, 0))})
                </span>
                <button
                  type="button"
                  className="text-btn"
                  disabled={isUploading}
                  onClick={() => {
                    setStagedFiles([]);
                    setValidationIssues([]);
                    setBatchIssue(null);
                  }}
                >
                  Clear queue
                </button>
              </div>
              <ul className="staged-list">
                {stagedFiles.map((file, idx) => (
                  <li key={`${file.name}-${file.size}-${idx}`} className="staged-item">
                    <IconFile width={14} height={14} className="staged-icon" />
                    <div className="staged-meta">
                      <span className="staged-name">{file.name}</span>
                      <span className="staged-size">{formatBytes(file.size)}</span>
                    </div>
                    <button
                      type="button"
                      className="icon-btn"
                      aria-label={`Remove ${file.name} from queue`}
                      disabled={isUploading}
                      onClick={() => removeStaged(idx)}
                    >
                      <IconX width={14} height={14} />
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          {isUploading ? (
            <div className="upload-progress" role="status" aria-live="polite">
              <div className="progress-track">
                <div
                  className={`progress-fill${uploadProgress?.percent === null || uploadProgress?.percent === 100 ? ' is-indeterminate' : ''}`}
                  style={{
                    width:
                      uploadProgress?.percent != null
                        ? `${Math.max(4, uploadProgress.percent)}%`
                        : '100%',
                  }}
                />
              </div>
              <div className="progress-row">
                <span className="helper-text">
                  {uploadProgress?.percent != null && uploadProgress.percent < 100
                    ? `Uploading PDFs… ${uploadProgress.percent}%`
                    : 'Indexing PDFs on server…'}
                </span>
                <button
                  type="button"
                  className="text-btn text-btn-danger"
                  onClick={onCancelUpload}
                >
                  Stop waiting
                </button>
              </div>
            </div>
          ) : (
            <button
              type="button"
              className="btn btn-primary btn-block"
              disabled={stagedFiles.length === 0 || !config || !sessionId}
              onClick={handleIndexClick}
            >
              Index papers
            </button>
          )}

          {importResults.length > 0 ? (
            <div className="import-results" aria-live="polite">
              <div className="staged-header">
                <span className="helper-text">Import summary</span>
                <button
                  type="button"
                  className="text-btn"
                  onClick={onDismissImportResults}
                >
                  Dismiss
                </button>
              </div>
              <ul className="import-list">
                {importResults.map((item, idx) => (
                  <li
                    key={`${item.filename}-${idx}`}
                    className={`import-item is-${item.status}`}
                  >
                    <div className="import-item-top">
                      <span className="import-status">
                        {item.status === 'indexed'
                          ? 'Indexed'
                          : item.status === 'duplicate'
                            ? 'Duplicate'
                            : 'Error'}
                      </span>
                      <span className="import-name">
                        {item.paper?.name ?? item.filename}
                      </span>
                    </div>
                    {item.message.toLowerCase() !== item.status ? (
                      <p className="import-message">{item.message}</p>
                    ) : null}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </section>

        <hr className="sidebar-divider" />

        <section className="sidebar-section sidebar-library" aria-labelledby="library-heading">
          <div className="staged-header">
            <h2 id="library-heading" className="section-label">
              Library · {papers.length}
            </h2>
            <span className="helper-text">max {maxPapers}</span>
          </div>

          {papers.length === 0 ? (
            <p className="helper-text">No papers indexed in this session yet.</p>
          ) : (
            <ul className="paper-list">
              {papers.map((paper) => {
                const inScope = scopeSet.has(paper.id);
                return (
                  <li key={paper.id} className={`paper-item${inScope ? ' is-in-scope' : ''}`}>
                    <div className="paper-name-row">
                      <span
                        className={`scope-dot${inScope ? ' is-active' : ''}`}
                        title={inScope ? 'Included in scope' : 'Excluded from scope'}
                        aria-label={inScope ? 'In scope' : 'Not in scope'}
                      />
                      <span className="paper-name">{paper.name}</span>
                    </div>
                    <p className="paper-meta">
                      {paper.pages} {paper.pages === 1 ? 'page' : 'pages'} · {paper.passages}{' '}
                      {paper.passages === 1 ? 'passage' : 'passages'}
                    </p>
                    {paper.skipped.length > 0 ? (
                      <p className="paper-warning">
                        No text on PDF {paper.skipped.length === 1 ? 'page' : 'pages'}{' '}
                        {paper.skipped.join(', ')}
                      </p>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          )}

          {papers.length > 0 ? (
            confirmClear ? (
              <div className="confirm-clear" role="group" aria-label="Confirm clearing library">
                <p className="helper-text">
                  Remove all indexed papers and conversation history from this session?
                </p>
                <div className="confirm-actions">
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    onClick={handleConfirmClear}
                  >
                    <IconCheck width={13} height={13} />
                    <span>Confirm clear</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => setConfirmClear(false)}
                  >
                    Cancel
                  </button>
                </div>
              </div>
            ) : (
              <button
                type="button"
                className="btn btn-secondary btn-block"
                disabled={isUploading}
                onClick={() => setConfirmClear(true)}
              >
                <IconTrash width={14} height={14} />
                <span>Clear library and history</span>
              </button>
            )
          ) : null}
        </section>

        <div className="sidebar-footer">
          {config ? (
            <div className="system-disclosure">
              <button
                type="button"
                className="disclosure-toggle"
                aria-expanded={systemOpen}
                onClick={() => setSystemOpen((prev) => !prev)}
              >
                <IconInfo width={13} height={13} />
                <span>Backend configuration</span>
                <IconChevron
                  width={13}
                  height={13}
                  className={`disclosure-chevron${systemOpen ? ' is-open' : ''}`}
                />
              </button>
              {systemOpen ? (
                <dl className="config-grid">
                  <dt>Analysis</dt>
                  <dd>{config.gemini_configured ? `Gemini (${config.gemini_model})` : 'Not configured'}</dd>
                  <dt>PDF limit</dt>
                  <dd>{formatBytes(config.max_upload_bytes)} · 300 pages</dd>
                  <dt>Session caps</dt>
                  <dd>{config.max_papers_per_session} papers · {config.max_turns_per_session} turns</dd>
                  <dt>Analysis cap</dt>
                  <dd>Up to {config.max_analysis_papers} papers</dd>
                  {readiness ? (
                    <>
                      <dt>Server</dt>
                      <dd>{readiness.status} ({readiness.active_sessions}/{readiness.max_sessions} sessions)</dd>
                    </>
                  ) : null}
                </dl>
              ) : null}
            </div>
          ) : null}

          <p className="privacy-note">
            Session only. Refreshing preserves this tab while the backend session is active. Search runs locally on the API server. Analysis sends excerpts, filenames and questions to Gemini.
          </p>
        </div>
      </div>
    </aside>
  );
}
