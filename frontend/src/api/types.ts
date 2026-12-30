export type AnalysisMode = 'Ask' | 'Summarize' | 'Compare' | 'Research gaps';
export type WorkspaceMode = 'Ask' | 'Search' | 'Summarize' | 'Compare' | 'Research gaps';
export type RankingOption = 'MiniLM-L6' | 'MiniLM-L12' | 'Hybrid only';

export interface ErrorDetail {
  code: string;
  message: string;
  request_id?: string | null;
}

export interface ErrorResponse {
  error: ErrorDetail;
}

export interface HealthResponse {
  status: 'ok';
}

export interface ReadinessResponse {
  status: 'ready';
  active_sessions: number;
  max_sessions: number;
  gemini_configured: boolean;
  embed_cache_exists: boolean;
  rank_cache_exists: boolean;
}

export interface PublicConfigResponse {
  modes: WorkspaceMode[];
  analysis_tasks: Record<string, string>;
  ranking_options: RankingOption[];
  max_upload_bytes: number;
  max_upload_request_bytes: number;
  max_files_per_upload: number;
  max_papers_per_session: number;
  max_analysis_papers: number;
  max_turns_per_session: number;
  max_question_chars: number;
  gemini_configured: boolean;
  gemini_model: string;
}

export interface PaperDTO {
  id: string;
  name: string;
  pages: number;
  skipped: number[];
  passages: number;
}

export interface SessionResponse {
  session_id: string;
  created_at: string;
  expires_at: string;
}

export interface SessionStateResponse extends SessionResponse {
  paper_count: number;
  selected_scope: string[];
  turn_count: number;
}

export interface PapersResponse {
  papers: PaperDTO[];
  selected_scope: string[];
}

export interface UploadFileResult {
  filename: string;
  status: 'indexed' | 'duplicate' | 'error';
  message: string;
  paper?: PaperDTO | null;
  error_code?: string | null;
}

export interface UploadResponse {
  results: UploadFileResult[];
  papers: PaperDTO[];
  selected_scope: string[];
  had_error: boolean;
}

export interface ScopeUpdateResponse {
  selected_scope: string[];
  turns_cleared: boolean;
}

export interface PassageDTO {
  paper_id: string;
  name: string;
  page: number;
  text: string;
  score?: number | null;
}

export interface CitationDTO {
  name: string;
  page: number;
  quote: string;
  passage: string;
}

export interface FindingDTO {
  topic: string;
  statement: string;
  sources: CitationDTO[];
}

export interface AnswerDTO {
  findings: FindingDTO[];
  missing: string[];
  rejected: number;
}

export interface TurnDTO {
  mode: WorkspaceMode;
  question: string;
  results?: PassageDTO[] | null;
  answer?: AnswerDTO | null;
  warning?: string | null;
}

export interface TurnsResponse {
  turns: TurnDTO[];
}

export interface SearchRequest {
  query: string;
  paper_ids?: string[] | null;
  ranking?: RankingOption;
  limit?: number;
}

export interface SearchResponse {
  turn: TurnDTO;
  turn_count: number;
  warning?: string | null;
  persisted?: boolean;
}

export interface AnalyzeRequest {
  mode: AnalysisMode;
  question?: string;
  paper_ids?: string[] | null;
}

export interface AnalyzeResponse {
  turn: TurnDTO;
  turn_count: number;
  persisted?: boolean;
}

export interface UploadProgress {
  loaded: number;
  total: number;
  percent: number | null;
}
