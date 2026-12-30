import type {
  PublicConfigResponse,
  RankingOption,
  TurnDTO,
  WorkspaceMode,
} from '../api/types';

export interface FileValidationIssue {
  filename: string;
  reason: string;
}

export interface FileValidationResult {
  accepted: File[];
  rejected: FileValidationIssue[];
  batchIssue: string | null;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(kb >= 100 ? 0 : 1)} KB`;
  const mb = kb / 1024;
  return `${mb.toFixed(mb >= 10 ? 0 : 1)} MB`;
}

function isPdfCandidate(file: File): boolean {
  const lowerName = file.name.toLowerCase();
  return lowerName.endsWith('.pdf') || file.type === 'application/pdf';
}

export function validatePdfBatch(
  incoming: File[],
  existingStaged: File[],
  indexedCount: number,
  config: Pick<
    PublicConfigResponse,
    'max_upload_bytes' | 'max_upload_request_bytes' | 'max_files_per_upload' | 'max_papers_per_session'
  >,
): FileValidationResult {
  const accepted: File[] = [];
  const rejected: FileValidationIssue[] = [];
  let batchIssue: string | null = null;
  // Reserve space for multipart headers and boundaries, which count toward the request limit.
  const batchFileLimit = Math.max(0, config.max_upload_request_bytes - 1024 * 1024);
  let batchBytes = existingStaged.reduce((sum, file) => sum + file.size, 0);

  const seenKeys = new Set(
    existingStaged.map((f) => `${f.name}::${f.size}::${f.lastModified}`),
  );
  const remainingBatchSlots = Math.max(
    0,
    config.max_files_per_upload - existingStaged.length,
  );
  const remainingLibrarySlots = Math.max(
    0,
    config.max_papers_per_session - indexedCount - existingStaged.length,
  );
  const maxAddable = Math.min(remainingBatchSlots, remainingLibrarySlots);

  for (const file of incoming) {
    const key = `${file.name}::${file.size}::${file.lastModified}`;
    if (seenKeys.has(key)) {
      rejected.push({
        filename: file.name,
        reason: 'Already queued in this upload batch.',
      });
      continue;
    }

    if (!isPdfCandidate(file)) {
      rejected.push({
        filename: file.name,
        reason: 'Only PDF files (.pdf) are supported.',
      });
      continue;
    }

    if (file.size === 0) {
      rejected.push({
        filename: file.name,
        reason: 'File is empty.',
      });
      continue;
    }

    if (file.size > config.max_upload_bytes) {
      rejected.push({
        filename: file.name,
        reason: `Exceeds the ${formatBytes(config.max_upload_bytes)} per-file limit.`,
      });
      continue;
    }

    if (batchBytes + file.size > batchFileLimit) {
      batchIssue = `Upload up to ${formatBytes(batchFileLimit)} of PDFs per batch; send the remaining files separately.`;
      rejected.push({ filename: file.name, reason: 'Batch size limit reached.' });
      continue;
    }

    if (accepted.length >= maxAddable) {
      if (remainingLibrarySlots <= remainingBatchSlots) {
        batchIssue = `Library holds up to ${config.max_papers_per_session} papers. Remove queued files or clear the library to add more.`;
      } else {
        batchIssue = `Upload at most ${config.max_files_per_upload} PDF files per batch.`;
      }
      rejected.push({
        filename: file.name,
        reason: 'Skipped because the batch or library limit was reached.',
      });
      continue;
    }

    seenKeys.add(key);
    accepted.push(file);
    batchBytes += file.size;
  }

  return { accepted, rejected, batchIssue };
}

export function getScopeIssue(
  mode: WorkspaceMode,
  scopeCount: number,
  maxAnalysisPapers: number,
): string | null {
  if (scopeCount === 0) {
    return null;
  }
  if (mode === 'Compare' && scopeCount < 2) {
    return 'Select at least two papers to compare.';
  }
  if (mode !== 'Search' && scopeCount > maxAnalysisPapers) {
    return `Select at most ${maxAnalysisPapers} papers for analysis. Search supports all indexed papers.`;
  }
  return null;
}

export function resolveRanking(
  selected: RankingOption,
  scopeCount: number,
): RankingOption {
  if (selected === 'MiniLM-L12' && scopeCount !== 1) {
    return 'MiniLM-L6';
  }
  return selected;
}

export function formatTurnNotes(turn: TurnDTO): string {
  const answer = turn.answer;
  if (!answer) {
    return '';
  }
  const lines: string[] = [turn.mode, turn.question, '', 'AI-generated findings were checked against extracted quotes and reviewed by a model. Check the original paper; these checks do not establish scientific accuracy.', ''];
  for (const finding of answer.findings) {
    lines.push(finding.topic, finding.statement);
    for (const source of finding.sources) {
      lines.push(`  ${source.name}, PDF p. ${source.page} — “${source.quote}”`);
    }
    lines.push('');
  }
  if (answer.missing.length > 0) {
    lines.push(`No findings passed the automated checks for ${answer.missing.join(', ')}`);
  }
  return lines.join('\n');
}

export function notesFilename(mode: WorkspaceMode): string {
  return `researchx-${mode.toLowerCase().replace(/\s+/g, '-')}.txt`;
}

export const MODE_HINTS: Record<WorkspaceMode, string> = {
  Ask: 'Ask a question about your papers',
  Search: 'Search for a concept, method or dataset…',
  Compare: 'Optional focus, e.g. architecture and training cost',
  Summarize: 'Optional focus, e.g. experimental setup',
  'Research gaps': 'Optional focus, e.g. external validity',
};

export const MODE_ACTIONS: Record<WorkspaceMode, string> = {
  Ask: 'Ask Gemini',
  Search: 'Search passages',
  Summarize: 'Generate summaries',
  Compare: 'Compare papers',
  'Research gaps': 'Find research gaps',
};
