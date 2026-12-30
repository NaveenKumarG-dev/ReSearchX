import { describe, expect, it } from 'vitest';
import {
  formatBytes,
  formatTurnNotes,
  getScopeIssue,
  notesFilename,
  resolveRanking,
  validatePdfBatch,
} from './validation';

const LIMITS = {
  max_upload_bytes: 30 * 1024 * 1024,
  max_upload_request_bytes: 64 * 1024 * 1024,
  max_files_per_upload: 3,
  max_papers_per_session: 4,
};

function makeFile(name: string, size: number, type = 'application/pdf'): File {
  const f = new File([new Uint8Array(Math.min(size, 64))], name, { type });
  Object.defineProperty(f, 'size', { value: size });
  return f;
}

describe('formatBytes', () => {
  it('formats zero, bytes, KB, and MB cleanly', () => {
    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(1536)).toBe('1.5 KB');
    expect(formatBytes(30 * 1024 * 1024)).toBe('30 MB');
  });
});

describe('validatePdfBatch', () => {
  it('limits the total queued PDF bytes across multiple selections', () => {
    const first = makeFile('first.pdf', 30 * 1024 * 1024);
    const second = makeFile('second.pdf', 30 * 1024 * 1024);
    const third = makeFile('third.pdf', 4 * 1024 * 1024);
    const result = validatePdfBatch([third], [first, second], 0, LIMITS);
    expect(result.accepted).toHaveLength(0);
    expect(result.batchIssue).toMatch(/per batch/i);
  });
  it('accepts valid PDFs and rejects non-PDF, empty, and oversized files', () => {
    const valid = makeFile('paper.pdf', 1024);
    const badExt = makeFile('notes.txt', 1024, 'text/plain');
    const empty = makeFile('blank.pdf', 0);
    const tooLarge = makeFile('huge.pdf', 31 * 1024 * 1024);

    const res = validatePdfBatch([valid, badExt, empty, tooLarge], [], 0, LIMITS);
    expect(res.accepted.map((f) => f.name)).toEqual(['paper.pdf']);
    expect(res.rejected).toHaveLength(3);
    expect(res.rejected[0].reason).toMatch(/Only PDF/i);
    expect(res.rejected[1].reason).toMatch(/empty/i);
    expect(res.rejected[2].reason).toMatch(/30 MB/);
    expect(res.batchIssue).toBeNull();
  });

  it('rejects duplicate files already staged in the queue', () => {
    const existing = makeFile('alpha.pdf', 2048);
    const dup = makeFile('alpha.pdf', 2048);
    Object.defineProperty(dup, 'lastModified', { value: existing.lastModified });

    const res = validatePdfBatch([dup], [existing], 0, LIMITS);
    expect(res.accepted).toHaveLength(0);
    expect(res.rejected[0].reason).toMatch(/Already queued/i);
  });

  it('enforces remaining session library capacity and batch limit', () => {
    const f1 = makeFile('a.pdf', 100);
    const f2 = makeFile('b.pdf', 100);
    const f3 = makeFile('c.pdf', 100);

    // 2 already indexed out of 4 max -> only 2 slots left
    const res = validatePdfBatch([f1, f2, f3], [], 2, LIMITS);
    expect(res.accepted.map((f) => f.name)).toEqual(['a.pdf', 'b.pdf']);
    expect(res.rejected).toHaveLength(1);
    expect(res.batchIssue).toMatch(/up to 4 papers/i);
  });

  it('enforces max_files_per_upload before library cap', () => {
    const files = [
      makeFile('1.pdf', 100),
      makeFile('2.pdf', 100),
      makeFile('3.pdf', 100),
      makeFile('4.pdf', 100),
    ];
    const res = validatePdfBatch(files, [], 0, {
      ...LIMITS,
      max_papers_per_session: 20,
    });
    expect(res.accepted).toHaveLength(3);
    expect(res.batchIssue).toMatch(/at most 3 PDF files/i);
  });
});

describe('getScopeIssue', () => {
  it('requires at least two papers for Compare', () => {
    expect(getScopeIssue('Compare', 1, 8)).toMatch(/at least two/i);
    expect(getScopeIssue('Compare', 2, 8)).toBeNull();
  });

  it('limits analysis modes to maxAnalysisPapers while allowing Search more', () => {
    expect(getScopeIssue('Ask', 9, 8)).toMatch(/at most 8/i);
    expect(getScopeIssue('Summarize', 9, 8)).toMatch(/at most 8/i);
    expect(getScopeIssue('Search', 12, 8)).toBeNull();
  });

  it('returns null when scope is empty (handled by disabled submit)', () => {
    expect(getScopeIssue('Compare', 0, 8)).toBeNull();
  });
});

describe('resolveRanking', () => {
  it('downgrades MiniLM-L12 to MiniLM-L6 when scope count is not 1', () => {
    expect(resolveRanking('MiniLM-L12', 1)).toBe('MiniLM-L12');
    expect(resolveRanking('MiniLM-L12', 2)).toBe('MiniLM-L6');
    expect(resolveRanking('MiniLM-L12', 0)).toBe('MiniLM-L6');
    expect(resolveRanking('Hybrid only', 3)).toBe('Hybrid only');
  });
});

describe('formatTurnNotes & notesFilename', () => {
  it('exports findings with the limits of automated review', () => {
    const out = formatTurnNotes({
      mode: 'Research gaps',
      question: 'External validity',
      answer: {
        findings: [
          {
            topic: 'Dataset scope',
            statement: 'Only one city was studied.',
            sources: [
              {
                name: 'Atlas.pdf',
                page: 1,
                quote: 'Only one city was studied.',
                passage: 'Full passage text.',
              },
            ],
          },
        ],
        missing: ['Beacon.pdf'],
        rejected: 1,
      },
    });

    expect(out).toBe(
      [
        'Research gaps',
        'External validity',
        '',
        'AI-generated findings were checked against extracted quotes and reviewed by a model. Check the original paper; these checks do not establish scientific accuracy.',
        '',
        'Dataset scope',
        'Only one city was studied.',
        '  Atlas.pdf, PDF p. 1 — “Only one city was studied.”',
        '',
        'No findings passed the automated checks for Beacon.pdf',
      ].join('\n'),
    );
    expect(notesFilename('Research gaps')).toBe('researchx-research-gaps.txt');
  });
});
