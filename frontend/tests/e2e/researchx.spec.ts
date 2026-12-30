import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test } from '@playwright/test';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ATLAS_PDF = path.join(__dirname, 'fixtures', 'Atlas.pdf');
const BEACON_PDF = path.join(__dirname, 'fixtures', 'Beacon.pdf');

test.describe('ResearchX React frontend E2E', () => {
  test('full research workflow: upload, scope, search, analyze, citations, download, clear', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });

    await page.goto('/');

    // Initial state
    await expect(page.getByRole('heading', { name: 'Workspace' })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Start with your papers' })).toBeVisible();

    // Verify no secret value leaked anywhere in DOM
    const bodyText = await page.textContent('body');
    expect(bodyText).not.toContain('synthetic-e2e-key-never-sent');

    // Upload two synthetic PDFs (Atlas has a blank page 2)
    const picker = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: 'Browse files' }).click();
    await (await picker).setFiles([ATLAS_PDF, BEACON_PDF]);
    await expect(page.getByText('2 queued')).toBeVisible();
    await page.getByRole('button', { name: 'Index papers' }).click();

    await expect(page.getByText('Library · 2')).toBeVisible();
    await expect(page.getByText('No text on PDF page 2')).toBeVisible();
    await expect(page.getByText('2 of 2 selected')).toBeVisible();

    // Search mode with 2 papers: MiniLM-L12 disabled
    await page.getByRole('tab', { name: 'Search', exact: true }).click();
    await expect(page.getByRole('radio', { name: 'MiniLM-L12' })).toBeDisabled();
    await page.getByPlaceholder(/Search for a concept/i).fill('accuracy');
    await page.getByRole('button', { name: 'Search passages' }).click();
    await expect(page.getByText(/Atlas achieved 83% accuracy/)).toBeVisible();

    // Single paper enables MiniLM-L12
    await page
      .getByRole('group', { name: /Select papers/i })
      .getByLabel(/Beacon\.pdf/i)
      .click();
    await expect(page.getByText('1 of 2 selected')).toBeVisible();
    const l12 = page.getByRole('radio', { name: 'MiniLM-L12' });
    await expect(l12).toBeEnabled();
    await l12.click();
    await page.getByPlaceholder(/Search for a concept/i).fill('stratified sampling');
    await page.getByRole('button', { name: 'Search passages' }).click();
    await expect(page.getByText(/Dataset bias was evaluated/)).toBeVisible();

    // Re-select both and run Compare analysis
    await page.getByRole('tab', { name: 'Compare' }).click();
    await expect(page.getByText('Select at least two papers to compare.')).toBeVisible();
    await page.getByRole('button', { name: 'Select all' }).click();
    await page.getByRole('button', { name: 'Compare papers' }).click();

    // Expand citation & verify exact quote + surrounding passage
    const citationToggle = page.getByRole('button', { name: /Atlas\.pdf · PDF p\. 1/i });
    await expect(citationToggle).toBeVisible();
    await expect(page.getByRole('button', { name: /Beacon\.pdf · PDF p\. 1/i })).toBeVisible();
    await citationToggle.click();
    await expect(
      page.getByText('Atlas achieved 83% accuracy. Only one city was studied.').first(),
    ).toBeVisible();
    await page.screenshot({ path: 'test-results/desktop-analysis.png', fullPage: true });

    // Download notes
    const downloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Download notes' }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toBe('researchx-compare.txt');

    // Clear conversation
    await page.getByRole('button', { name: 'Clear conversation' }).click();
    await expect(page.getByRole('heading', { name: /Evidence & history/i })).toHaveCount(0);

    // Clear library with two-step confirmation
    await page.getByRole('button', { name: 'Clear library and history' }).click();
    await page.getByRole('button', { name: 'Confirm clear' }).click();
    await expect(page.getByRole('heading', { name: 'Start with your papers' })).toBeVisible();

    expect(consoleErrors).toEqual([]);
  });

  test('isolates sessions across independent browser tabs', async ({ context }) => {
    const pageA = await context.newPage();
    const pageB = await context.newPage();

    await pageA.goto('/');
    await pageB.goto('/');

    await expect(pageA.locator('.session-id')).toHaveText(/^Session [a-f0-9]{8}$/);
    await expect(pageB.locator('.session-id')).toHaveText(/^Session [a-f0-9]{8}$/);

    const sessionA = await pageA.locator('.session-id').textContent();
    const sessionB = await pageB.locator('.session-id').textContent();
    expect(sessionA).not.toEqual(sessionB);

    // Upload only in Tab A
    await pageA.locator('#pdf-upload-input').setInputFiles([ATLAS_PDF]);
    await pageA.getByRole('button', { name: 'Index papers' }).click();
    await expect(pageA.getByText('Library · 1')).toBeVisible();

    // Tab B remains completely isolated (0 papers)
    await pageB.reload();
    await expect(pageB.getByText('Library · 0')).toBeVisible();
    await expect(pageB.getByRole('heading', { name: 'Start with your papers' })).toBeVisible();

    // Tab A retains its session and paper across reload
    await pageA.reload();
    await expect(pageA.getByText('Library · 1')).toBeVisible();
    await expect(pageA.locator('.session-id')).toHaveText(sessionA ?? '');
  });

  test('responsive mobile layout and accessible drawer navigation', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/');

    await expect(page.getByRole('heading', { name: 'Workspace' })).toBeVisible();

    // Verify no horizontal overflow on mobile
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    );
    expect(overflow).toBe(false);

    // Open mobile library drawer, verify focus/visibility, close with Escape
    const openBtn = page.getByRole('button', { name: /Library \(0\)/i });
    await expect(openBtn).toBeVisible();
    await openBtn.click();
    await expect(page.locator('#library-sidebar')).toHaveClass(/is-open/);
    await expect(page.getByRole('button', { name: 'Close library sidebar' })).toBeFocused();
    await page.waitForTimeout(250);
    await page.screenshot({ path: 'test-results/mobile-drawer.png' });
    await page.keyboard.press('Escape');
    await expect(page.locator('#library-sidebar')).not.toHaveClass(/is-open/);
    await expect(openBtn).toBeFocused();
    await expect(page.getByRole('button', { name: 'Browse files' })).toBeInViewport();
    for (const tab of await page.getByRole('tab').all()) {
      await expect(tab).toBeInViewport({ ratio: 1 });
    }

    // The same queue must survive moving between the workspace and drawer.
    await page.locator('#pdf-upload-input').setInputFiles(ATLAS_PDF);
    await openBtn.click();
    await expect(page.locator('#library-sidebar').getByText('1 queued')).toBeVisible();
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: 'Index papers' }).click();
    await page.getByRole('tab', { name: 'Search', exact: true }).click();
    const query = page.getByRole('textbox', { name: 'Search query' });
    await query.fill('stratified');
    await query.press('Shift+Enter');
    await query.pressSequentially('sampling');
    await expect(query).toHaveValue('stratified\nsampling');
    await expect(page.locator('.turn-card')).toHaveCount(0);
    await query.press('Enter');
    await expect(page.locator('.passage-item').first()).toBeVisible();
    await expect(page.locator('.turn-card')).toHaveCount(1);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  });

  test('keyboard accessibility: skip link, tab navigation, backend config disclosure', async ({
    page,
  }) => {
    await page.goto('/');
    await expect(page.getByRole('heading', { name: 'Workspace' })).toBeVisible();

    // Backend configuration disclosure shows safe info and no secrets
    const toggle = page.getByRole('button', { name: 'Backend configuration' });
    await toggle.click();
    await expect(page.getByText('30 MB · 300 pages')).toBeVisible();
    const configText = await page.locator('.config-grid').textContent();
    expect(configText).not.toContain('synthetic-e2e-key-never-sent');

    // Verify keyboard navigation across tabs
    const askTab = page.getByRole('tab', { name: 'Ask' });
    await askTab.focus();
    await page.keyboard.press('End');
    await expect(page.getByRole('tab', { name: 'Research gaps' })).toBeFocused();
    await expect(page.getByRole('tab', { name: 'Research gaps' })).toHaveAttribute(
      'aria-selected',
      'true',
    );
  });
});
