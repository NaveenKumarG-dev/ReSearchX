import { defineConfig } from '@playwright/test';

const API_PORT = process.env.E2E_API_PORT || '18000';
const WEB_PORT = process.env.E2E_WEB_PORT || '15173';
const API_URL = `http://127.0.0.1:${API_PORT}`;
const WEB_URL = `http://127.0.0.1:${WEB_PORT}`;

export default defineConfig({
  testDir: './tests/e2e',
  timeout: 45_000,
  expect: {
    timeout: 10_000,
  },
  fullyParallel: false,
  retries: 0,
  reporter: [['list']],
  use: {
    baseURL: WEB_URL,
    channel: 'chrome',
    headless: true,
    viewport: { width: 1280, height: 800 },
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  webServer: [
    {
      command:
        '..\\.venv\\Scripts\\python.exe tests/e2e/run_mock_api.py',
      url: `${API_URL}/healthz`,
      env: {
        ...process.env,
        E2E_API_PORT: API_PORT,
      },
      reuseExistingServer: false,
      timeout: 30_000,
    },
    {
      command: `npx vite --port ${WEB_PORT} --strictPort`,
      url: WEB_URL,
      env: {
        ...process.env,
        VITE_API_PROXY_TARGET: API_URL,
      },
      reuseExistingServer: false,
      timeout: 30_000,
    },
  ],
});
