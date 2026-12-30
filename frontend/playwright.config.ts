import { defineConfig } from '@playwright/test';

const API_PORT = process.env.E2E_API_PORT || '18000';
const WEB_PORT = process.env.E2E_WEB_PORT || '15173';
const API_URL = `http://127.0.0.1:${API_PORT}`;
const WEB_URL = `http://127.0.0.1:${WEB_PORT}`;
const EXTERNAL_SERVERS = process.env.E2E_EXTERNAL_SERVERS === '1';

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
  webServer: EXTERNAL_SERVERS
    ? undefined
    : [
        {
          command:
            '..\\.venv\\Scripts\\python.exe tests/e2e/run_mock_api.py',
          url: `${API_URL}/healthz`,
          env: {
            ...process.env,
            E2E_API_PORT: API_PORT,
            E2E_WEB_PORT: WEB_PORT,
          },
          reuseExistingServer: false,
          timeout: 30_000,
        },
        {
          command: `node node_modules/vite/bin/vite.js --host 127.0.0.1 --port ${WEB_PORT} --strictPort`,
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
