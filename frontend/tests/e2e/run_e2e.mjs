/**
 * Deterministic Playwright E2E runner for Windows/macOS/Linux.
 *
 * - Picks free ephemeral loopback ports unless E2E_API_PORT / E2E_WEB_PORT are set.
 * - Spawns FastAPI (project venv python) and Vite (direct node entry, no npx.cmd wrapper).
 * - Never touches or kills unrelated processes outside the exact PIDs spawned here.
 * - Destroys child stdio streams and force-cleans process trees on exit so Windows
 *   runners never hang waiting on orphaned cmd/node/esbuild/uvicorn handles.
 */

import { spawn, spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = path.resolve(__dirname, '..', '..');
const REPO_ROOT = path.resolve(FRONTEND_DIR, '..');
const IS_WIN = process.platform === 'win32';

function findPythonExecutable() {
  const candidates = IS_WIN
    ? [path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe'), 'python']
    : [path.join(REPO_ROOT, '.venv', 'bin', 'python'), 'python3', 'python'];
  for (const candidate of candidates) {
    if (!path.isAbsolute(candidate) || existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error('Could not locate Python executable for E2E backend.');
}

function findFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (!addr || typeof addr === 'string') {
        server.close(() => reject(new Error('Could not allocate a free port.')));
        return;
      }
      const port = addr.port;
      server.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

function createLogBuffer(maxBytes = 8192) {
  let buf = '';
  return {
    append(chunk) {
      buf += chunk.toString('utf8');
      if (buf.length > maxBytes) {
        buf = buf.slice(-maxBytes);
      }
    },
    read() {
      return buf.trim();
    },
  };
}

function attachLogs(child, label, logBuffer) {
  child.stdout?.on('data', (chunk) => logBuffer.append(`[${label}] ${chunk}`));
  child.stderr?.on('data', (chunk) => logBuffer.append(`[${label}] ${chunk}`));
}

function killTreeSync(child) {
  if (!child || child.exitCode !== null || child.pid == null) {
    return;
  }
  try {
    child.stdout?.destroy();
    child.stderr?.destroy();
    child.stdin?.destroy();
  } catch {
    // Ignore stream close errors.
  }

  if (IS_WIN) {
    // Only kill the exact PID tree spawned by this script.
    spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
      stdio: 'ignore',
      windowsHide: true,
    });
  } else {
    try {
      process.kill(-child.pid, 'SIGTERM');
    } catch {
      try {
        child.kill('SIGTERM');
      } catch {
        // Already exited.
      }
    }
  }
}

async function waitForHttp(url, timeoutMs, child, label, logBuffer) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      const logs = logBuffer.read();
      throw new Error(
        `${label} exited early with code ${child.exitCode}.${logs ? `\n${logs}` : ''}`,
      );
    }
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(1500) });
      if (res.ok) {
        return;
      }
    } catch {
      // Retry until ready or timeout.
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  const logs = logBuffer.read();
  throw new Error(
    `Timed out waiting for ${label} at ${url}.${logs ? `\n${logs}` : ''}`,
  );
}

function runPlaywright(extraArgs, env) {
  const cliPath = path.join(FRONTEND_DIR, 'node_modules', '@playwright', 'test', 'cli.js');
  if (!existsSync(cliPath)) {
    throw new Error(`Playwright CLI not found at ${cliPath}`);
  }
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [cliPath, 'test', ...extraArgs], {
      cwd: FRONTEND_DIR,
      env,
      stdio: 'inherit',
      windowsHide: true,
    });
    child.on('error', (err) => {
      console.error('Failed to spawn Playwright:', err);
      resolve(1);
    });
    child.on('exit', (code, signal) => {
      resolve(code ?? (signal ? 1 : 0));
    });
  });
}

async function main() {
  const apiPort = process.env.E2E_API_PORT
    ? Number.parseInt(process.env.E2E_API_PORT, 10)
    : await findFreePort();
  const webPort = process.env.E2E_WEB_PORT
    ? Number.parseInt(process.env.E2E_WEB_PORT, 10)
    : await findFreePort();
  const apiUrl = `http://127.0.0.1:${apiPort}`;
  const webUrl = `http://127.0.0.1:${webPort}`;

  const pythonExe = findPythonExecutable();
  const viteBin = path.join(FRONTEND_DIR, 'node_modules', 'vite', 'bin', 'vite.js');
  const apiScript = path.join(FRONTEND_DIR, 'tests', 'e2e', 'run_mock_api.py');
  const extraArgs = process.argv.slice(2);

  const apiLogs = createLogBuffer();
  const webLogs = createLogBuffer();
  let apiProc = null;
  let webProc = null;
  let cleaning = false;

  const cleanup = () => {
    if (cleaning) return;
    cleaning = true;
    killTreeSync(webProc);
    killTreeSync(apiProc);
  };

  process.on('SIGINT', () => {
    cleanup();
    process.exit(130);
  });
  process.on('SIGTERM', () => {
    cleanup();
    process.exit(143);
  });

  let exitCode = 1;
  try {
    apiProc = spawn(pythonExe, [apiScript], {
      cwd: FRONTEND_DIR,
      env: {
        ...process.env,
        E2E_API_PORT: String(apiPort),
        E2E_WEB_PORT: String(webPort),
      },
      stdio: ['ignore', 'pipe', 'pipe'],
      detached: !IS_WIN,
      windowsHide: true,
    });
    attachLogs(apiProc, 'api', apiLogs);

    webProc = spawn(
      process.execPath,
      [viteBin, '--host', '127.0.0.1', '--port', String(webPort), '--strictPort'],
      {
        cwd: FRONTEND_DIR,
        env: {
          ...process.env,
          VITE_API_PROXY_TARGET: apiUrl,
        },
        stdio: ['ignore', 'pipe', 'pipe'],
        detached: !IS_WIN,
        windowsHide: true,
      },
    );
    attachLogs(webProc, 'vite', webLogs);

    await Promise.all([
      waitForHttp(`${apiUrl}/healthz`, 30_000, apiProc, 'E2E FastAPI backend', apiLogs),
      waitForHttp(webUrl, 30_000, webProc, 'E2E Vite dev server', webLogs),
    ]);

    exitCode = await runPlaywright(extraArgs, {
      ...process.env,
      E2E_EXTERNAL_SERVERS: '1',
      E2E_API_PORT: String(apiPort),
      E2E_WEB_PORT: String(webPort),
    });

    if (exitCode !== 0) {
      const a = apiLogs.read();
      const w = webLogs.read();
      if (a) console.error(`\n--- E2E API logs ---\n${a}`);
      if (w) console.error(`\n--- E2E Vite logs ---\n${w}`);
    }
  } catch (err) {
    console.error(err instanceof Error ? err.message : err);
    exitCode = 1;
  } finally {
    cleanup();
  }

  process.exit(exitCode);
}

void main();
