# ResearchX Frontend (React + Vite + TypeScript)

Independent browser frontend communicating strictly with the ResearchX FastAPI backend over versioned HTTP contracts (`/api/v1/*`, `/healthz`, `/readyz`). The original Streamlit frontend (`../app.py`) remains preserved.

## Prerequisites

- Node.js 20+ (tested on Node 24.11)
- Running ResearchX FastAPI backend (`uv run --locked python -m researchx.api` from repo root)

## Quick start

```sh
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api`, `/healthz`, and `/readyz` to `http://127.0.0.1:8000` by default (zero CORS setup required).

## Environment configuration

Copy `.env.example` to `.env` only if you need to override defaults:

| Variable | Default | Scope | Purpose |
| --- | --- | --- | --- |
| `VITE_API_BASE_URL` | *(empty)* | Client bundle (public) | Cross-origin FastAPI base URL. When set, add this frontend's origin to `RESEARCHX_CORS_ORIGINS` on the backend. |
| `VITE_API_PROXY_TARGET` | `http://127.0.0.1:8000` | Dev/preview server only | Proxy target for `/api`, `/healthz`, and `/readyz`. Never bundled into browser JS. |

Never place API keys or secrets in `VITE_*` variables. Gemini keys belong strictly on the backend.

## Scripts

```sh
npm run typecheck   # TypeScript strict check
npm run test        # Vitest unit & component integration tests
npm run build       # Production build (dist/)
npm run preview     # Preview production build on http://127.0.0.1:4173
npm run test:e2e    # Playwright E2E tests against FastAPI (synthetic PDFs/models)
```

`npm run test:e2e` launches `tests/e2e/run_mock_api.py` (real FastAPI, real PDF parsing, SQLite vector + BM25 search, synthetic embedder/ranker/LLM) and Vite automatically using the local Chrome installation.
