# ResearchX

A local research workspace for comparing PDF papers with page-level evidence.

## Development

Install uv and run `uv sync --locked` with Python 3.12. Copy `.env.example` to `.env` and set GEMINI_API_KEY for synthesis. Keep personal papers and secrets outside version control.

## Design

A session-local SQLite database holds page-bounded passages and local embeddings. LangChain connects hybrid retrieval to Gemini. Streamlit presents the paper library, questions and source passages.
