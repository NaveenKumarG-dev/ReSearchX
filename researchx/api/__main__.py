"""Run the ReSearchX FastAPI backend via `python -m researchx.api`."""

import uvicorn
from dotenv import load_dotenv

from .app import create_app
from .config import Settings


def main() -> None:
    load_dotenv()
    settings = Settings.from_env()
    app = create_app(settings=settings)
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
