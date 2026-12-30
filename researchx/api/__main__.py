"""Run the ReSearchX FastAPI backend via `python -m researchx.api`."""

import ipaddress

import uvicorn
from dotenv import load_dotenv

from .app import create_app
from .config import Settings


def main() -> None:
    load_dotenv()
    settings = Settings.from_env()
    if settings.host.lower() != "localhost":
        try:
            loopback = ipaddress.ip_address(settings.host).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise ValueError(
                "ReSearchX has no authentication and must bind to a loopback address."
            )
    app = create_app(settings=settings)
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
