"""Entry point: `python main.py` or `uvicorn main:app --port 8080`."""

import logging
import os

import uvicorn

from router.app import create_app

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("ROUTER_HOST", "127.0.0.1"), port=int(os.environ.get("ROUTER_PORT", "8080")))
