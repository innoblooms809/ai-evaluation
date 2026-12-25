"""Shared evaluator configuration and connection-only OCR failover."""
import logging
import os
import sys
from urllib.parse import urlsplit

import httpx


def _load_local_env(path: str) -> None:
    """KEY=VALUE lines of the git-ignored .env (secrets such as the LangSmith key) into the
    environment; a variable already set in the real environment wins. Read before langgraph and
    langsmith are imported, so they see it."""
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip().removeprefix("export ").strip()
                if key and key not in os.environ:
                    os.environ[key] = value.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[pipeline6] Could not read {path}: {e}", file=sys.stderr)


_load_local_env(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

OCR_SERVER_URL = os.getenv("OCR_SERVER_URL", "").strip() or "http://localhost:8000/ocrOutput"
OCR_FALLBACK_URL = os.getenv("OCR_FALLBACK_URL", "").strip()


def telemetry_url(server):
    parts = urlsplit(server)
    return f"{parts.scheme}://{parts.netloc}/telemetry/documents"


async def request_ocr(send, *, telemetry=False):
    """Retry only a failed connection, never an accepted upload or HTTP error."""
    override = os.getenv("OCR_TELEMETRY_URL", "").strip() if telemetry else ""
    primary = override or (telemetry_url(OCR_SERVER_URL) if telemetry else OCR_SERVER_URL)
    try:
        return primary, await send(primary)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        if override or not OCR_FALLBACK_URL:
            raise
        fallback = telemetry_url(OCR_FALLBACK_URL) if telemetry else OCR_FALLBACK_URL
        if fallback == primary:
            raise
        logging.getLogger(__name__).warning("Primary OCR connection failed, using configured fallback")
        return fallback, await send(fallback)
