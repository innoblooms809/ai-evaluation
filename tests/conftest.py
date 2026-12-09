"""Test settings: test runs send no LangSmith traces and write no telemetry files.

.env.local turns tracing on for the real server. pipeline6 never lets .env.local override a
variable that is already set, so the values set here (before any test imports pipeline6) win.
Each test keeps the placed model answers (KEY_MAP_CACHE_DIR) in its own folder, so no test
reads another's from disk.
"""
import os
import sys
import tempfile

import pytest

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["TELEMETRY_SAVE"] = "false"
os.environ.setdefault("KEY_MAP_CACHE_DIR", tempfile.mkdtemp(prefix="key-maps-"))


@pytest.fixture(autouse=True)
def _key_maps_per_test(tmp_path, monkeypatch):
    module = sys.modules.get("pipeline6")
    if module is not None:
        monkeypatch.setattr(module, "KEY_MAP_CACHE_DIR", str(tmp_path / "answer_keys"))
    yield
