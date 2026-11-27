"""Test settings: test runs send no LangSmith traces and write no telemetry files.

.env.local turns tracing on for the real server. pipeline6 never lets .env.local override a
variable that is already set, so the values set here (before any test imports pipeline6) win.
"""
import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["TELEMETRY_SAVE"] = "false"
