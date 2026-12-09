"""
log_files.py — the server's console messages, also saved to one file per day.

What the console window shows (this server's messages, warnings and errors, and uvicorn's own;
not the one line per web request) is also written to <folder>/<name>-YYYY-MM-DD.log. A new file
starts each day and files are never renamed, so it works on Windows while a file is open elsewhere.

Settings, read when the server starts (environment variables or the server's .env.local):
    LOG_SAVE=false      no files (the console is unchanged)
    LOG_DIR=<folder>    where the files go (default: logs/ next to this file, which git ignores;
                        a relative folder is taken from this file's folder)
    LOG_KEEP_DAYS=14    files dated more than this many days ago are deleted; 0 keeps them all
start(name, env_prefix="OCR_") reads the same settings with that prefix (OCR_LOG_SAVE, ...).

The files hold what the console shows, which can include short parts of student answers: keep the
folder on the school's machines. Tests never write them. Nothing here may stop the server: a file
that cannot be written is reported on the console and skipped.

env_text / env_flag / env_int read a setting forgivingly — a trailing "# note" is ignored, and a
value that is not valid falls back to the default with a warning — for this module and telemetry.py.
"""
from __future__ import annotations

import logging
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

_ROOT = Path(__file__).resolve().parent
FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DEFAULT_KEEP_DAYS = 14
_log = logging.getLogger("log_files")


# ── Reading a setting ───────────────────────────────────────────────────────────

def env_text(name: str) -> Optional[str]:
    """The setting without a trailing " # note" or quotes; None when it is unset or empty."""
    raw = os.getenv(name)
    if raw is None:
        return None
    value = re.split(r"\s#", raw, maxsplit=1)[0].strip().strip("\"'").strip()
    return value or None


def env_flag(name: str, default: bool) -> bool:
    """true / yes / on / 1 or false / no / off / 0; anything else (or nothing) is the default."""
    value = env_text(name)
    if value is None:
        return default
    v = value.lower()
    if v in ("true", "yes", "on", "1"):
        return True
    if v in ("false", "no", "off", "0"):
        return False
    _log.warning(f"{name}={value!r} is not true or false: using {str(default).lower()}")
    return default


def env_int(name: str, default: int, minimum: int = 0) -> int:
    """A whole number of at least `minimum`; anything else (or nothing) is the default."""
    value = env_text(name)
    if value is None:
        return default
    try:
        number = int(value)
    except ValueError:
        _log.warning(f"{name}={value!r} is not a whole number: using {default}")
        return default
    if number < minimum:
        _log.warning(f"{name}={number} is less than {minimum}: using {default}")
        return default
    return number


# ── Old files ───────────────────────────────────────────────────────────────────

def remove_older_than(folder: Path, prefix: str, suffix: str, keep_days: int,
                      today: Optional[str] = None) -> int:
    """Delete <folder>/<prefix>YYYY-MM-DD<suffix> files dated more than `keep_days` days before
    today (14 on Dec 15 keeps Dec 1 onwards). keep_days 0 deletes nothing. A file that cannot be
    deleted now (open in an editor on Windows) is tried again next time. Returns how many went."""
    folder = Path(folder)
    if keep_days <= 0 or not folder.is_dir():
        return 0
    base = datetime.strptime(today, "%Y-%m-%d") if today else datetime.now()
    cutoff = (base - timedelta(days=keep_days)).strftime("%Y-%m-%d")
    removed = 0
    for f in folder.glob(f"{prefix}[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]{suffix}"):
        if f.name[len(prefix):len(prefix) + 10] < cutoff:
            try:
                f.unlink()
                removed += 1
            except OSError:
                pass
    return removed


# ── The daily files ─────────────────────────────────────────────────────────────

class DailyFileHandler(logging.Handler):
    """Writes each message to <folder>/<name>-YYYY-MM-DD.log, the file of the day it was logged."""

    def __init__(self, folder: Path, name: str, keep_days: int):
        super().__init__()
        self.folder = Path(folder)
        self.file_prefix = f"{name}-"
        self.keep_days = keep_days
        self._day: Optional[str] = None
        self._stream = None
        self._error_day: Optional[str] = None

    def path_for(self, day: str) -> Path:
        return self.folder / f"{self.file_prefix}{day}.log"

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
        except Exception:
            self.handleError(record)      # a broken log call, reported the standard way
            return
        day = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d")
        try:
            if day != self._day or self._stream is None:
                self._open(day)
            self._stream.write(line + "\n")
            self._stream.flush()
        except Exception as e:
            self._close()
            if self._error_day != day:    # said once a day; the server goes on
                self._error_day = day
                try:
                    sys.stderr.write(f"[log_files] Could not write {self.path_for(day)}: {e}\n")
                except Exception:
                    pass

    def _open(self, day: str) -> None:
        self._close()
        self.folder.mkdir(parents=True, exist_ok=True)
        self._stream = open(self.path_for(day), "a", encoding="utf-8", errors="backslashreplace")
        self._day = day
        remove_older_than(self.folder, self.file_prefix, ".log", self.keep_days, today=day)

    def _close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
        self._stream = None
        self._day = None

    def close(self) -> None:
        self.acquire()
        try:
            self._close()
        finally:
            self.release()
        super().close()


# ── Starting and stopping ───────────────────────────────────────────────────────

_handler: Optional[DailyFileHandler] = None
_state: Dict[str, Any] = {"saving": False, "off_reason": "not started", "folder": None,
                          "keep_days": None, "settings": {}}


def _running_tests() -> bool:
    """Tests import the server too: their made-up evaluations must never reach its log files."""
    return "pytest" in sys.modules


def start(name: str, env_prefix: str = "", loggers: Iterable[str] = ("", "uvicorn")) -> Dict[str, Any]:
    """Copy the console messages of `loggers` (the root logger and uvicorn's) to the daily files.
    A named logger that passes its messages on to the root is skipped: they reach the files there.
    Safe to call more than once. Returns status()."""
    global _handler
    settings = {"save": f"{env_prefix}LOG_SAVE", "folder": f"{env_prefix}LOG_DIR",
                "keep_days": f"{env_prefix}LOG_KEEP_DAYS"}
    folder = Path(env_text(settings["folder"]) or "logs")
    if not folder.is_absolute():          # relative to this project, not to where the server was started
        folder = _ROOT / folder
    keep_days = env_int(settings["keep_days"], DEFAULT_KEEP_DAYS, minimum=0)
    if _handler is not None:              # already saving: the first settings stay
        folder, keep_days = _handler.folder, _handler.keep_days
    _state.update(settings=settings, folder=str(folder), keep_days=keep_days)
    if _running_tests():
        _state.update(saving=False, off_reason="tests are running")
        return status()
    if _handler is None and not env_flag(settings["save"], True):
        _state.update(saving=False, off_reason=f"{settings['save']}=false")
        return status()
    first = _handler is None
    if first:
        _handler = DailyFileHandler(folder, name, keep_days)
        _handler.setFormatter(logging.Formatter(FORMAT))
    for logger_name in loggers:
        lg = logging.getLogger(logger_name)
        if logger_name and lg.propagate:
            continue
        if _handler not in lg.handlers:
            lg.addHandler(_handler)
    _state.update(saving=True, off_reason=None)
    if first:
        kept = "kept for good" if keep_days == 0 else f"kept {keep_days} days"
        _log.info(f"These messages are also saved to {folder}{os.sep}{name}-YYYY-MM-DD.log "
                  f"({kept}; set {settings['keep_days']} to change, 0 keeps them all)")
    return status()


def stop() -> None:
    """Stop copying messages to the files."""
    global _handler
    if _handler is None:
        return
    loggers = [logging.getLogger()] + [lg for lg in logging.Logger.manager.loggerDict.values()
                                       if isinstance(lg, logging.Logger)]
    for lg in loggers:
        if _handler in lg.handlers:
            lg.removeHandler(_handler)
    _handler.close()
    _handler = None
    _state.update(saving=False, off_reason="stopped")


def status() -> Dict[str, Any]:
    """Whether the messages are being saved, where, for how many days, and today's file."""
    s = dict(_state)
    s["file"] = str(_handler.path_for(datetime.now().strftime("%Y-%m-%d"))) if _handler and s["saving"] else None
    return s
