"""log_files.py (the console messages in daily files) and how long telemetry.py keeps its record
files. Synthetic messages and temporary folders only: nothing here touches the real logs/ folder."""
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import log_files
import telemetry

ROOT = Path(__file__).resolve().parents[1]


def _touch(folder: Path, name: str) -> Path:
    path = folder / name
    path.write_text("x\n", encoding="utf-8")
    return path


def _record(message: str, when: datetime) -> logging.LogRecord:
    record = logging.LogRecord("pipeline6.test", logging.INFO, __file__, 1, message, None, None)
    record.created = when.timestamp()
    return record


# ── Reading a setting ───────────────────────────────────────────────────────────

def test_a_setting_may_carry_a_note_and_a_typo_means_the_default(monkeypatch, caplog):
    monkeypatch.setenv("X_DAYS", "30   # a month")
    assert log_files.env_int("X_DAYS", 14) == 30
    monkeypatch.setenv("X_DAYS", "'45'")
    assert log_files.env_int("X_DAYS", 14) == 45
    monkeypatch.setenv("X_DAYS", "0")
    assert log_files.env_int("X_DAYS", 14) == 0
    with caplog.at_level(logging.WARNING, logger="log_files"):
        monkeypatch.setenv("X_DAYS", "thirty")
        assert log_files.env_int("X_DAYS", 14) == 14
        monkeypatch.setenv("X_DAYS", "-3")
        assert log_files.env_int("X_DAYS", 14) == 14
    assert "not a whole number" in caplog.text and "less than 0" in caplog.text
    monkeypatch.setenv("X_DAYS", "")
    assert log_files.env_int("X_DAYS", 14) == 14
    monkeypatch.delenv("X_DAYS")
    assert log_files.env_int("X_DAYS", 14) == 14

    monkeypatch.setenv("X_FLAG", "false   # not now")
    assert log_files.env_flag("X_FLAG", True) is False
    monkeypatch.setenv("X_FLAG", "Yes")
    assert log_files.env_flag("X_FLAG", False) is True
    monkeypatch.setenv("X_FLAG", "maybe")
    assert log_files.env_flag("X_FLAG", True) is True

    monkeypatch.setenv("X_DIR", r"D:\exam logs  # the big disk")
    assert log_files.env_text("X_DIR") == r"D:\exam logs"


def test_telemetry_reads_its_settings_the_same_way():
    env = dict(os.environ, TELEMETRY_SAVE="false   # tests", LANGSMITH_TRACING="false",
               TELEMETRY_KEEP_DAYS="30  # a month", TELEMETRY_KEEP_RUNS="0")
    out = subprocess.run([sys.executable, "-c",
                          "import telemetry; print(telemetry.KEEP_DAYS, telemetry.KEEP_RUNS, telemetry.SAVE)"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert out.stdout.split() == ["30", "100", "False"], out.stderr
    assert "TELEMETRY_KEEP_RUNS=0 is less than 1" in out.stderr


# ── Old files ───────────────────────────────────────────────────────────────────

def test_old_files_go_and_the_days_asked_for_stay(tmp_path):
    for day in ("2026-11-30", "2026-12-01", "2026-12-15"):
        _touch(tmp_path, f"runs-{day}.jsonl")
    others = [_touch(tmp_path, "runs-notes.jsonl"), _touch(tmp_path, "ocr-2020-01-01.jsonl"),
              _touch(tmp_path, "runs-2020-01-01.jsonl.tmp")]
    assert log_files.remove_older_than(tmp_path, "runs-", ".jsonl", 14, today="2026-12-15") == 1
    left = {p.name for p in tmp_path.iterdir()}
    assert "runs-2026-11-30.jsonl" not in left
    assert {"runs-2026-12-01.jsonl", "runs-2026-12-15.jsonl"} <= left
    assert all(p.exists() for p in others)
    assert log_files.remove_older_than(tmp_path, "runs-", ".jsonl", 0, today="2030-01-01") == 0
    assert (tmp_path / "runs-2026-12-01.jsonl").exists()


# ── The daily files ─────────────────────────────────────────────────────────────

def test_one_file_per_day_and_old_ones_deleted(tmp_path):
    old = _touch(tmp_path, "pipeline6-2026-11-01.log")
    kept = _touch(tmp_path, "pipeline6-2026-11-25.log")
    notes = _touch(tmp_path, "pipeline6-notes.log")
    handler = log_files.DailyFileHandler(tmp_path, "pipeline6", keep_days=14)
    handler.setFormatter(logging.Formatter("%(message)s"))
    try:
        handler.handle(_record("first", datetime(2026, 12, 8, 23, 59, 59)))
        handler.handle(_record("second", datetime(2026, 12, 9, 0, 0, 1)))
    finally:
        handler.close()
    assert (tmp_path / "pipeline6-2026-12-08.log").read_text(encoding="utf-8") == "first\n"
    assert (tmp_path / "pipeline6-2026-12-09.log").read_text(encoding="utf-8") == "second\n"
    assert not old.exists() and kept.exists() and notes.exists()


def test_zero_days_keeps_every_file(tmp_path):
    old = _touch(tmp_path, "pipeline6-2020-01-01.log")
    handler = log_files.DailyFileHandler(tmp_path, "pipeline6", keep_days=0)
    try:
        handler.handle(_record("x", datetime(2026, 12, 8, 12)))
    finally:
        handler.close()
    assert old.exists()


def test_a_file_that_cannot_be_written_never_stops_the_server(tmp_path, capsys):
    not_a_folder = _touch(tmp_path, "not-a-folder")
    handler = log_files.DailyFileHandler(not_a_folder, "pipeline6", keep_days=14)
    try:
        handler.handle(_record("one", datetime(2026, 12, 8, 12)))
        handler.handle(_record("two", datetime(2026, 12, 8, 12, 1)))
    finally:
        handler.close()
    assert capsys.readouterr().err.count("Could not write") == 1     # said once, no exception


# ── Starting and stopping ───────────────────────────────────────────────────────

@pytest.fixture
def saving(tmp_path, monkeypatch, caplog):
    """start() as the server calls it, but writing to a temporary folder."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(log_files, "_running_tests", lambda: False)
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("LOG_KEEP_DAYS", "7")
    monkeypatch.delenv("LOG_SAVE", raising=False)
    log_files.stop()
    yield tmp_path
    log_files.stop()


def _today_file(folder: Path) -> Path:
    return folder / f"pipeline6-{datetime.now():%Y-%m-%d}.log"


def test_start_copies_the_console_messages_once(saving):
    first = log_files.start("pipeline6", loggers=("",))
    log_files.start("pipeline6", loggers=("",))                    # a second start adds nothing
    logging.getLogger("pipeline6.test").warning("a synthetic warning")
    text = _today_file(saving).read_text(encoding="utf-8")
    assert first["saving"] is True and first["keep_days"] == 7 and first["file"] == str(_today_file(saving))
    assert text.count("a synthetic warning") == 1
    assert "kept 7 days; set LOG_KEEP_DAYS to change, 0 keeps them all" in text


def test_a_logger_that_reaches_the_root_is_not_written_twice(saving):
    named = logging.getLogger("test_log_files.uvicorn_like")
    try:
        named.propagate = True
        log_files.start("pipeline6", loggers=("", named.name))
        assert log_files._handler not in named.handlers            # the root's copy is enough
        named.warning("passes through the root")
        named.propagate = False                                    # as uvicorn sets up its loggers
        log_files.start("pipeline6", loggers=("", named.name))
        assert log_files._handler in named.handlers
        named.warning("its own copy")
    finally:
        named.propagate = True
    text = _today_file(saving).read_text(encoding="utf-8")
    assert text.count("passes through the root") == 1 and text.count("its own copy") == 1


def test_nothing_is_saved_when_turned_off_or_under_tests(saving, monkeypatch):
    monkeypatch.setenv("LOG_SAVE", "false   # not now")
    off = log_files.start("pipeline6", loggers=("",))
    assert off["saving"] is False and off["off_reason"] == "LOG_SAVE=false" and off["file"] is None
    monkeypatch.delenv("LOG_SAVE")
    monkeypatch.setattr(log_files, "_running_tests", lambda: True)
    off = log_files.start("pipeline6", loggers=("",))
    assert off["saving"] is False and off["off_reason"] == "tests are running"
    logging.getLogger("pipeline6.test").warning("never saved")
    assert not any(saving.iterdir())


def test_a_relative_folder_is_inside_the_project(monkeypatch):
    monkeypatch.setattr(log_files, "_running_tests", lambda: True)    # read the settings, write nothing
    monkeypatch.setenv("LOG_DIR", "some-logs")
    assert log_files.start("pipeline6", loggers=())["folder"] == str(ROOT / "some-logs")
    assert not (ROOT / "some-logs").exists()


def test_the_server_imported_by_tests_writes_no_log_files():
    import pipeline6 as p
    assert not any(isinstance(h, log_files.DailyFileHandler) for h in logging.getLogger().handlers)
    settings = p._evaluator_settings()
    assert settings["log_files"]["saving"] is False and settings["log_files"]["file"] is None
    assert settings["telemetry_keep_days"] == telemetry.KEEP_DAYS


# ── The record files (telemetry.py) ─────────────────────────────────────────────

@pytest.fixture
def record_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry, "DIR", tmp_path)
    monkeypatch.setattr(telemetry, "SAVE", True)
    monkeypatch.setattr(telemetry, "_history_loaded", True)
    monkeypatch.setattr(telemetry, "_cleaned_on", None)
    saved = dict(telemetry._runs)
    telemetry._runs.clear()
    yield tmp_path
    telemetry._runs.clear()
    telemetry._runs.update(saved)


def test_record_files_stay_for_the_days_set(record_dir, monkeypatch):
    today = datetime.now()
    old = _touch(record_dir, f"runs-{today - timedelta(days=40):%Y-%m-%d}.jsonl")
    recent = _touch(record_dir, f"runs-{today - timedelta(days=3):%Y-%m-%d}.jsonl")
    monkeypatch.setattr(telemetry, "KEEP_DAYS", 0)
    telemetry._remove_old_files()
    assert old.exists() and recent.exists()                        # 0 keeps them all
    monkeypatch.setattr(telemetry, "KEEP_DAYS", 30)
    telemetry._remove_old_files()
    assert not old.exists() and recent.exists()


def test_old_record_files_go_when_a_new_day_begins(record_dir, monkeypatch):
    today = datetime.now()
    old = _touch(record_dir, f"runs-{today - timedelta(days=40):%Y-%m-%d}.jsonl")
    monkeypatch.setattr(telemetry, "KEEP_DAYS", 14)
    monkeypatch.setattr(telemetry, "_cleaned_on", "2000-01-01")    # last cleaned on an earlier day
    token = telemetry.start_run("day-run", exam_id="E")
    telemetry.finish_run("day-run", token)
    assert not old.exists()
    assert telemetry._cleaned_on == f"{today:%Y-%m-%d}"
    assert (record_dir / f"runs-{today:%Y-%m-%d}.jsonl").exists()
