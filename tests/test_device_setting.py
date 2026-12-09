# -*- coding: utf-8 -*-
"""EVAL_DEVICE: the evaluator on the CPU or the GPU, switched by one setting before it starts.

auto (default) uses the GPU when this PyTorch can, else the CPU; cpu stays on the CPU even with a GPU;
gpu insists on the GPU and stops at startup with the reason when it cannot have one (a GPU setup left
on the CPU would run many times slower, unnoticed). No GPU is needed: torch.cuda is stubbed.

Run:  python -m pytest tests/test_device_setting.py -q
"""

import os
import shutil
import sys

import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline6 as p  # noqa: E402


@pytest.fixture
def machine(monkeypatch):
    """machine(gpu_usable, cuda_build): what torch reports on the machine the service starts on."""
    def set_(gpu_usable, cuda_build="12.8", driver=False):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu_usable)
        monkeypatch.setattr(torch.version, "cuda", cuda_build)
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(shutil, "which", lambda name: "nvidia-smi" if driver and name == "nvidia-smi" else None)
    return set_


@pytest.mark.parametrize("setting", [None, "", "auto", " AUTO "])
def test_auto_takes_the_gpu_when_there_is_one(machine, setting):
    machine(True)
    assert p.use_gpu(setting) is True
    machine(False)
    assert p.use_gpu(setting) is False


def test_cpu_stays_on_the_cpu_on_a_gpu_machine(machine):
    machine(True)
    assert p.use_gpu("cpu") is False and p.use_gpu(" CPU ") is False


@pytest.mark.parametrize("setting", ["gpu", "GPU", "cuda"])
def test_gpu_takes_the_gpu(machine, setting):
    machine(True)
    assert p.use_gpu(setting) is True


def test_gpu_without_one_stops_and_says_why(machine):
    machine(False, cuda_build=None)
    with pytest.raises(RuntimeError, match=r"CPU-only build.*EVAL_DEVICE=cpu"):
        p.use_gpu("gpu")
    machine(False, cuda_build="12.8")
    with pytest.raises(RuntimeError, match="sees no GPU"):
        p.use_gpu("gpu")


def test_a_wrong_setting_stops(machine):
    machine(True)
    with pytest.raises(RuntimeError, match="not a device"):
        p.use_gpu("gpu0")


def test_auto_says_so_when_a_gpu_is_installed_but_this_python_cannot_use_it(machine, monkeypatch):
    said = []
    monkeypatch.setattr(p.logger, "warning", lambda msg, *a, **k: said.append(msg))
    machine(False, cuda_build=None, driver=True)
    assert p.use_gpu("auto") is False
    assert said and "CPU-only build" in said[0]
    said.clear()
    machine(False, cuda_build=None, driver=False)              # no GPU at all: nothing to say
    assert p.use_gpu("auto") is False and not said


def test_health_shows_the_setting_and_the_device(monkeypatch):
    monkeypatch.setattr(p, "INTERNAL_API_TOKEN", "")
    body = TestClient(p.app).get("/health").json()
    assert body["device_setting"] == p.EVAL_DEVICE in ("auto", "cpu", "gpu", "cuda")
    assert body["cuda"] is p.IS_CUDA
