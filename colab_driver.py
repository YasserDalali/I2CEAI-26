#!/usr/bin/env python3
"""Colab vibe-loop driver.

Runs the pipeline stages on Colab; on failure pushes the error log to the
`colab-logs` branch, then waits for a fix commit on `main` and retries.

Usage (from the repo root, normally inside Colab):
  python colab_driver.py [--quick] [--force-all] [--poll-interval 60]
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

STAGES = ["data", "train", "eval"]
STATE_FILE = ".colab_state.json"
LOG_TAIL_LINES = 200


def load_state(root: Path) -> dict:
    path = root / STATE_FILE
    if path.exists():
        return json.loads(path.read_text())
    return {"completed": []}


def save_state(root: Path, state: dict) -> None:
    (root / STATE_FILE).write_text(json.dumps(state))


def stages_to_run(state: dict, force_all: bool = False) -> list[str]:
    if force_all:
        return list(STAGES)
    return [s for s in STAGES if s not in state["completed"]]


def run_streamed(cmd: list[str], tail_lines: int = LOG_TAIL_LINES) -> tuple[int, str]:
    """Run cmd streaming output live; return (exit_code, last tail_lines of output)."""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    tail: deque = deque(maxlen=tail_lines)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
    proc.wait()
    return proc.returncode, "".join(tail)


def run_stage(stage: str, quick: bool) -> tuple[int, str]:
    cmd = [sys.executable, "run_experiment.py", "--stage", stage]
    if quick and stage == "train":
        cmd.append("--quick")
    return run_streamed(cmd)


def gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "none"


def build_status(stage: str, exit_code: int, commit: str, quick: bool, success: bool) -> dict:
    return {
        "status": "SUCCESS" if success else "FAILED",
        "stage": stage,
        "exit_code": exit_code,
        "commit": commit,
        "quick": quick,
        "gpu": gpu_name(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
