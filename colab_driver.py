#!/usr/bin/env python3
"""Colab vibe-loop driver.

Runs the pipeline stages on Colab; on failure pushes the error log to the
`colab-logs` branch, then waits for a fix commit on `main` and retries.

Usage (from the repo root, normally inside Colab):
  python colab_driver.py [--quick] [--force-all] [--poll-interval 60]
"""
from __future__ import annotations

import json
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
