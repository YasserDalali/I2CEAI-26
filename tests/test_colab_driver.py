"""Tests for the Colab vibe-loop driver. No GPU or network required."""
from __future__ import annotations

import sys

import colab_driver


def test_stages_to_run_all_when_fresh():
    assert colab_driver.stages_to_run({"completed": []}) == ["data", "train", "eval"]


def test_stages_to_run_skips_completed():
    assert colab_driver.stages_to_run({"completed": ["data"]}) == ["train", "eval"]


def test_stages_to_run_force_all_ignores_completed():
    state = {"completed": ["data", "train"]}
    assert colab_driver.stages_to_run(state, force_all=True) == ["data", "train", "eval"]


def test_state_roundtrip(tmp_path):
    assert colab_driver.load_state(tmp_path) == {"completed": []}
    colab_driver.save_state(tmp_path, {"completed": ["data"]})
    assert colab_driver.load_state(tmp_path) == {"completed": ["data"]}
    assert (tmp_path / colab_driver.STATE_FILE).exists()


def test_run_streamed_captures_tail_and_exit_code():
    code, tail = colab_driver.run_streamed(
        [sys.executable, "-c", "print('line-a'); print('line-b'); raise SystemExit(3)"]
    )
    assert code == 3
    assert "line-a" in tail and "line-b" in tail


def test_run_streamed_keeps_only_last_lines():
    code, tail = colab_driver.run_streamed(
        [sys.executable, "-c", "print('old'); print('new')"], tail_lines=1
    )
    assert code == 0
    assert "new" in tail and "old" not in tail


def test_build_status_failed():
    s = colab_driver.build_status("train", 1, "abc123", quick=True, success=False)
    assert s["status"] == "FAILED"
    assert s["stage"] == "train"
    assert s["exit_code"] == 1
    assert s["commit"] == "abc123"
    assert s["quick"] is True
    assert "timestamp" in s and "gpu" in s


def test_build_status_success():
    s = colab_driver.build_status("eval", 0, "abc123", quick=False, success=True)
    assert s["status"] == "SUCCESS"
