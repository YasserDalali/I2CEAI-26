"""Tests for the Colab vibe-loop driver. No GPU or network required."""
from __future__ import annotations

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
