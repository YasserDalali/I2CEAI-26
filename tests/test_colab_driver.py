"""Tests for the Colab vibe-loop driver. No GPU or network required."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import colab_driver

GIT_ID = ["-c", "user.email=test@test", "-c", "user.name=Test"]


def make_seeded_origin(tmp_path: Path) -> Path:
    """Bare repo with one commit on main, acting as GitHub."""
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(origin)],
                   check=True, capture_output=True)
    seed = tmp_path / "seed"
    subprocess.run(["git", "clone", str(origin), str(seed)], check=True, capture_output=True)
    (seed / "hello.txt").write_text("hi\n")
    subprocess.run(["git", "-C", str(seed), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(seed), *GIT_ID, "commit", "-m", "seed"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(seed), "push", "origin", "main"],
                   check=True, capture_output=True)
    return origin


def clone_repo(origin: Path, dest: Path) -> Path:
    subprocess.run(["git", "clone", str(origin), str(dest)], check=True, capture_output=True)
    return dest


def branch_file(origin: Path, branch: str, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(origin), "show", f"{branch}:{path}"],
        check=True, capture_output=True, text=True,
    ).stdout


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


def test_remote_main_sha_matches_head(tmp_path):
    origin = make_seeded_origin(tmp_path)
    work = clone_repo(origin, tmp_path / "work")
    assert colab_driver.remote_main_sha(str(origin)) == colab_driver.head_sha(work)


def test_push_logs_creates_branch_and_files(tmp_path):
    origin = make_seeded_origin(tmp_path)
    work = clone_repo(origin, tmp_path / "work")
    colab_driver.push_logs(
        "run-001", {"error.log": "boom\n", "status.json": "{}"}, str(origin), work
    )
    assert branch_file(origin, "colab-logs", "run-001/error.log") == "boom\n"
    # second push appends to the existing branch
    colab_driver.push_logs("run-002", {"error.log": "boom2\n"}, str(origin), work)
    assert branch_file(origin, "colab-logs", "run-001/error.log") == "boom\n"
    assert branch_file(origin, "colab-logs", "run-002/error.log") == "boom2\n"
    assert not (work / "_logs_push").exists()


def test_wait_for_new_commit_returns_on_change(tmp_path):
    origin = make_seeded_origin(tmp_path)
    work = clone_repo(origin, tmp_path / "work")
    old_sha = colab_driver.head_sha(work)
    (work / "fix.txt").write_text("fixed\n")
    subprocess.run(["git", "-C", str(work), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(work), *GIT_ID, "commit", "-m", "fix"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(work), "push", "origin", "main"],
                   check=True, capture_output=True)
    new_sha = colab_driver.wait_for_new_commit(str(origin), old_sha, interval=0.05)
    assert new_sha == colab_driver.head_sha(work)


def test_sync_to_main_resets_to_origin(tmp_path):
    origin = make_seeded_origin(tmp_path)
    a = clone_repo(origin, tmp_path / "a")
    b = clone_repo(origin, tmp_path / "b")
    (b / "hello.txt").write_text("updated\n")
    subprocess.run(["git", "-C", str(b), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(b), *GIT_ID, "commit", "-m", "update"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(b), "push", "origin", "main"],
                   check=True, capture_output=True)
    colab_driver.sync_to_main(a)
    assert (a / "hello.txt").read_text() == "updated\n"


def test_authed_repo_url_injects_token(tmp_path, monkeypatch):
    origin = make_seeded_origin(tmp_path)
    work = clone_repo(origin, tmp_path / "work")
    subprocess.run(["git", "-C", str(work), "remote", "set-url", "origin",
                    "https://github.com/YasserDalali/research-ppe.git"], check=True)
    monkeypatch.setenv("GH_TOKEN", "tok123")
    url = colab_driver.authed_repo_url(work)
    assert url == "https://x-access-token:tok123@github.com/YasserDalali/research-ppe.git"


def test_authed_repo_url_passthrough_for_local_paths(tmp_path):
    origin = make_seeded_origin(tmp_path)
    work = clone_repo(origin, tmp_path / "work")
    assert colab_driver.authed_repo_url(work) == str(origin)


def test_main_success_reports_to_colab_logs(tmp_path, monkeypatch):
    origin = make_seeded_origin(tmp_path)
    work = clone_repo(origin, tmp_path / "work")
    monkeypatch.chdir(work)
    monkeypatch.setattr(colab_driver, "run_stage", lambda stage, quick: (0, f"{stage} ok\n"))

    rc = colab_driver.main([])

    assert rc == 0
    listing = subprocess.run(
        ["git", "-C", str(origin), "ls-tree", "--name-only", "colab-logs"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    assert len(listing) == 1 and listing[0].startswith("run-")
    status = json.loads(branch_file(origin, "colab-logs", f"{listing[0]}/status.json"))
    assert status["status"] == "SUCCESS"
    # all stages recorded complete
    assert colab_driver.load_state(work)["completed"] == ["data", "train", "eval"]


def test_main_failure_pushes_error_log_and_waits(tmp_path, monkeypatch):
    origin = make_seeded_origin(tmp_path)
    work = clone_repo(origin, tmp_path / "work")
    monkeypatch.chdir(work)

    def fake_stage(stage, quick):
        return (0, "ok\n") if stage == "data" else (1, "Traceback: CUDA out of memory\n")

    waited = {}

    def fake_wait(repo_url, sha, interval=60.0):
        waited["called"] = True
        raise KeyboardInterrupt  # stop the loop instead of waiting forever

    monkeypatch.setattr(colab_driver, "run_stage", fake_stage)
    monkeypatch.setattr(colab_driver, "wait_for_new_commit", fake_wait)

    try:
        colab_driver.main(["--poll-interval", "0.05"])
    except KeyboardInterrupt:
        pass

    assert waited.get("called") is True
    listing = subprocess.run(
        ["git", "-C", str(origin), "ls-tree", "--name-only", "colab-logs"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    assert len(listing) == 1
    status = json.loads(branch_file(origin, "colab-logs", f"{listing[0]}/status.json"))
    assert status["status"] == "FAILED"
    assert status["stage"] == "train"
    error_log = branch_file(origin, "colab-logs", f"{listing[0]}/error.log")
    assert "CUDA out of memory" in error_log
    # data stage completion survives so the retry resumes from train
    assert colab_driver.load_state(work)["completed"] == ["data"]


def test_notebook_is_valid_and_thin():
    nb = json.loads(Path(__file__).resolve().parents[1].joinpath("PPE_Colab.ipynb").read_text())
    assert nb["nbformat"] == 4
    sources = ["".join(c["source"]) for c in nb["cells"]]
    joined = "\n".join(sources)
    assert "colab_driver.py" in joined            # runs the driver, not inline code
    assert "userdata" in joined                    # reads Colab Secrets
    assert "YasserDalali/research-ppe" in joined   # clones the right repo
    assert len(nb["cells"]) <= 10                  # stays thin
