#!/usr/bin/env python3
"""Colab vibe-loop driver.

Runs the pipeline stages on Colab; on failure pushes the error log to the
`colab-logs` branch, then waits for a fix commit on `main` and retries.

Usage (from the repo root, normally inside Colab):
  python colab_driver.py [--quick] [--force-all] [--poll-interval 60]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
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


def head_sha(root: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def remote_main_sha(repo_url: str) -> str:
    out = subprocess.run(
        ["git", "ls-remote", repo_url, "refs/heads/main"],
        capture_output=True, text=True, check=True,
    ).stdout
    return out.split()[0] if out.strip() else ""


def authed_repo_url(root: Path) -> str:
    """Origin URL, with GH_TOKEN injected for GitHub pushes (Colab has no creds)."""
    url = subprocess.run(
        ["git", "-C", str(root), "remote", "get-url", "origin"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    token = os.environ.get("GH_TOKEN", "")
    if token and url.startswith("https://github.com/"):
        return url.replace("https://", f"https://x-access-token:{token}@", 1)
    return url


def push_logs(run_id: str, files: dict, repo_url: str, workdir: Path) -> None:
    """Commit files under <run_id>/ on the colab-logs branch of repo_url."""
    tmp = workdir / "_logs_push"
    if tmp.exists():
        shutil.rmtree(tmp)
    cloned = subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", "colab-logs", repo_url, str(tmp)],
        capture_output=True, text=True,
    )
    if cloned.returncode != 0:  # colab-logs branch doesn't exist yet
        subprocess.run(["git", "init", "-b", "colab-logs", str(tmp)],
                       check=True, capture_output=True)
        subprocess.run(["git", "-C", str(tmp), "remote", "add", "origin", repo_url],
                       check=True)
    for key, val in (("user.email", "colab-driver@vibe.loop"), ("user.name", "Colab Driver")):
        subprocess.run(["git", "-C", str(tmp), "config", key, val], check=True)
    target = tmp / run_id
    target.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (target / name).write_text(content)
    subprocess.run(["git", "-C", str(tmp), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp), "commit", "-m", f"colab log {run_id}"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp), "push", "origin", "colab-logs"],
                   check=True, capture_output=True)
    shutil.rmtree(tmp)


def wait_for_new_commit(repo_url: str, current_sha: str, interval: float = 60.0) -> str:
    print(f"Waiting for a fix commit on main (currently {current_sha[:8]})...", flush=True)
    while True:
        sha = remote_main_sha(repo_url)
        if sha and sha != current_sha:
            print(f"New commit detected: {sha[:8]}", flush=True)
            return sha
        time.sleep(interval)


def sync_to_main(root: Path) -> None:
    subprocess.run(["git", "-C", str(root), "fetch", "origin", "main"], check=True)
    subprocess.run(["git", "-C", str(root), "reset", "--hard", "origin/main"],
                   check=True, capture_output=True)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab vibe-loop driver")
    parser.add_argument("--quick", action="store_true", help="5-epoch yolov8n smoke run")
    parser.add_argument("--force-all", action="store_true", help="rerun completed stages")
    parser.add_argument("--poll-interval", type=float, default=60.0)
    args = parser.parse_args(argv)

    root = Path.cwd()
    repo_url = authed_repo_url(root)
    state = {"completed": []} if args.force_all else load_state(root)

    while True:
        failed = None
        for stage in stages_to_run(state):
            print(f"\n=== STAGE: {stage} ===", flush=True)
            code, output = run_stage(stage, args.quick)
            if code == 0:
                state["completed"].append(stage)
                save_state(root, state)
            else:
                failed = (stage, code, output)
                break

        run_id = "run-" + time.strftime("%Y%m%d-%H%M%S")
        if failed is None:
            files = {
                "status.json": json.dumps(
                    build_status("eval", 0, head_sha(root), args.quick, True), indent=2
                )
            }
            metrics = root / "results" / "experiment_results.json"
            if metrics.exists():
                files["metrics.json"] = metrics.read_text()
            try:
                push_logs(run_id, files, repo_url, root)
            except subprocess.CalledProcessError as exc:
                print(f"WARNING: could not push success report: {exc}", flush=True)
            print("\n=== SUCCESS — pipeline complete, report pushed to colab-logs ===")
            return 0

        stage, code, output = failed
        files = {
            "error.log": output,
            "status.json": json.dumps(
                build_status(stage, code, head_sha(root), args.quick, False), indent=2
            ),
        }
        try:
            push_logs(run_id, files, repo_url, root)
            print(f"\n=== Stage '{stage}' FAILED (exit {code}) — log pushed as {run_id} ===",
                  flush=True)
        except subprocess.CalledProcessError as exc:
            print(f"\nERROR: stage '{stage}' failed AND the log push failed ({exc}).",
                  flush=True)
            print("Check GH_TOKEN in Colab Secrets. Error output above — paste it to your LLM manually.",
                  flush=True)
        wait_for_new_commit(repo_url, head_sha(root), args.poll_interval)
        sync_to_main(root)


if __name__ == "__main__":
    sys.exit(main())
