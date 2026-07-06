#!/usr/bin/env python3
"""Generate PPE_Colab.ipynb. Edit the cells here, then: python gen_notebook.py"""
import json
from pathlib import Path

REPO_SLUG = "YasserDalali/research-ppe"
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
CLONE_DIR = "/content/research-ppe"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = [
    md(f"""# PPE Detection — Colab GPU Training (vibe loop)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO_SLUG}/blob/main/PPE_Colab.ipynb)

**One-time setup:** Runtime > Change runtime type > **T4 GPU**. Then add secrets in the 🔑 panel (left sidebar), with *Notebook access* enabled:
- `ROBOFLOW_API_KEY` — from https://app.roboflow.com/settings/api
- `GH_TOKEN` — fine-grained GitHub PAT with **Contents: read/write** on `{REPO_SLUG}` only ([create here](https://github.com/settings/personal-access-tokens/new))
- `KAGGLE_USERNAME` / `KAGGLE_KEY` — optional, for the Kaggle datasets

**Then just Runtime > Run all.** If a stage fails, the error is pushed to the `colab-logs` branch for the local LLM to fix; this notebook waits and retries automatically when a fix lands on `main`."""),
    code(f"""# 1. Get the code + dependencies
import os
if not os.path.exists("{CLONE_DIR}"):
    !git clone {REPO_URL} {CLONE_DIR}
%cd {CLONE_DIR}
!git fetch origin main && git reset --hard origin/main
!pip install -q -r requirements.txt"""),
    code("""# 2. Secrets -> environment
import os
from google.colab import userdata

def need(key):
    try:
        value = userdata.get(key)
    except Exception:
        value = None
    if not value:
        raise RuntimeError(
            f"Missing secret '{key}'. Add it in the \\U0001F511 Secrets panel "
            "(left sidebar) and enable notebook access, then rerun this cell."
        )
    return value

os.environ["ROBOFLOW_API_KEY"] = need("ROBOFLOW_API_KEY")
os.environ["GH_TOKEN"] = need("GH_TOKEN")
for opt in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        value = userdata.get(opt)
        if value:
            os.environ[opt] = value
    except Exception:
        pass
print("Secrets loaded.")"""),
    code("""# 3. GPU check
import torch
!nvidia-smi
assert torch.cuda.is_available(), (
    "No GPU! Runtime > Change runtime type > T4 GPU, then Runtime > Run all again."
)"""),
    code("""# 4. Run the pipeline (vibe loop: auto-reports errors, auto-retries on fixes)
QUICK = False      # True = 5-epoch yolov8n smoke test
FORCE_ALL = False  # True = rerun stages that already completed this session

flags = []
if QUICK:
    flags.append("--quick")
if FORCE_ALL:
    flags.append("--force-all")
!python colab_driver.py {" ".join(flags)}"""),
    code("""# 5. Save results: Google Drive + zip download
import shutil, time
from pathlib import Path

stamp = time.strftime("%Y%m%d-%H%M%S")
staging = Path(f"/content/ppe-results-{stamp}")
for src in ("results", "runs/detect"):
    if Path(src).exists():
        shutil.copytree(src, staging / src, dirs_exist_ok=True)

try:
    from google.colab import drive
    drive.mount("/content/drive")
    dest = Path("/content/drive/MyDrive/PPE-research") / stamp
    shutil.copytree(staging, dest)
    print("Saved to Drive:", dest)
except Exception as exc:
    print("Drive skipped:", exc)

zip_path = shutil.make_archive(str(staging), "zip", staging)
from google.colab import files
files.download(zip_path)"""),
]

NOTEBOOK = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU",
    },
    "cells": CELLS,
}

if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "PPE_Colab.ipynb"
    out.write_text(json.dumps(NOTEBOOK, indent=1))
    print(f"Wrote {out}")
