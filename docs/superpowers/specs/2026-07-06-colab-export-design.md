# Design: Local → Google Colab GPU Training Flow

**Date:** 2026-07-06
**Status:** Approved
**Goal:** One command exports the local PPE research pipeline to Google Colab so YOLOv8/YOLOv4 training runs on Colab GPUs, with results returned to the local machine.

## Context

The repo contains a local Python pipeline (`run_experiment.py`, `config.py`, `data_pipeline.py`, `train_models.py`, `evaluate.py`, `stats_tests.py`) and a 27KB Colab notebook (`PPE_YOLOv8_YOLOv4_Colab.ipynb`) that duplicates the pipeline code inline, so local changes never reach Colab. Google Colab has no official public API for pushing code or executing notebooks programmatically; integration must go through a source Colab can pull from. GitHub was chosen as that bridge.

## Decisions (made with user)

| Decision | Choice |
|---|---|
| Sync trigger | One command, run manually when ready to train |
| Bridge | GitHub — Colab opens notebook from repo and clones it |
| Repo visibility | Public (secrets stay in gitignored `.env`) |
| Sync mechanism | Commit & push to `main`; each Colab run maps to a real commit |
| Notebook shape | Thin launcher replacing the fat notebook; pipeline modules are the single source of truth |
| Secrets in Colab | Colab Secrets panel, read via `google.colab.userdata` |
| Results return | Auto-copy to Google Drive folder + zip download at end of run |

## Architecture & data flow

```
local edits ──▶ ./sync_colab.sh "msg" ──▶ GitHub main (public repo)
                                              │
              user opens the printed link ────▼
              colab.research.google.com/github/<user>/<repo>/blob/main/PPE_Colab.ipynb
                                              │
              Colab: clone repo → pip install → read Colab Secrets → run pipeline stages
                                              │
              outputs ──▶ Google Drive (PPE-research/<timestamp>/) + results.zip download
                                              │
              user unzips into local results/ ──▶ local analysis
```

Pushing is exporting: Colab always clones fresh `main`, so there is no drift and no sync daemon.

## Components

### 1. `sync_colab.sh` (new, ~40 lines bash)

- First run: creates the public GitHub repo with `gh repo create research-ppe --public --source=. --push` (under the `YasserDalali` account); subsequent runs skip this (remote exists).
- Every run: `git add -A` → `git commit -m "<arg or timestamped default>"` → `git push` → print the `colab.research.google.com/github/...` URL for `PPE_Colab.ipynb`.
- Safety: before every push, verify `.env` is ignored (`git check-ignore .env`); abort if not.
- "Nothing to commit" is not an error — still push (no-op) and print the link.

### 2. `PPE_Colab.ipynb` (new thin launcher; the old `PPE_YOLOv8_YOLOv4_Colab.ipynb` is deleted)

Approximately 8 short cells; all real logic lives in the repo's Python modules:

1. Title + "Open in Colab" badge + instructions (select GPU runtime).
2. Clone repo + `pip install -r requirements.txt`.
3. Read `ROBOFLOW_API_KEY` (required) and `KAGGLE_USERNAME`/`KAGGLE_KEY` (optional) from Colab Secrets via `userdata.get()`; export as env vars. Fail fast with a message pointing at the 🔑 panel if the required secret is missing.
4. GPU check (`nvidia-smi` + torch CUDA assert with readable failure).
5. Data stage: `python run_experiment.py --stage data`.
6. Train stage: `python run_experiment.py --stage train`, with a `QUICK = False` toggle cell variable that adds `--quick` (5 epochs, yolov8n) for smoke tests.
7. Eval stage: `python run_experiment.py --stage eval`.
8. Persist results: copy `runs/` and `results/` to `Drive/PPE-research/<timestamp>/`; also build `results.zip` and trigger browser download. Drive step is skippable (declined mount) — zip always works.

### 3. Unchanged code

- Pipeline modules need no changes: `config.py` is env-driven and all paths are repo-relative, which works identically inside the Colab clone.
- `run_colab_dryrun.py` stays as-is.

### 4. Documentation

- README section (create README.md if absent) documenting the loop: edit → `./sync_colab.sh` → open link → Runtime > Run all → download zip → unzip into local `results/`.
- One-time setup steps: `gh auth login`, adding secrets to Colab's Secrets panel.

## Error handling

- **Sync script:** abort with actionable messages when `gh` is missing/unauthenticated (instruct `gh auth login`), when push is rejected, or when `.env` is not ignored.
- **Notebook:** missing secret → clear error naming the secret and the 🔑 panel; no GPU runtime → readable assert telling the user to switch runtime; Drive mount declined → warn and continue to zip.
- **Dataset failures:** already handled inside `data_pipeline.py`/`dataset_utils.py`; the notebook surfaces the stage's exit code.

## Testing

- **Local:** validate the new notebook parses with `nbformat`; run `sync_colab.sh` end-to-end (real repo creation + push); verify the notebook is reachable via the GitHub URL that the Colab link depends on.
- **Colab (requires the user once):** open the printed link, add secrets, set `QUICK = True`, Run all. A 5-epoch smoke test exercises clone → secrets → data → train → eval → Drive/zip before any real 100-epoch run.

## Out of scope

- Programmatic execution of Colab runs (no public API).
- Auto-sync daemons or git hooks (user chose explicit one-command flow).
- Private-repo token flow (repo is public).
- Automatic download of results back to the local machine (manual zip pull; can be revisited).
