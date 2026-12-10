# Design: Local → Google Colab GPU Training Flow (Vibe-Coding Loop)

**Date:** 2026-07-06
**Status:** Approved (rev 2 — added Colab→LLM feedback loop)
**Goal:** One command exports the local PPE research pipeline to Google Colab so YOLOv8/YOLOv4 training runs on Colab GPUs. Errors on Colab flow back to the local LLM (Claude Code), which fixes the repo and re-pushes; Colab picks fixes up and retries automatically — a hands-free debug loop after a single Run All.

## Context

The repo contains a local Python pipeline (`run_experiment.py`, `config.py`, `data_pipeline.py`, `train_models.py`, `evaluate.py`, `stats_tests.py`) and a 27KB Colab notebook (`PPE_YOLOv8_YOLOv4_Colab.ipynb`) that duplicates the pipeline code inline, so local changes never reach Colab. Google Colab has no official public API for pushing code, executing notebooks, or reporting errors outward; integration must go through a source Colab can both pull from and push to. GitHub was chosen as that bridge in both directions.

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
| Error feedback | Git-based auto loop: Colab pushes error logs to a `colab-logs` branch; local LLM polls, fixes, pushes to `main`; Colab detects the new commit and retries |

## Architecture & data flow

```
local edits ──▶ ./sync_colab.sh "msg" ──▶ GitHub main (public repo)
                                              │
              user opens the printed link ────▼   (Run All pressed ONCE)
              colab.research.google.com/github/<user>/<repo>/blob/main/PPE_Colab.ipynb
                                              │
              Colab driver loop: pull main → run stages → success? ── yes ─▶ Drive + zip ✅
                                              │ no
                    push error log ──▶ GitHub `colab-logs` branch
                                              │
              Claude Code polls logs ◀────────┘
              reads traceback, fixes code, pushes to main
                                              │
              Colab sees new main commit ◀────┘  → pull + retry (resume from failed stage)
```

Pushing is exporting: Colab always pulls fresh `main`, so there is no drift and no sync daemon. Logs live on a separate `colab-logs` branch so fix-commits on `main` are the only retry trigger and history stays clean.

## Components

### 1. `sync_colab.sh` (new, ~40 lines bash)

- First run: creates the public GitHub repo with `gh repo create research-ppe --public --source=. --push` (under the `YasserDalali` account); subsequent runs skip this (remote exists).
- Every run: `git add -A` → `git commit -m "<arg or timestamped default>"` → `git push` → print the `colab.research.google.com/github/...` URL for `PPE_Colab.ipynb`.
- Safety: before every push, verify `.env` is ignored (`git check-ignore .env`); abort if not.
- "Nothing to commit" is not an error — still push (no-op) and print the link.

### 2. `PPE_Colab.ipynb` (new thin launcher; the old `PPE_YOLOv8_YOLOv4_Colab.ipynb` is deleted)

All real logic lives in the repo's Python modules. Cells:

1. Title + "Open in Colab" badge + instructions (select GPU runtime; one-time secrets setup).
2. Clone repo + `pip install -r requirements.txt`.
3. Secrets: read `ROBOFLOW_API_KEY` (required), `GH_TOKEN` (required for the loop), `KAGGLE_USERNAME`/`KAGGLE_KEY` (optional) from Colab Secrets via `userdata.get()`; export as env vars; configure an authenticated git remote for pushes to `colab-logs`. Fail fast with a message pointing at the 🔑 panel if a required secret is missing.
4. GPU check (`nvidia-smi` + torch CUDA assert with readable failure).
5. Toggles: `QUICK = False` (5-epoch yolov8n smoke run), `FORCE_ALL = False` (rerun all stages instead of resuming from the failed one).
6. **Driver loop** (the vibe-coding engine, implemented in `colab_driver.py` in the repo and invoked from this cell):
   - `git pull origin main`
   - Run stages `data → train → eval` via `run_experiment.py`, resuming from the last failed stage (stage completion tracked in a state file inside the Colab workspace).
   - On stage failure: write `colab-logs/run-<timestamp>/error.log` (traceback + last ~200 lines of output) and `status.json` (stage, exit code, GPU type, commit SHA, QUICK flag) and push to the `colab-logs` branch. Then poll `origin/main` every 60s; when a new commit appears, pull and retry.
   - On success: push `status.json` (SUCCESS) + final metrics to `colab-logs`, then exit the loop.
7. Persist results: copy `runs/` and `results/` to `Drive/PPE-research/<timestamp>/`; also build `results.zip` and trigger browser download. Drive step is skippable (declined mount) — zip always works.

### 3. `colab_driver.py` (new, in repo)

The driver logic from cell 6 lives here so it is versioned, testable locally, and fixable through the same loop. The notebook cell is a two-liner that imports and calls it.

### 4. `colab_logs.sh` (new, ~15 lines bash)

Local helper: fetch the `colab-logs` branch and print the newest run's `status.json` + `error.log`. Used by Claude Code when "watching" a run (polling on a self-paced schedule), and usable manually.

### 5. Unchanged code

- Pipeline modules need no changes: `config.py` is env-driven and all paths are repo-relative, which works identically inside the Colab clone.
- `run_colab_dryrun.py` stays as-is.

### 6. Documentation

- README section (create README.md if absent) documenting the loop: edit → `./sync_colab.sh` → open link → Runtime > Run All once → tell Claude Code "watch the Colab run" → Claude fixes errors until SUCCESS → download zip / check Drive.
- One-time setup steps: `gh auth login`; create a fine-grained GitHub PAT (contents read/write, scoped to only this repo); add `ROBOFLOW_API_KEY` and `GH_TOKEN` (+ optional Kaggle keys) to Colab's Secrets panel.

## Error handling

- **Sync script:** abort with actionable messages when `gh` is missing/unauthenticated (instruct `gh auth login`), when push is rejected, or when `.env` is not ignored.
- **Notebook/driver:** missing secret → clear error naming the secret and the 🔑 panel; no GPU runtime → readable assert telling the user to switch runtime; log-push failure (bad/expired `GH_TOKEN`) → print the error loudly in the cell output and keep the traceback visible on screen so manual paste still works as fallback; Drive mount declined → warn and continue to zip.
- **Retry safety:** retries happen only when a new commit lands on `main` — no crash-loop can hammer the GPU quota. The wait-poll keeps the runtime active, but Colab may still reclaim the VM (free tier ~12h cap); pressing Run All again resumes from the failed stage.
- **Dataset failures:** already handled inside `data_pipeline.py`/`dataset_utils.py`; the driver captures and reports the stage's output like any other failure.

## Testing

- **Local:** validate the new notebook parses with `nbformat`; unit-smoke `colab_driver.py` stage-resume and log-formatting logic locally (no GPU needed); run `sync_colab.sh` end-to-end (real repo creation + push); verify the notebook is reachable via the GitHub URL that the Colab link depends on.
- **On Colab (requires the user once):** open the printed link, add secrets, set `QUICK = True`, Run All. The smoke test must exercise the full loop including the error channel: first verify a deliberately broken run (e.g., temporarily bad config) pushes an error log to `colab-logs` and that a fix-push triggers an automatic retry to SUCCESS.

## Out of scope

- Programmatic starting of Colab runs (no public API — the user presses Run All once per session).
- Auto-sync daemons or git hooks (user chose explicit one-command flow).
- Private-repo token flow (repo is public; the PAT is only for log pushes).
- Automatic download of trained weights back to the local machine (manual zip pull / Drive; metrics and logs do come back via the `colab-logs` branch).
