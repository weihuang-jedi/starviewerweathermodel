# AIDA Weather Model — Project Guide

## Layout
- `src/models/` GNN surrogate, loss, satellite forward operators
- `src/scripts/` training (`train_aida_surrogate.py`) and forecast rollout (`run_aida_forecast.py`)
- `src/utils/` diagnostics, verification and plotting
- `data/` data download, interpolation and Zarr packing
- `graph/` icosahedral mesh / graph construction
- Jobs run on Slurm (`*.slurm`); environment comes from `svg.env`.

## Standards
- Python: `uvx ruff check .` and `uvx ruff format --check .` must pass (config: `ruff.toml` at repo root).
- Shell/Slurm/env: `uvx --from shellcheck-py shellcheck -s bash <files>` must pass; keep LF line endings (`.gitattributes`).
- Always `cd ... || exit 1` before any `rm -rf`. Quote all variable expansions.
- Do not reformat code snippets inside Markdown docs.

## Git workflow
- Branch from `develop`; never commit to `develop` directly.
- PRs go from fork `huangwei0123/aiweathermodel` to upstream `weihuang-jedi/starviewerweathermodel` (`develop`).
- Call out behavior-changing fixes (Slurm jobs, training/forecast numerics) at the top of PR descriptions.

## Agent workflow
Agents live in `.claude/agents/`. For any non-trivial change, use them in this order:

1. **planner** — analyze the code and produce a step-by-step plan. No edits.
2. **generator** — implement the approved plan.
3. **evaluator** — run lint / syntax / compile checks and review the diff; report PASS/FAIL.
   On FAIL, send the findings back to **generator** and re-evaluate.
4. **documenter** — update docs, README and docstrings; draft the commit message and PR description.

Small, obvious edits (typos, one-line fixes) may skip planner, but always run evaluator before committing.

## Active Tasks

### Task 1: Audit Pipeline, Refactor Python Scripts, and Create Single End-to-End Guide
- **Goal:** Verify every step and command in `README.md` (Steps 0–8+) against the codebase (`src/`, `data/`, `graph/`), refactor the Python scripts for correctness and consistency, and produce a single end-to-end pipeline guide in `docs/`.
- **Agent execution order:**
  1. **planner**:
     - Map all scripts referenced in `README.md` to `src/models/`, `src/scripts/`, `src/utils/`, `data/`, and `graph/`.
     - Audit every script for logic bugs, hardcoded `/scratch*` paths, CLI flag inconsistencies, tensor/grid dimension mismatches, 1970 timestamp handling in forecasts, and `xarray` deprecation warnings (e.g., `coords` in `evaluate_acc.py`).
     - Propose a refactoring plan to align filenames, CLI flags, and relative paths with the repository layout (`train_aida_surrogate.py`, `run_aida_forecast.py`, etc.) and fill in missing steps (such as Step 6 `build graph`).
  2. **generator**:
     - Create a feature branch from `develop` (never commit directly to `develop`).
     - Refactor the Python scripts per the approved plan: fix logic/numerics issues, replace hardcoded user paths with CLI arguments or config options, standardize argument parsing, and clean up `xarray`/`torch` warnings.
  3. **evaluator**:
     - Run `uvx ruff check .` and `uvx ruff format --check .` across the repo.
     - Run `uvx --from shellcheck-py shellcheck -s bash <files>` on any modified shell/Slurm scripts and ensure LF line endings (`.gitattributes`).
     - Validate Python syntax with `python -m py_compile` (or `ast.parse`) across all modified `.py` files. Only run `--help` or runtime imports if the local Python environment has the required ML/HPC dependencies (`torch`, `xarray`, `anemoi`) installed; otherwise note that runtime verification is deferred to the HPC cluster.
     - Confirm `PASS` before proceeding to **documenter**.
  4. **documenter**:
     - Save a single, comprehensive end-to-end workflow guide at `docs/end_to_end_pipeline.md` covering environment setup (`svg.env` / conda), mesh & graph construction, static data & terrain-following interpolation, Zarr packing, training, forecast rollout, ACC evaluation, and grid reconstruction/plotting.
     - Update `README.md` to be concise and accurate, removing raw terminal logs/typos (`python python`) and linking directly to `docs/end_to_end_pipeline.md`.
     - Draft the commit message and PR description (highlighting any behavior-changing fixes at the top) for `huangwei0123/aiweathermodel` -> `weihuang-jedi/starviewerweathermodel` (`develop`).
