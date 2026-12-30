# Task 1 Pipeline Audit: Planner Report

> **Status and context (added 2026-12-05)**
>
> - This is the full report from the **planner** agent for Task 1 in `CLAUDE.md`, saved unchanged except for this preface and the repo-relative paths in the final section.
> - All `file:line` references point to the code **before** the refactor, at `develop` commit `3b7b450`. Line numbers will drift as the phases land.
> - Implementation is on branch `feature/pipeline-audit`. Phase 1 (cleanup, fail-fast paths, Slurm fixes) is committed as `d9dee69`.
>
> **User decisions on the open questions (section 5)**
>
> | Question | Decision |
> |---|---|
> | Q0 | Lint stages 2 and 3 were merged upstream (PRs #5, #6), so the work branches from the synced `develop`. |
> | Q1 | Restore the 6 h forecast dataset: `[X(t-6h), X(t)] -> X(t+6h)`. |
> | Q2 | `aida_gnn_epoch_025.pt` is just an earlier checkpoint. No compatibility is needed; the model will be retrained. |
> | Q3 | Fix the loss de-normalization and `dz` bugs now and retrain. No legacy flag. |
> | Q4 | Minimal fix: treat node indices 0–11 as the pentagons. |
> | Q5 | Keep the radiance losses on. The data is labelled SYNTHETIC. |
> | Q6 | Forecast directories are named by **X0** time; `fLLL` = hours since X0. |
> | Q11/Q12 | Fail fast when a path variable is unset; no user `/scratch` paths stay in the repo. |
> | Q13 | Delete `src/docs/pipeline.md`. |
> | Q7, Q8, Q10 | Not answered, so the planner defaults apply: document only (Q7, Q8); fix the shell flags (Q10). |
> | Q9 | Not answered. Default: `training.slurm` archives `aida_gnn.pt`. |
> | A.23 longitude fix | Included, because the model is being retrained anyway. |

---

## Executive summary

I read the code for every pipeline script. No files in the repo were changed. I ran one numerical check in the scratchpad (`uv run --with numpy --with scipy`), which rebuilt the mesh edge-generation logic. This machine has no local Python with torch or xarray, so nothing else was run.

**README.md does not describe the current pipeline.** Of its roughly 15 commands, 8 point to scripts that do not exist (`make_init.py`, `starviewergraphcast_forecast.py`, `training_on_icosahedral_grid.py`, `interpolate2icosahedral.py`, `evaluate_acc.py`, `plot_comparison.py`, `plot_regular_grid.py`, `plot_icosahedral_grid_data.py`). It also uses M4 (2562 nodes) while the config and Slurm jobs use M6 (40962 nodes), and it contains git-init boilerplate, a raw terminal log, and `python python`. `src/docs/pipeline.md` is closer to the real pipeline but also has wrong names and paths.

**Seven problems mean training and forecasting do not compute what was intended.** All are confirmed by reading the code. Fixing any of them changes behaviour, and most need your decision first:

1. **Training learns an identity map, not a forecast.** `src/models/dataset.py:298-306` returns `background_0h` (7 channels) and sets the target to the same array (`target_a0 = b_zero.copy()`). The model duplicates the 7 channels into 14 (`src/models/gnn.py:232-233`). Forecasting feeds `[X(-6h), X(0)]` and expects X(+6h). Git history shows commit `4155804` ("another checkin") replaced the earlier `[t-1, t] -> t+1` trajectory dataset (`input_trajectory`/`target_state`) with this identity version. `y_batch_12h` is never provided, so the 2-step rollout loss (`train_aida_surrogate.py:214-234`) never runs.
2. **Training and forecast run the model differently.** Training always builds vertical edges (`train_aida_surrogate.py:441`), which selects the 3D message-passing path in `gnn.py:261-289`. The forecast only uses vertical edges if the edge `.pt` file is a dict containing `edge_index_vert` (`run_aida_forecast.py:305-312`). `build_icosahedral_mesh.py:161` saves a plain tensor, so the forecast always takes the 2D path (`gnn.py:290-307`). Same weights, different computation.
3. **The static features differ between training and forecast.**
   - Training (`dataset.py:120-123,349-351`, then cut to 4 channels at `gnn.py:253-254`): `[h/10000, lsm, ln_z0/5, coriolis]`.
   - Forecast (`run_aida_forecast.py:173-176`): `[h/1000, lsm, lat/90, lon/180]`, with longitudes 0-360 so `lon/180` reaches 2.
   - `cos_sza` (the 5th training channel) is always discarded.
4. **Physics and satellite losses treat the outputs as normalized when they are not.** The data and model outputs are in raw physical log space (the clamps in `gnn.py:345-351` are in ln K / ln Pa). But `loss.py:211,304,313` and `train_aida_surrogate.py:237-246` apply `x*std+mu`:
   - Temperature becomes exp(5.6·0.15+5.5) ≈ 567 K. The satellite path then clamps it to 330 K.
   - Pressure becomes exp(11.5·1.2+10.5), which is clamped to 1050 hPa everywhere.
5. **The vertical spacing `dz` is never used.** `loss.py:256,306,360` test `h_3d.dim() == 4`, but the batched `h_3d` is `[B,32,N]` (3-D). So `dz` is always the constant 250 in two losses, and the momentum loss never divides by `dz`.
6. **Pentagon handling does nothing, or acts on the wrong nodes.** My scratchpad reproduction of `build_icosahedral_mesh.py:145-151` (the KD-tree radius `1.8/2^k`) shows that for M4-M6 the 12 pentagons end up with degree 10 and no node has degree 5. The M6 degree histogram is `{6: 38910, 7: 780, 8: 1260, 10: 12}`. As a result:
   - Every `deg == 5` check finds nothing: `grid_filters.py:25` (filter does nothing), `loss.py:148` (pentagon loss is always 0), `run_aida_forecast.py:34,86` (smoothing does nothing).
   - `gnn.py:322-337` picks the 12 *lowest*-degree nodes, which are 12 arbitrary hexagons, and zeroes their T/P updates.
7. **The static mesh fields are wrong in the western hemisphere (very likely).** `graph/append_static_to_icosahedral.py:33` converts mesh longitudes to 0-360, but `ETOPO_2022_v1_60s_N90W180` uses -180..180. Nodes with lon > 180 then interpolate to NaN, which becomes 0, so `elevation = 0` and `land_sea_mask = 1` across the western hemisphere. This is the `elevation` and `land_sea_mask` used by training and forecast. A 1-line check on the cluster can confirm it (see section 5).

**Verification is shifted by 6 hours, and the time coordinates are wrong.**
- Forecast directories are named by the *first valid time* (X0+6h) (`forecast.slurm:39-46`, `runfcst.slurm:52-62`). But `fLLL` counts from X0. `plot_forecast_leadtime_series.py:342-343`, `genmetrics.sh:15-20` and `genpanel.sh:15-23` all compute truth = directory time + lead. So every forecast is compared with truth 6 h later than its valid time.
- Forecast files copy the X0 `time` variable unchanged (`run_aida_forecast.py:218-222`), so every lead time carries the same timestamp. This is where the old "1970 / reconstructing datetimes" workaround came from.

**Hardcoded paths.** The only Python-side ones are in `src/configs/config.yaml:7-9`. Most are in the shell/Slurm scripts and `svg.env`.

---

## 1. README mapping (step by step)

| README step / command | Actual file in repo | Status |
|---|---|---|
| L1-8 `echo ... git init ... git push` | n/a | **REMOVE** (GitHub boilerplate) |
| 0. env setup (L12-15) | `svg.env:1-5` | OK, but hardcoded `EAGLEhome`. Should just say `source svg.env`. |
| 1. `build_icosahedral_mesh.py -k ${lvl} -o graph-grid` | `graph/build_icosahedral_mesh.py` (`-k/--subdivisions`, `-o/--output_dir`) | OK. Note this is the step that **builds the graph used for training** (`icosahedral_edge_index_m6.pt`). |
| 1. `build_icosahedral_hierarchy.py -k 4 -o graph-grid` | `graph/build_icosahedral_hierarchy.py` | Flags OK, but its outputs (`edge_index_m*.pt`, `map_m*_to_m*.pt`) are **not used** by any training or forecast code. With `-k 4`, all pairs that involve level 5 or 6 are silently skipped (`:200-201`). |
| 2. `check_pt_graph.py -f graph-grid/icosahedral_edge_index_m6.pt` | `graph/check_pt_graph.py` | OK. Its min/max degree output would show 6/10 (finding 6). |
| 2. `verify_boundary_connectivity.py` (no args) | `graph/verify_boundary_connectivity.py` | **WRONG DEFAULT**: it defaults to `graph-grid/edge_index_m6.pt` (`:127`), a hierarchy output that only exists with `-k >= 6`. Pass `-e graph-grid/icosahedral_edge_index_m6.pt -m graph-grid/global_icosahedral_mesh_m6.nc`. |
| 3. `append_static_to_icosahedral.py --mesh ... --etopo /scratch4/...` | `graph/append_static_to_icosahedral.py` | Flags OK. Hardcoded ETOPO path. Longitude bug (finding 7). |
| 4.1 `interpolate_to_terrain_heights.py --etopo --input --output` | `data/interpolate_to_terrain_heights.py` (`-i/-e/-o`) | OK. README input filename (`tmp_..._pgrb2b...`) is out of date. In production it is run by `data/get_data.sh:53-56`. |
| 4.2 `interpolate2icosahedral.py --input --mesh --output` | `data/interpolate_to_logstate_icosahedral.py` (`-i/-m/-o` or `--input_dir/--output_dir/--pattern`) | **RENAMED**. README uses M4 and the old `gim/global_icosahedral_m4.*` naming; production uses `icosahedral-grid/icosahedral_logstate_m6.YYYYMMDD.tHHz.0p25.f000.nc`. |
| (missing) observations | `data/fetch_all_nnja_data.py` (`-w/--max_workers`), run by `data/download.slurm:26` | **MISSING STEP**. `YEAR=2024` and `OUTPUT_DIR` are hardcoded (`:25-26`). The observations are **synthetic** (see A.20). `pipeline.md:47` names `fetch_conv_amsua_iasi_hms_atms.py`, which is MISSING. |
| (missing) truth set | `data/get_truth.sh` (same as `get_data.sh` except year and `icosahedral-truth/` output) | **MISSING STEP**. Forecasts and verification read `../data/icosahedral-truth`. |
| 5. `pack_icosahedral_zarr.py -o .../global_icosahedral_m4.zarr -c 32 -l 3` | `data/pack_icosahedral_zarr.py` (`-i/-o/-c/--chunk_size/-l/--level`) | **WRONG FLAGS**: no `-i`, so it uses the default M6 glob; the output name does not match `config.yaml:7` (`icosahedral_logstate.zarr`). Production is `data/pack-data.sh:19-23`. |
| 6. "build graph" (empty) | No separate step. The edge file comes from Step 1 (`build_icosahedral_mesh.py -k 6`). Vertical edges are built at runtime (`src/models/graph.py:42-70`). | **FILL IN**: document that `paths.edges_path` must point to `graph/graph-grid/icosahedral_edge_index_m6.pt`. |
| 7. `python python training_on_icosahedral_grid.py -c config.yaml` | `src/scripts/train_aida_surrogate.py -c configs/config.yaml`, run by `src/training.slurm:33` | **RENAMED + TYPO** (`python python`). |
| 7. zarr check one-liner (L66-67) | `src/utils/check_zarr.sh`, `src/utils/check_zarr_mesh.py` | Raw log plus hardcoded path. The variable list shown (`p_icosahedral`, `t_icosahedral`) is from the old non-log-state format; current stores contain `ln_t_icosahedral`, `ln_p_icosahedral`, `ln_rho_icosahedral`, `h_icosahedral`, etc. |
| 8.0 `make_init.py -p -c -o` | none | **MISSING / OBSOLETE**. `run_aida_forecast.py` takes the two IC files directly (`-m`, `-z`). |
| 8.1 `starviewergraphcast_forecast.py -c config_inference.yaml -m lightning_logs/... -s 12 -o ...` | `src/scripts/run_aida_forecast.py -e -k -s -m -z -o "…f{lead:03d}.nc"`, run by `src/forecast.slurm`, `src/runfcst.slurm`, `src/generate_daily_slurm_jobs.sh` | **RENAMED + WRONG FLAGS**. There is no Lightning, and `config_inference.yaml` does not exist. |
| 8.2 `torch.load(...)['hyper_parameters']` | n/a | **WRONG**: checkpoints hold `epoch`, `model_state_dict`, `optimizer_state_dict`, `config`, `stats` (`train_aida_surrogate.py:76-85`). |
| 8.3 `../utils/evaluate_acc.py -t "..." -p ...` + log (L94-117) | `src/utils/evaluate_aida_forecast.py` (`-f -t -c -p`, one file pair) and `src/utils/plot_forecast_leadtime_series.py` (`--fcst_dir --truth_dir --out_dir`) | **MISSING** (`evaluate_acc.py` is not in the repo). Remove the raw terminal log. |
| 9. `../utils/icosahedral2regular.py -i -o -r 1.0` | `src/utils/icosahedral2regular.py` (`-i -o -g -r`) | Path wrong (`../utils`, should be `utils/`). The first command is missing a `\` before `-r`. The script **crashes on current files** that use a `level` dimension (A.24). |
| 10. `../../utils/plot_comparison.py --original --reconstructed --image --time_index` | closest: `src/utils/validate_reconstruction.py` (`-i -r -o`, CSV) and `src/utils/plot_forecast_panel_comparison.py` (`-f -t -z -l -o`) | **MISSING** |
| 11. garbled line L142 + `plot_icosahedral_grid_data.py -f -v --height` + `plot_regular_grid.py -f -v --height` | `src/utils/plot_icosahedral_panel.py` (`-i -l -o -s`), `src/utils/plot_terrain_regular_panel.py` (`-i -l -o -s`) | **MISSING / RENAMED + WRONG FLAGS**. L142 is a copy-paste error; L146-147 are a raw log. |

Other driver scripts that call missing scripts or flags:
- `src/genmonthlyseries.sh:21` calls `utils/plot_monthly_mean_verification.py`, which is **MISSING**.
- `src/utils/run_monthly_verification.sh:37-42` passes `--init_time` and `--max_lead`, which **do not exist** in `plot_forecast_leadtime_series.py:372-389`. Argparse will exit with an error.
- `src/verify.sh:10,24,35` `cd`s into another repo (`starviewerdataassimilation/aida`) and calls `icosahedral2regular.py` / `validate_reconstruction.py` without the `utils/` prefix. This is legacy; propose marking it as such or leaving it out of the guide.
- `src/docs/pipeline.md:122,137-147` refers to `submit_training.sh` (does not exist; it is `training.slurm`), `scripts/verify_aida_forecast.py` (actually `utils/`), checkpoint `aida_gnn_surrogate_logstate.pt` (config uses `aida_gnn.pt`), and `-o` without `{lead}`, so every step overwrites the same file.

Duplicates and stray files: `data/utils/{plot_icosahedral_panel.py, plot_terrain_regular_panel.py, check_netcdf_nans.py, gen_panel_*.sh}` are byte-identical to the `src/utils/` copies. `data/.gitnore` is a typo file next to `data/.gitignore`.

---

## 2. Audit findings

Severity labels: **bug** = wrong result or crash; **numerics** = changes training or forecast values; **portability** = paths/environment; **warning** = deprecation; **style** = cosmetic.

### A. Python

| # | Location | Severity | Finding | Proposed fix |
|---|---|---|---|---|
| A.1 | `src/models/dataset.py:298-306` | bug/numerics | Input = B_0h (7 channels); target = the same array. This is not a 6 h forecast and contradicts `in_vars: 14` and the forecast script. It changed in commit `4155804`. | Restore a trajectory mode: input `[X(t-6h), X(t)]` (14 channels), target `X(t+6h)`, optional `target_12h`. Valid indices only where consecutive `time` values are exactly 6 h apart. **Needs decision (Q1).** |
| A.2 | `train_aida_surrogate.py:215` | numerics | Rollout step 2 input is `cat([pred, pred])`; it should be `cat([x_batch[:, 7:], pred])`, which is what the forecast does at `run_aida_forecast.py:373`. Currently dead code because there is no `target_12h`. | Fix together with A.1. |
| A.3 | `run_aida_forecast.py:304-312` vs `train_aida_surrogate.py:441-443` | bug/numerics | The forecast has no vertical edges, so it takes the 2D path; training takes the 3D path. | In the forecast, always call `generate_vertical_edge_index(num_nodes, num_levels)` when the file doesn't provide one. |
| A.4 | `run_aida_forecast.py:153-176` vs `dataset.py:105-126,349-351` | bug/numerics | The static features differ (finding 3). | Move a shared `build_static_features(h_terrain, lsm, lat, lon, time)` into `src/models/dataset.py` and call it from both scripts, so they cannot drift apart. **Q2**: which set is the "right" one depends on which dataset version produced the production checkpoint. |
| A.5 | `run_aida_forecast.py:319-332` | bug | Architecture is hardcoded (`hidden_dim=256`, `in_vars=14`, …), `num_layers` is guessed from key names, and `strict=False` only prints *unexpected* keys. A mismatched checkpoint silently runs with a zero-initialized decoder (`gnn.py:151-153`), which gives a persistence forecast. | Read `checkpoint["config"]["model"]` (it is saved at `train_aida_surrogate.py:81`) and fall back to the current constants. Fail if `missing_keys` is non-empty. |
| A.6 | `run_aida_forecast.py:218-222,357-370` | bug | Every output file copies X0's `time`; there is no valid time or lead time (the root cause behind the "1970" workaround). If the template has no `time` variable, the output has none. | After cloning: set `time` = X0 time + lead, using the template's `units`/`calendar` via `netCDF4.num2date`/`date2num`. Add the `forecast_reference_time` variable and a `lead_time` variable (hours) plus global attributes. Add an optional `--init_time YYYYMMDDHH` for templates that have no time. |
| A.7 | `run_aida_forecast.py:357` | bug | `-o` without `{lead...}` silently overwrites the same file every step (`pipeline.md` does this). | Exit with an error if `"{lead" not in args.output_template`. |
| A.8 | `run_aida_forecast.py:136` | numerics (low) | `ds.variables[k][:]` returns a masked array; `np.stack` drops the mask, so fill values can leak through. | `np.ma.filled(..., np.nan)`. |
| A.9 | `run_aida_forecast.py:191-192` | numerics (low) | Pentagon smoothing is applied to the *saved* field but not to the state fed back into the next step. It currently does nothing anyway (A.12). | Decide together with A.12. |
| A.10 | `loss.py:211,304,313`; `train_aida_surrogate.py:237-246` | numerics | Raw log-state is de-normalized with `mu/std` (finding 4). The temperature and pressure seen by satellite operators and the momentum/vertical losses are badly wrong. | Remove `* std + mu` (use `exp(pred[:,0])` and `exp(pred[:,6])` directly). Keep the buffers so old checkpoints still load. **Q3** (loss weights were tuned with the bug). |
| A.11 | `loss.py:256,306,360` | numerics | `h_3d.dim() == 4` is never true (finding 5). | Accept `dim() == 3` (`[B,L,N]`), and also 4 with a `squeeze(1)`. |
| A.12 | `graph/build_icosahedral_mesh.py:145-151` (and `build_icosahedral_hierarchy.py:124-130`); consumers: `gnn.py:28-33,320-337`, `grid_filters.py:24-26`, `loss.py:48-49,142-148`, `run_aida_forecast.py:33-34,85-86` | numerics | The KD-radius edges give pentagons degree 10 and 2040 hexagons degree 7-8. Every "degree 5" detection fails. The gnn zeroes T/P updates at 12 arbitrary hexagons, and degree normalization scales the real pentagons by 1.29 instead of 0.91. The KD-radius is not needed for seam connectivity because face edges are already topological. | **Q4.** Option (a): drop the KD-radius edges (requires rebuilding graph and data and retraining). Option (b), the minimal one: identify pentagons as node indices 0-11 (the base icosahedron vertices are always first by construction, `build_icosahedral_mesh.py:73,111`), via one shared helper used by gnn, filter, loss and forecast. Both change behaviour. |
| A.13 | `train_aida_surrogate.py:389-424` | bug | If `zarr_path` is mistyped or missing, training **silently trains on random synthetic data** and overwrites `checkpoints/aida_gnn.pt`. The synthetic branch also raises `KeyError` on `mesh_cfg["num_levels"]` (`:421`); that key is in `model:`, not `mesh:`. | Require an explicit `--synthetic` flag, otherwise raise `FileNotFoundError`. Read `num_levels` from `model_cfg` (`:431` has the same inconsistency; both are 32 today). |
| A.14 | `train_aida_surrogate.py:505-524,92-125,268-320` | numerics/style | The HMS/ATMS/CrIS/SEVIRI/GSR*/AHI operators are built and passed in but never used; only AMSU-A and IASI losses exist. `config.yaml:76` sets `w_rad_hms: 0.005`, which has no effect. | Short term: log a warning listing configured weights that have no effect (no behaviour change). Wiring in the other sensors is a feature, not part of this task. |
| A.15 | `config.yaml:31,44-45,48-49,60-69` + `loss.py:99` (`**kwargs`) | style | Dead keys: `warmup_epochs` (no scheduler exists), `w_wind_u`, `w_wind_v`, `lambda_*`, `weight_*`, `tau_min_p`; `w_joint_bias` is stored but never used. | At startup, warn about config keys that are ignored. Fix the comment at `config.yaml:24`, which lists 3 features for `num_static_feats: 4`. |
| A.16 | `train_aida_surrogate.py:551`, `run_aida_forecast.py:304,316`, `src/models/graph.py:11`, `graph/check_pt_graph.py:17`, `graph/verify_boundary_connectivity.py:25`, `src/utils/check_zarr_mesh.py:27` | warning | `torch.load` without `weights_only` gives a FutureWarning on torch 2.4-2.5; torch ≥ 2.6 defaults to True. All payloads are tensors, dicts and primitives. | Pass `weights_only=True` explicitly. |
| A.17 | `train_aida_surrogate.py:52` | style | Filters `torch.cuda.amp` warnings, but AMP is never used. | Remove. |
| A.18 | `src/models/dataset.py:26` | warning | `datetime.utcfromtimestamp` is deprecated in Python 3.12. | `datetime.fromtimestamp(ts, tz=timezone.utc)` (works on py39). |
| A.19 | `src/models/dataset.py:191-194,237-240` | bug/numerics | Observations are mapped to nodes by **longitude only** (`(lon+180)/360*(N-1)`); icosahedral node order is not longitude order, so observations land on effectively random nodes. | Nearest node with a `cKDTree` on unit-sphere Cartesian coordinates built from `self.latitudes`/`self.longitudes`. |
| A.20 | `data/fetch_all_nnja_data.py:456-560,868-878` | bug (data validity) | It downloads the real GDAS BUFR files but **never decodes them**. `build_unified_nc_dataset` writes random lat/lon with climatological Tb plus noise. The training radiance loss is fitting synthetic data. | **Q5.** At minimum, label the output as synthetic (global attribute) and document it. Do not "fix" this here. |
| A.21 | `src/models/dataset.py:220-221,270-271` | style | `except Exception: pass` hides observation loading failures. The conventional loader expects `obs_conv.*` files and a `variable_type` field that the fetcher never produces, so the conventional loss is always 0. | Log a one-time warning instead of `pass`. |
| A.22 | `config.yaml:8` vs `data/get_data.sh:17` | numerics | Observations are for 2024 while the Zarr is 2025 (`202*` glob), so the time-matched observation files are mostly never found. | **Q5**. |
| A.23 | `graph/append_static_to_icosahedral.py:33,59` | bug/numerics | 0-360 mesh longitudes against the -180..180 ETOPO grid give NaN, then elevation 0 and lsm 1 in the western hemisphere. Also `lsm = elevation >= 0` marks below-sea-level land (Caspian, Dead Sea) as ocean (minor). | Convert mesh longitudes to the ETOPO convention (detect `etopo[lon].min() < 0`, as `interpolate_to_terrain_heights.py:82-84` already does). Requires regenerating the mesh `.nc` → logstate files → Zarr. |
| A.24 | `src/utils/icosahedral2regular.py:165-219` | bug | Only handles a `height` dimension. Current files use `level`, so 3-D variables fall to the 2-D branch, and `flatten()[valid_coord_mask]` raises IndexError (32·N values against an N-length mask). | Treat the vertical dimension as `level` or `height`, and keep the source dimension name in the output. |
| A.25 | `src/utils/icosahedral2regular.py:20-68`, `src/utils/evaluate_aida_forecast.py:18-70` | bug (diagnostics) | Guessing units from the mean is wrong for natural `ln_rho`: its mean is about -1, which falls into the "normalized" branch, so density is wrong in RMSE/BIAS and in reconstructed output. Temperature and pressure branches happen to work. No normalized data exists anywhere in the pipeline. | Convert by variable name: `ln_*` → `exp`, pressure Pa → hPa where intended. Drop the normalized branches (or put them behind `--normalized`). Changes the reported RHO metrics. |
| A.26 | `src/utils/plot_forecast_leadtime_series.py:310-343` | bug | Truth time = directory date/cycle + lead, but the lead counts from X0 = directory time - 6 h, so the comparison is 6 h off. | Read the valid time from the forecast file's `time` (after A.6). Keep a filename-based fallback that follows the documented convention. **Q6** (naming convention). |
| A.27 | `src/utils/evaluate_aida_forecast.py:196-201` | style | `-p/--plot` is accepted but never used. "ACC" is a spatial pattern correlation (sample mean removed), not climatology-based ACC (same in `plot_forecast_leadtime_series.py:103-109`). | Remove `-p` or make it a no-op with a help note. Document the metric definition. **Q7** if true ACC is wanted. |
| A.28 | `src/utils/verify_aida_forecast.py:58` | warning | `dict(ds.dims)` gives an xarray FutureWarning (Dataset.dims will return a set). | `dict(ds.sizes)`. |
| A.29 | `src/utils/verify_aida_forecast.py:61,144-180` | bug | Expects one file with a `lead_time` dimension. `run_aida_forecast.py` writes one file per lead, so section 3 prints nothing. | Accept `-f` with `nargs="+"` (a list of per-lead files), sort by the `lead_time` variable from A.6 and stack them. Fix the docstring path (`scripts/` → `utils/`). |
| A.30 | `data/pack_icosahedral_zarr.py:71-78` | warning | No `join=`. Newer xarray warns that the default will change from `outer` to `exact`. (README's `coords` FutureWarning came from the missing `evaluate_acc.py`; this file already sets `coords="minimal"`.) | Pass `join="outer"` explicitly (keeps current behaviour). |
| A.31 | `data/pack_icosahedral_zarr.py:47-51` | bug (safety) | `shutil.rmtree(output)` on whatever path `-o` is given. | Refuse unless the path ends in `.zarr` (or `--overwrite` is given). |
| A.32 | `data/pack_icosahedral_zarr.py:98` | warning/portability | `encoding={"compressor": Blosc}` is deprecated/invalid with zarr-python 3 (v3 format uses `compressors`). | Can't tell without the HPC versions. Gate on `zarr.__version__`. **Verify on cluster.** |
| A.33 | `data/interpolate_to_terrain_heights.py:253-257` | style (perf) | The full variable is re-read and re-sorted inside the 32-level loop (5 variables × 32 times on 0.25° grids). | Hoist the sorted 2-D arrays out of the loop. Same numbers. |
| A.34 | `data/interpolate_to_terrain_heights.py:134-139,250` | numerics | GFS `w` is omega (Pa/s), but the model and losses treat it as m/s (`gnn.py:348`, `loss.py:273,396`). Pressure is interpolated linearly in z rather than in log-p. | **Q8**. Document only for now. |
| A.35 | data scripts `warnings.filterwarnings("ignore")` (`interpolate_to_terrain_heights.py:11`, `interpolate_to_logstate_icosahedral.py:23`, `pack_icosahedral_zarr.py:19`, `plot_forecast_leadtime_series.py:25`) | style | Hides every deprecation warning, so the xarray/zarr problems above are invisible. | Narrow to specific categories (e.g. cfgrib `UserWarning`) or keep as is and state why. Low priority. |
| A.36 | `graph/verify_boundary_connectivity.py:127,133` | bug | Default edge file is a hierarchy output that the README flow doesn't create. | Default to `graph-grid/icosahedral_edge_index_m6.pt`. Add `--edge_index`/`--mesh` aliases. |

### B. Shell / Slurm

| # | Location | Severity | Finding | Proposed fix |
|---|---|---|---|---|
| B.1 | `src/runfcst.slurm:92-94` | bug | `mn=$((10#$MONTH))` is used as a 0-based index, so January loops over `dayinmonth[1]` (28/29 days). `generate_daily_slurm_jobs.sh:21` correctly uses `mn - 1`. | `"${dayinmonth[mn - 1]}"`. |
| B.2 | `src/forecast.slurm:20-26` | bug (side effect) | A forecast job renames `checkpoints/aida_gnn.pt` → `aida_gnn_N.pt`. The latest training checkpoint disappears, and `runfcst.slurm:24` and the generated daily scripts (which use `checkpoints/aida_gnn.pt`) then fail. | Remove the archive block from forecast jobs. |
| B.3 | `src/training.slurm:19-25`, `runfcst.slurm:16-22`, `generate_daily_slurm_jobs.sh:48-54` | style | Archive the stale name `aida_gnn_surrogate_logstate.pt`, which nothing writes (config writes `aida_gnn.pt`). | Remove from the forecast scripts. **Q9** for training (archive `aida_gnn.pt`, or rely on per-epoch files). |
| B.4 | `src/forecast.slurm:38-44` | style | Comments say "Subtract 6 hours" / "Add 6 hours", but the code subtracts 12 and 6. | Fix the comments and state the convention: directory = first valid time = X0 + 6 h. |
| B.5 | `src/generate_daily_slurm_jobs.sh:44-46,67-69,97-101,124-127` (generated script in heredoc) | portability/rule | Generated script has `cd \${SVGHOME}/src` with no `\|\| exit 1` and later `rm -rf \${WORKDIR}`, which violates CLAUDE.md. Many expansions are unquoted. Shellcheck does not check heredoc content. | Add `\|\| exit 1` and quote the expansions inside the heredoc. |
| B.6 | `src/utils/run_monthly_verification.sh:37-42` | bug | Flags that don't exist (see section 1). `-n 1` together with `-I {}` is contradictory. | Build `--fcst_dir "output/${YYYYMMDD}/t${HH}z"` per cycle with `-I {}` only. Optionally add the flags to the Python script instead (**Q10**). |
| B.7 | `src/genmonthlyseries.sh:21` | bug | Missing script. | Mark it in the guide as "not in repo". **Q10**. |
| B.8 | `src/genmetrics.sh:15-20`, `src/genpanel.sh:15-23` | bug | Same 6 h misalignment as A.26. `fcst_file=...f0${fcst_length}` breaks for leads ≥ 100 (`f0120`). | Compute truth time as dir_time - 6 h + lead (or read it from the file). Use `printf "%03d"`. |
| B.9 | hardcoded paths: `svg.env:1`; `src/{training,forecast,runfcst}.slurm:11-15`; `src/genmonthlyseries.sh:12`; `generate_daily_slurm_jobs.sh:44`; `data/{get_data,get_truth}.sh:14,23,45-46`; `data/pack-data.sh:14,17` (**sources `svg.env` from a different repo**, starviewerdataassimilation); `data/re_check_data.slurm:13,19`; `data/download.slurm:14`; `data/check_data.sh:14`; `src/verify.sh:10,15,27,37`; `src/plot_aida_increments.sh:8`; `config.yaml:7-9` | portability | User-specific `/scratch*` paths. | See plan step 2 (`SVGHOME`, `EAGLE_HOME`, `ETOPO_FILE`, `AIDA_DATA_DIR`, `AIDA_OBS_DIR` with defaults). |

### C. What can't be confirmed without the cluster
- Which dataset version (identity or trajectory) produced `checkpoints/aida_gnn_epoch_025.pt`. This decides whether fixes A.1/A.4 improve the existing checkpoint or invalidate it.
- A.23: needs a look at the real mesh file (check in section 5).
- A.32 and A.30: depend on the installed xarray/zarr versions.
- How long `gnn.py:322-328` takes on first call (a Python loop of 40962 `torch.unique` calls) against the 5-minute wall time in `forecast.slurm:10`.
- Whether `pack_icosahedral_zarr.py` adds a `time` dimension to the static variables. The code at `dataset.py:96-99,134-135` assumes it does.

---

## 3. Refactoring plan (ordered, grouped by file)

**Branching (needs decision Q0):** `develop` (16676a0) does not contain lint stage 2/3 (`0570638`, `dd51143`). Branching from `develop` loses those changes and will conflict. Recommendation: merge the lint-stage3 PR first, then branch `feature/pipeline-audit` from the updated `develop`.

**Flag convention.** Keep every existing short flag. Long flags stay **snake_case**, since that is the majority in the repo and what every Slurm script already uses (`--output_dir`, `--edge_index`, `--fcst_dir`). Any renamed long flag keeps the old spelling as an argparse alias (a second option string on the same `add_argument`), so no Slurm script breaks. Shared meanings: `-i/--input`, `-o/--output` (or `--output_dir` for directories), `-m/--mesh`, `-e/--etopo` in data/graph scripts. The forecast keeps `-e/--edge_index` (already used by 3 Slurm scripts).

### Step 1: non-behavioural cleanup (NON-BEHAVIORAL)
1. `src/scripts/train_aida_surrogate.py`: remove `:52`; `weights_only=True` at `:551`; warn about ignored config keys (A.15) and unused sensor weights (A.14).
2. `src/scripts/run_aida_forecast.py`: `weights_only=True` (`:304,316`); `np.ma.filled` (A.8, effectively non-behavioural); require `{lead` in `-o` (A.7, only affects misuse).
3. `src/models/graph.py:11`, `graph/check_pt_graph.py:17`, `graph/verify_boundary_connectivity.py:25`, `src/utils/check_zarr_mesh.py:27`: `weights_only=True`.
4. `src/models/dataset.py:26`: `utcfromtimestamp` → timezone-aware (A.18). Replace `except: pass` with a warning (A.21).
5. `src/utils/verify_aida_forecast.py:58`: `ds.sizes`. Docstring path.
6. `data/pack_icosahedral_zarr.py`: explicit `join="outer"`; `.zarr` guard before `rmtree`; long flag `--compression_level` with `--level` alias; clarify that `-c` means "files per write batch = time chunk".
7. `data/interpolate_to_terrain_heights.py:253-257`: hoist the per-variable sort (A.33).
8. `graph/verify_boundary_connectivity.py`: new defaults plus `--edge_index`/`--mesh` aliases (A.36). `graph/check_pt_graph.py`: add `-e/--edge_index` alias for `-f/--file`.
9. `src/utils/evaluate_aida_forecast.py`: drop or no-op `-p`.
10. `src/configs/config.yaml`: fix comments (`:22-24`); add `model.num_levels` usage note.

### Step 2: portability, hardcoded paths (NON-BEHAVIORAL if defaults equal today's values)
11. `svg.env`: `EAGLEhome="${EAGLEhome:-/scratch5/purged/Wei.Huang/src/EAGLE}"`. Export `SVGHOME` derived from `BASH_SOURCE` when it is unset. Add optional `ETOPO_FILE`, `AIDA_DATA_DIR`, `AIDA_OBS_DIR` with today's paths as defaults. It must stay shellcheck-clean and LF.
12. `src/configs/config.yaml` + `train_aida_surrogate.py:load_config`: run `os.path.expandvars` on `paths.*` and resolve relative paths against the config file's directory's parent (`src/`). Default values become `"${AIDA_DATA_DIR}/icosahedral_logstate.zarr"`, `"${AIDA_OBS_DIR}"`, `"../graph/graph-grid/icosahedral_edge_index_m6.pt"`. Add CLI overrides `--zarr_path --obs_dir --edges_path --checkpoint_path --resume`. **Q11** (env vars or keep absolute paths in a git-ignored `config.local.yaml`).
13. Slurm/driver scripts (B.9): replace hardcoded `SVGHOME=` with `SVGHOME="${SVGHOME:-<current default>}"`. `runfcst.slurm` and the generated daily scripts use `--export=NONE`, so they need the fallback. `data/pack-data.sh:14`: source this repo's `svg.env`. `data/get_*.sh`: use `"${ETOPO_FILE}"`. **Q12**: is a default fallback acceptable, or should the scripts fail when `SVGHOME` is unset?

### Step 3: Slurm/driver bugs (BEHAVIOR-CHANGING for Slurm jobs)
14. `src/runfcst.slurm:94`: month index (B.1).
15. `src/forecast.slurm:20-26`, `runfcst.slurm:16-22`, `generate_daily_slurm_jobs.sh:48-54`: remove checkpoint archiving from the forecast scripts (B.2/B.3). Fix comments (B.4).
16. `src/generate_daily_slurm_jobs.sh` heredoc: `|| exit 1` and quoting (B.5).
17. `src/utils/run_monthly_verification.sh`: fix the flags (B.6). `src/genmetrics.sh`, `src/genpanel.sh`: 6 h offset and `%03d` (B.8).

### Step 4: forecast correctness (BEHAVIOR-CHANGING, forecast numerics/output)
18. `src/scripts/run_aida_forecast.py`:
   - (a) build vertical edges when none are provided (A.3);
   - (b) build the model from `checkpoint["config"]` and fail on missing keys (A.5);
   - (c) static features from the shared helper (A.4, after Q2);
   - (d) write `time`/`forecast_reference_time`/`lead_time` and `--init_time` (A.6).
19. `src/models/dataset.py`: add `build_static_features()`, used by both dataset and forecast (A.4).

### Step 5: diagnostics correctness (BEHAVIOR-CHANGING, reported metrics/plots)
20. `src/utils/evaluate_aida_forecast.py`, `src/utils/icosahedral2regular.py`: convert by variable name (A.25). Handle the `level` dimension in `icosahedral2regular` (A.24).
21. `src/utils/plot_forecast_leadtime_series.py`: valid time from the file, filename fallback that follows the convention (A.26).
22. `src/utils/verify_aida_forecast.py`: multi-file input (A.29).

### Step 6: training numerics (BEHAVIOR-CHANGING; each item gated on a decision)
23. `train_aida_surrogate.py:389-424`: `--synthetic` flag required; `num_levels` from `model_cfg` (A.13). Recommended without waiting for a decision. It only turns a silent fallback into an error.
24. `src/models/loss.py:256,306,360`: `h_3d` dimension check (A.11). **Q3**.
25. `src/models/loss.py:211,304,313` + `train_aida_surrogate.py:237-246`: remove de-normalization (A.10). **Q3**.
26. `src/models/dataset.py`: trajectory dataset with 6 h continuity check, plus `train_aida_surrogate.py:215` rollout input (A.1/A.2). **Q1**. Suggested: a `dataset.mode: forecast|identity` config key, default `forecast`.
27. `src/models/dataset.py:191,237`: KD-tree node mapping for observations (A.19).
28. Pentagon identification (A.12). **Q4**: a shared `pentagon_indices()` helper in `src/models/graph.py` used by `gnn.py`, `grid_filters.py`, `loss.py` and `run_aida_forecast.py`; or remove the KD-radius edges in `graph/build_*.py`.
29. `graph/append_static_to_icosahedral.py:33`: longitude convention (A.23). Needs mesh, logstate and Zarr regenerated, then retraining.

Out of scope unless you ask: wiring in the 7 unused satellite operators, decoding the real BUFR files, the omega→w conversion, climatology-based ACC, deduplicating `data/utils`, merging `get_data.sh`/`get_truth.sh`, deleting `data/.gitnore`.

Ruff and shellcheck: all edits must pass `uvx ruff check .`, `uvx ruff format --check .` (`ruff.toml`: py39 target, so no `match` and no `X | Y` runtime unions), and `uvx --from shellcheck-py shellcheck -s bash` with LF endings.

---

## 4. Documentation outline: `docs/end_to_end_pipeline.md`

Use M6 (40962 nodes, 32 levels) throughout, with commands run from the stated directory. Mark any command that depends on a step-3 fix ("after refactor").

1. **Overview and data flow**: GFS GRIB2 → terrain-following lat/lon NetCDF → icosahedral log-state NetCDF → Zarr → GNN → per-lead forecast NetCDF → verification and regridding. Variables and channel order `[ln_t, u, v, w, q, ln_rho, ln_p]` (no normalization). Directory layout. File naming conventions, including the rule *forecast dir = first valid time = X0+6h; `fLLL` = hours since X0* (or the convention chosen in Q6).
2. **Environment**: `export SVGHOME=<repo>; source "$SVGHOME/svg.env"`; the variables it sets (`EAGLEhome`, `ETOPO_FILE`, `AIDA_DATA_DIR`, `AIDA_OBS_DIR`); ETOPO download (`wget ... ETOPO_2022_v1_60s_N90W180_geoid.nc`).
3. **Mesh and graph construction** (`cd "$SVGHOME/graph" || exit 1`):
   - `python build_icosahedral_mesh.py -k 6 -o graph-grid` (optional loop over 0-6)
   - `python check_pt_graph.py -f graph-grid/icosahedral_edge_index_m6.pt`
   - `python verify_boundary_connectivity.py -e graph-grid/icosahedral_edge_index_m6.pt -m graph-grid/global_icosahedral_mesh_m6.nc`
   - Optional: `python build_icosahedral_hierarchy.py -k 6 -o graph-grid` (not used by the current model)
   - Note that vertical edges are built at runtime.
4. **Static data**: `python append_static_to_icosahedral.py -m graph-grid/global_icosahedral_mesh_m6.nc -e "$ETOPO_FILE"`. Must run before step 5.
5. **Terrain-following and icosahedral interpolation** (`cd "$SVGHOME/data" || exit 1`):
   - `python interpolate_to_terrain_heights.py -i gribfiles/<grib> -e "$ETOPO_FILE" -o terrain-regular-grid/gfs.YYYYMMDD.tHHz.0p25.f000.nc`
   - `python interpolate_to_logstate_icosahedral.py -i terrain-regular-grid/... -m ../graph/graph-grid/global_icosahedral_mesh_m6.nc -o icosahedral-grid/icosahedral_logstate_m6.YYYYMMDD.tHHz.0p25.f000.nc` (or `--input_dir/--output_dir/--pattern`)
   - Bulk: `sbatch get_data.sh` (training years) and `sbatch get_truth.sh` (verification year → `icosahedral-truth/`)
   - Observations: `sbatch download.slurm` → `python fetch_all_nnja_data.py -w 16`, with a **synthetic-data warning**.
   - Formula h = Hmax − η(Hmax − Hterrain); the 32 target levels.
6. **Zarr packing**: `python pack_icosahedral_zarr.py -i "icosahedral-grid/icosahedral_logstate_m6.202*.nc" -o icosahedral_logstate.zarr -c 4 -l 3` (or `sbatch pack-data.sh`). Include the NaN check from `re_check_data.slurm:41-47`.
7. **Training** (`cd "$SVGHOME/src" || exit 1`): `sbatch training.slurm`, i.e. `python -u scripts/train_aida_surrogate.py -c configs/config.yaml [--zarr_path ...]`. Config reference table, listing the keys that currently do nothing. Resume behaviour. Checkpoint contents (`epoch`, `model_state_dict`, `optimizer_state_dict`, `config`, `stats`) and how to inspect them. Monitoring (`tail -f log.training_*.out`, `nvidia-smi -l 1`).
8. **Forecast rollout**: `python scripts/run_aida_forecast.py -e ../graph/graph-grid/icosahedral_edge_index_m6.pt -k checkpoints/aida_gnn_epoch_025.pt -s 20 -m <X(-6h) file> -z <X0 file> -o "output/<YYYYMMDD>/t<HH>z/fcst.0p25.f{lead:03d}.nc"`. Batch use via `forecast.slurm`, `runfcst.slurm` (month) and `generate_daily_slurm_jobs.sh`. Sanity check: `python utils/verify_aida_forecast.py -f output/<dir>/fcst.0p25.f*.nc` (after refactor).
9. **Evaluation**:
   - Single pair: `python utils/evaluate_aida_forecast.py -f <fcst> -t <truth> -c metrics.csv`
   - Lead-time series: `python utils/plot_forecast_leadtime_series.py --fcst_dir output/<dir> --truth_dir ../data/icosahedral-truth --out_dir plots_leadtime/<dir>`
   - Monthly: `bash utils/run_monthly_verification.sh` (after fix)
   - Define the metric as a spatial-mean-removed pattern correlation.
10. **Grid reconstruction and plotting**:
    - `python utils/icosahedral2regular.py -i <ico file> -o <regular file> -r 1.0 [-g <grid>]`
    - `python utils/validate_reconstruction.py -i <regular> -r <reference> -o verification_levels.csv`
    - `python utils/plot_vertical_profiles.py -i verification_levels.csv -o plots/profiles`
    - `python utils/plot_icosahedral_panel.py -i <ico> -l 10 -o panel.png`
    - `python utils/plot_terrain_regular_panel.py -i <regular> -l 10 -o panel.png`
    - `python utils/plot_forecast_panel_comparison.py -f <fcst> -t <truth> -z <X0> -l 10 -o cmp.png`
11. **Known limitations / troubleshooting**: synthetic observations, omega units, pentagon handling, 2024/2025 year mismatch, scripts not in the repo (`plot_monthly_mean_verification.py`, legacy `verify.sh`).
12. **Old README name → current script**: the table from section 1.

**README.md should be trimmed to:** title, a 2-3 sentence description, repo layout (from CLAUDE.md), a quick start of about 6 lines (`source svg.env` → build mesh → `sbatch get_data.sh` → `sbatch pack-data.sh` → `sbatch training.slurm` → `sbatch forecast.slurm`), a link to `docs/end_to_end_pipeline.md`, and a link to contributing/lint standards. Remove the git boilerplate (L1-8), the raw logs (L94-117, L146-147), the garbled L142, `python python`, and all `/scratch*` paths. `src/docs/pipeline.md` should either be replaced by a pointer to the new guide or deleted (**Q13**).

---

## 5. Open questions and risks

**Decisions needed before implementing:**
- **Q0. Base branch.** `develop` lacks lint stage 2/3. Merge that PR first, or allow branching from `feature/lint-stage3`?
- **Q1. Dataset.** Was the identity target (commit `4155804`) intentional, e.g. an analysis/DA mode? Or should the 6 h forecast dataset be restored? This decides whether the current training produces a forecast model at all.
- **Q2. Production checkpoint.** Which dataset and static-feature set produced `aida_gnn_epoch_025.pt`? This decides which static vector the forecast should match, and whether fixes A.3/A.4 require retraining.
- **Q3. Loss fixes (A.10, A.11).** They change loss magnitudes by orders of magnitude, so the `w_dynamics`/`w_vert_dynamics`/`w_continuity` and radiance weights will need re-tuning. Fix now (with retraining), or put them behind a config flag such as `loss.legacy_normalization: true`?
- **Q4. Pentagons (A.12).** Remove the KD-radius edges (cleaner; regenerate graph and data, retrain) or detect pentagons as indices 0-11 (minimal)? Either way, today's "zero updates at 12 arbitrary hexagons" changes.
- **Q5. Observations.** They are synthetic, and their year doesn't match the Zarr. Keep the radiance losses enabled? Label or disable?
- **Q6. Forecast naming.** Keep "directory = first valid time, lead from X0", or switch to "directory = X0 time"? The second is the usual convention but changes output paths for existing downstream scripts.
- **Q7.** Is true climatology-based ACC wanted? It needs a climatology dataset that doesn't exist yet.
- **Q8.** Omega (Pa/s) versus w (m/s): leave as is and document, or convert in `interpolate_to_terrain_heights.py` (needs data regeneration)?
- **Q9.** Training checkpoint archiving policy in `training.slurm`.
- **Q10.** `plot_monthly_mean_verification.py` is missing. Is it in another repo? Should `plot_forecast_leadtime_series.py` gain `--init_time/--max_lead`, or should the shell script be fixed?
- **Q11/Q12.** Path strategy: env vars from `svg.env` with today's paths as fallback defaults, or fail-fast with no user paths in the repo?
- **Q13.** Delete or redirect `src/docs/pipeline.md`; deduplicate `data/utils/`.

**Risks:**
- **Slurm.** Removing checkpoint archiving changes what is in `checkpoints/`. Making missing Zarr or a mismatched checkpoint fatal (A.13, A.5) means jobs that "succeeded" silently before will now fail. The month-index fix makes January runs do 31 days instead of 28 (longer wall time; `runfcst.slurm --time=6:00:00`).
- **Forecast numerics.** A.3/A.4/A.5 change forecast output for the *existing* checkpoint. If it was trained under the identity dataset, forecast skill may get worse until retraining. Run old and new code side by side on one cycle before switching production.
- **Training numerics.** A.1, A.10, A.11, A.12, A.19 and A.23 each change the loss surface. Land them as separate commits so they can be bisected, and expect to retrain from scratch. Do not resume from `epoch_025`.
- **Data regeneration.** A.23 (and Q4a/Q8 if chosen) require regenerating mesh → logstate → Zarr for a full year of 0.25° data. That costs significant HPC time.
- **Metrics.** A.25/A.26 change the reported RHO metrics and shift every lead-time verification by 6 h, so earlier plots and scores are not comparable.
- **Output format.** A.6 adds or changes `time`/`lead_time` variables in forecast files. Anything that relied on `time` == X0 must be checked.

**How the evaluator should verify:**
- Lint: `uvx ruff check .`, `uvx ruff format --check .`, and `uvx --from shellcheck-py shellcheck -s bash svg.env src/*.slurm src/*.sh src/utils/*.sh data/*.sh data/*.slurm`. Check LF endings with `git ls-files --eol`.
- Syntax: no local `python` exists. Use `uv run --no-project python -m py_compile <files>`, or `ast.parse` via `uv run`.
- Limited local runtime: `uv run --no-project --with numpy --with scipy` works here; I used it to reproduce the degree histogram. A CPU-only `--with torch xarray netCDF4 pyyaml` could run `--help` for each script and a tiny synthetic forward and backward pass, but only with the user's OK to download about 1 GB. Otherwise runtime checks happen on the cluster.
- Behaviour checks for the cluster:
  - (1) `check_pt_graph.py` degree min/max before and after Q4.
  - (2) A.23 check: `python -c "import xarray as xr; m=xr.open_dataset('graph/graph-grid/global_icosahedral_mesh_m6.nc'); w=m.longitude>180; print(float((m.elevation[w]==0).mean()), float(m.land_sea_mask[w].mean()))"`. Values near 1.0 confirm the bug.
  - (3) A one-cycle forecast with old and new code. Compare the `time`/`lead_time` values and check that the f006 valid time equals the truth time used by `plot_forecast_leadtime_series.py`.
  - (4) `verify_aida_forecast.py` on the per-lead files prints one row per lead.
  - (5) `icosahedral2regular.py` on a current logstate file completes.
  - (6) A short training smoke run (`epochs: 1`, a few batches) shows finite losses and a non-zero `loss_pentagon`/`dz` effect after the fixes.
  - (7) xarray/zarr versions on the HPC env for A.30/A.32.

**Relevant files** (repo-relative): `README.md`, `svg.env`, `src/configs/config.yaml`, `src/scripts/train_aida_surrogate.py`, `src/scripts/run_aida_forecast.py`, `src/models/dataset.py`, `src/models/gnn.py`, `src/models/loss.py`, `src/models/graph.py`, `src/models/grid_filters.py`, `graph/build_icosahedral_mesh.py`, `graph/build_icosahedral_hierarchy.py`, `graph/append_static_to_icosahedral.py`, `graph/check_pt_graph.py`, `graph/verify_boundary_connectivity.py`, `data/interpolate_to_terrain_heights.py`, `data/interpolate_to_logstate_icosahedral.py`, `data/pack_icosahedral_zarr.py`, `data/fetch_all_nnja_data.py`, `data/get_data.sh`, `data/get_truth.sh`, `data/pack-data.sh`, `data/re_check_data.slurm`, `src/training.slurm`, `src/forecast.slurm`, `src/runfcst.slurm`, `src/generate_daily_slurm_jobs.sh`, `src/genmetrics.sh`, `src/genpanel.sh`, `src/genmonthlyseries.sh`, `src/utils/run_monthly_verification.sh`, `src/utils/evaluate_aida_forecast.py`, `src/utils/verify_aida_forecast.py`, `src/utils/icosahedral2regular.py`, `src/utils/plot_forecast_leadtime_series.py`, `src/docs/pipeline.md`. The degree-histogram reproduction script was a local scratch file and is not part of the repository.
