# AIDA: a graph neural network weather model on an icosahedral mesh

AIDA (Atmospheric Icosahedral Data Assimilation) is a research prototype in PyTorch. It has two goals:

1. **Forecasting:** a graph neural network (GNN) steps the global atmosphere forward 6 hours at a time.
2. **Data assimilation:** differentiable satellite observation operators sit inside the training loss, so radiance misfits can shape the model state directly.

It runs on an M6 icosahedral mesh (40,962 nodes, 32 terrain-following levels), which avoids the pole singularities of a latitude-longitude grid.

## Status

This is work in progress. Please read this before using the code or any results.

| Part | State |
|---|---|
| Mesh, GFS preprocessing, Zarr packing | Written and in use |
| Training and forecast code | Written; the model is due to be retrained after a pipeline audit |
| Satellite radiance losses | AMSU-A and IASI are connected; seven more operators are written but not yet connected |
| **Observations** | **Synthetic.** `data/fetch_all_nnja_data.py` downloads NOAA GDAS BUFR files but does not decode them. The values it writes are random draws around climatological profiles, and the output files are tagged `data_provenance = "SYNTHETIC"`. |
| Verified skill | None claimed yet |

The [pipeline audit](docs/pipeline_audit_plan.md) found that earlier training runs used the input state as the target and had errors in the loss scaling. Those are fixed in the code, but scores from earlier checkpoints, including any in older slides or notes, are not a measure of forecast or assimilation skill.

## How it works

```
GFS 0.25-degree GRIB2
  -> terrain-following heights (32 levels)
  -> icosahedral mesh, log-state variables
  -> chunked Zarr store
  -> GNN training:  [X(t-6h), X(t)] -> X(t+6h)
  -> forecast rollout in 6 h steps
  -> verification and regridding to latitude-longitude
```

### State variables

The model state is `[ln T, u, v, w, q, ln rho, ln p]`. Using logarithms keeps temperature, density and pressure positive, and makes the ideal gas law linear:

```
ln p = ln rho + ln R_d + ln T
```

### Model

- **Input:** two time levels of the seven variables, plus elevation, land-sea mask, surface roughness and the Coriolis parameter.
- **Network:** 8 message-passing layers with 256 hidden channels, using horizontal mesh edges and vertical edges between levels.
- **Output:** a bounded increment added to the current state, followed by physical limits on each variable.
- **Pentagons:** the 12 five-neighbor nodes of the mesh get special treatment to prevent local artifacts.

### Loss

| Term | Purpose |
|---|---|
| State error | Fit to the GFS analysis 6 h ahead |
| Wind kinetic energy and direction | Realistic wind speed and direction |
| Horizontal and vertical momentum residuals | Dynamical consistency |
| Mass continuity residual | Mass conservation |
| Pressure Laplacian and pentagon smoothness | Suppress grid-scale noise |
| Conventional and radiance misfits | Fit to observations (synthetic for now) |

The physics terms are soft penalties: they encourage balance but do not enforce it exactly.

### Satellite observation operators

A satellite channel sees a deep layer of the atmosphere, not a single point. The AMSU-A operator, for example, turns a model temperature profile into simulated brightness temperatures with a Gaussian weighting function centered on each channel's peak height:

```
Tb_sim(c) = sum over levels k of  W_c(k) * T(k),   where the weights sum to 1
```

The operators are plain PyTorch, so gradients flow from the radiance misfit back to the network. They are simplified and do not replace a radiative transfer model such as CRTM or RTTOV.

- **In the training loss:** AMSU-A (15 channels), IASI (30-channel subset)
- **Written, not yet connected:** HMS, ATMS, CrIS, SEVIRI, GOES all-sky, GOES clear-sky, Himawari AHI clear-sky

## Repository layout

| Path | Contents |
|---|---|
| `graph/` | Icosahedral mesh and graph construction, static fields |
| `data/` | GFS download, interpolation, Zarr packing, observation files |
| `src/models/` | GNN, loss, dataset, satellite operators |
| `src/scripts/` | Training and forecast rollout |
| `src/utils/` | Verification, regridding, plotting |
| `src/configs/config.yaml` | Model, training and loss settings |
| `docs/` | Pipeline audit |

## Quick start

### 1. Environment

The scripts expect a conda or mamba environment named `anemoi` with PyTorch, xarray and Zarr. The GFS download uses the AWS CLI. The Slurm scripts contain account and partition names for NOAA HPC, so change those for your system.

```bash
cp svg.local.env.example svg.local.env   # then edit the paths
source svg.env
```

### 2. Build the mesh

```bash
cd "$SVGHOME/graph"
python build_icosahedral_mesh.py -k 6 -o graph-grid
python check_pt_graph.py -f graph-grid/icosahedral_edge_index_m6.pt
python verify_boundary_connectivity.py \
  -e graph-grid/icosahedral_edge_index_m6.pt \
  -m graph-grid/global_icosahedral_mesh_m6.nc
python append_static_to_icosahedral.py \
  -m graph-grid/global_icosahedral_mesh_m6.nc -e "$ETOPO_FILE"
```

### 3. Prepare the data

```bash
cd "$SVGHOME/data"
sbatch get_data.sh       # training period: GFS -> terrain-following -> icosahedral
sbatch get_truth.sh      # verification period
sbatch pack-data.sh      # after get_data.sh finishes: pack into Zarr
sbatch download.slurm    # observation files (synthetic values, see Status)
```

### 4. Train

```bash
cd "$SVGHOME/src"
sbatch training.slurm
# or directly:
python -u scripts/train_aida_surrogate.py -c configs/config.yaml
```

- `--synthetic` runs a quick check on random data without the Zarr store.
- `dataset.rollout_steps: 2` adds a 12 h rollout loss, at about twice the activation memory.
- Checkpoints from before the audit fixes cannot be resumed.

### 5. Forecast

Edit the start date in `forecast.slurm`, then submit it:

```bash
sbatch forecast.slurm
```

To run it directly, give the states 6 hours before and at the start time:

```bash
python scripts/run_aida_forecast.py \
  -e ../graph/graph-grid/icosahedral_edge_index_m6.pt \
  -k checkpoints/aida_gnn.pt \
  -s 20 \
  -m ../data/icosahedral-truth/icosahedral_logstate_m6.20260101.t06z.0p25.f000.nc \
  -z ../data/icosahedral-truth/icosahedral_logstate_m6.20260101.t12z.0p25.f000.nc \
  -o "output/20260101/t12z/fcst.0p25.f{lead:03d}.nc"
```

Directories are named for the start time, and `fLLL` is the lead time in hours.

### 6. Verify and plot

```bash
# Scores for one lead time
python utils/evaluate_aida_forecast.py \
  -f output/20260101/t12z/fcst.0p25.f024.nc \
  -t ../data/icosahedral-truth/icosahedral_logstate_m6.20260102.t12z.0p25.f000.nc \
  -c metrics_f024.csv

# Forecast, truth and error maps at one level
python utils/plot_forecast_panel_comparison.py \
  -f output/20260101/t12z/fcst.0p25.f024.nc \
  -t ../data/icosahedral-truth/icosahedral_logstate_m6.20260102.t12z.0p25.f000.nc \
  -z ../data/icosahedral-truth/icosahedral_logstate_m6.20260101.t12z.0p25.f000.nc \
  -l 10 -o comparison.png

# Regrid to 1-degree latitude-longitude
python utils/icosahedral2regular.py \
  -i output/20260101/t12z/fcst.0p25.f024.nc -o fcst_f024_latlon.nc -r 1.0
```

The `ACC` in these scores is a pattern correlation with the spatial mean removed, not a climatology-based anomaly correlation. It is not comparable with published ACC values.

## Roadmap

1. Replace the synthetic observations with real ones. Brightband's AI-ready NOAA-NASA Joint Archive (NNJA-AI) is the first candidate, because it needs no BUFR decoding.
2. Retrain with the audited code, and compare against persistence and GFS forecasts.
3. Add quality control and bias correction for real radiances.
4. Connect the remaining satellite operators.
5. Add climatology-based verification.

## Related work

[starviewerdataassimilation](https://github.com/weihuang-jedi/starviewerdataassimilation) holds the earlier data assimilation experiments. They include small 3D-Var prototypes that read surface and radiosonde observations from NNJA-AI.

## Contributing

Branch from `develop`. Python must pass `uvx ruff check .` and `uvx ruff format --check .`, and shell scripts must pass `shellcheck`. See [CLAUDE.md](CLAUDE.md) for details.

## Author

Wei Huang ([@huangwei0123](https://github.com/huangwei0123))
