#!/usr/bin/env python3
"""
scripts/train_aida_surrogate.py
--------------------------------
AIDA GNN Surrogate Model Training Script for Icosahedral Atmospheric Grids.
Supports terrain-following 3D height coordinates, static topography conditioning,
4D observation-guided forecast dataset ingestion, conditional satellite operator execution
(AMSU-A & IASI), 3D directional message passing, progress output flushing, and
optional 2-Step Push-Forward Autoregressive Rollout Training.

Samples are 6 h forecast pairs [X(t-6h), X(t)] -> X(t+6h) from the Zarr store
(windows crossing a time gap are skipped); dataset.rollout_steps: 2 adds the
t+12h push-forward loss. model.num_levels is authoritative (mesh.num_levels is
a legacy alias). A missing Zarr store is an error unless --synthetic is given
(random-data dry run, writes *_synthetic.pt, never resumes). Checkpoints carry
format_version; resuming from a checkpoint without format_version >= 2 is
refused.
"""

import argparse
import inspect
import os
import re
import sys
import time

import yaml

# Prevent C-library threading deadlocks in NetCDF4/HDF5/Zarr
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import (
    CHECKPOINT_FORMAT_VERSION,
    AIDASurrogateLoss,
    IcosahedralGNNSurrogate,
    LogState4DForecastDataset,
    M4MeshOperators,
    SyntheticAIDAStateDataset,
    build_icosahedral_differential_operators,
    generate_or_load_edge_index,
    generate_vertical_edge_index,
    resolve_num_levels,
    validate_pentagon_latitudes,
)
from models.ahicsr import DifferentiableAHICSROperator
from models.amsua import DifferentiableAMSUAOperator
from models.atms import DifferentiableATMSOperator
from models.cris import DifferentiableCrISOperator
from models.gsrasr import DifferentiableGSRASROperator
from models.gsrcsr import DifferentiableGSRCSROperator
from models.hms import DifferentiableHMSOperator
from models.iasi import DifferentiableIASIOperator
from models.seviri import DifferentiableSEVIRIOperator

# Path entries in the ``paths`` section that support ${VAR} expansion, relative
# resolution and command-line overrides (--zarr_path, --obs_dir, ...).
CONFIG_PATH_KEYS = ("zarr_path", "obs_dir", "edges_path", "checkpoint_path")

# Config keys actually read by this script, per section (loss_weights is
# handled separately because it is forwarded to AIDASurrogateLoss).
KNOWN_CONFIG_KEYS = {
    "paths": set(CONFIG_PATH_KEYS),
    # mesh.num_levels is a legacy alias of model.num_levels (see resolve_num_levels)
    "mesh": {"num_nodes", "samples", "num_levels"},
    "model": {
        "hidden_dim",
        "num_layers",
        "num_levels",
        "in_vars",
        "out_vars",
        "num_static_feats",
    },
    "dataset": {"rollout_steps"},
    "training": {
        "epochs",
        "batch_size",
        "accum_steps",
        "lr",
        "weight_decay",
        "log_interval",
        "save_interval",
        "log_batch_freq",
        "resume_checkpoint",
    },
}

# Loss-weight keys consumed directly by train_epoch() (not by AIDASurrogateLoss).
TRAIN_LOOP_LOSS_KEYS = {"w_conv", "w_rad", "w_rad_amsua", "w_rad_iasi"}

# Radiance weights for sensors whose operators exist but whose loss term is not
# implemented in train_epoch(); a non-zero weight here has no effect.
UNIMPLEMENTED_SENSOR_WEIGHTS = (
    "w_rad_hms",
    "w_rad_atms",
    "w_rad_cris",
    "w_rad_seviri",
    "w_rad_gsrasr",
    "w_rad_gsrcsr",
    "w_rad_ahicsr",
)


def _resolve_config_path(value, key: str, base_dir: str) -> str:
    """Expand ${VAR}/~ in a config path and resolve it against ``base_dir``.

    Raises ValueError if an environment variable referenced by the path is unset
    (or the path expands to an empty string).
    """
    raw = str(value)
    if key in CONFIG_PATH_KEYS:
        remedy = f"or override it on the command line with --{key}"
    else:
        remedy = f"or edit '{key}' in the config"
    missing = [
        name for name in re.findall(r"\$\{?(\w+)\}?", raw) if not os.environ.get(name)
    ]
    if missing:
        raise ValueError(
            f"[ERROR] Config path '{key}: {raw}' references unset or empty environment "
            f"variable(s) {', '.join(missing)}. Export them (e.g. via svg.env / "
            f"svg.local.env) {remedy}."
        )
    expanded = os.path.expanduser(os.path.expandvars(raw))
    if "$" in expanded or not expanded.strip():
        raise ValueError(
            f"[ERROR] Config path '{key}: {raw}' could not be fully expanded "
            f"(got '{expanded}'); {remedy}."
        )
    if not os.path.isabs(expanded):
        expanded = os.path.join(base_dir, expanded)
    return os.path.normpath(expanded)


def load_config(config_path: str, overrides: dict = None) -> dict:
    """Load the YAML config and resolve its paths.

    - ``${VAR}`` references in ``paths.*`` and ``training.resume_checkpoint`` are
      expanded from the environment; an unset variable is a hard error.
    - Relative config paths are resolved against ``src/`` (the parent directory
      of the config file's directory), independent of the current directory.
    - ``overrides`` (from the command line) replace ``paths.*`` entries; they
      are resolved against the current working directory.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"[ERROR] Config file not found at: '{config_path}'")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))
    overrides = overrides or {}

    paths = cfg.setdefault("paths", {}) or {}
    cfg["paths"] = paths
    for key in CONFIG_PATH_KEYS:
        if overrides.get(key):
            paths[key] = os.path.abspath(os.path.expanduser(overrides[key]))
        elif paths.get(key):
            paths[key] = _resolve_config_path(paths[key], key, base_dir)

    train_cfg = cfg.get("training") or {}
    if train_cfg.get("resume_checkpoint"):
        train_cfg["resume_checkpoint"] = _resolve_config_path(
            train_cfg["resume_checkpoint"], "resume_checkpoint", base_dir
        )

    return cfg


def warn_config_issues(cfg: dict) -> None:
    """Print warnings for config entries that have no effect on training."""
    for section in cfg:
        if section not in KNOWN_CONFIG_KEYS and section != "loss_weights":
            print(
                f"[WARNING] Config section '{section}' is ignored by this script.",
                flush=True,
            )

    for section, known in KNOWN_CONFIG_KEYS.items():
        ignored = sorted(set(cfg.get(section) or {}) - known)
        if ignored:
            print(
                f"[WARNING] Ignored config keys in '{section}': {', '.join(ignored)}",
                flush=True,
            )

    loss_cfg = cfg.get("loss_weights") or {}
    loss_params = set(inspect.signature(AIDASurrogateLoss.__init__).parameters)
    loss_params -= {"self", "kwargs", "num_levels"}
    for key in UNIMPLEMENTED_SENSOR_WEIGHTS:
        weight = loss_cfg.get(key, 0.0)
        if weight:
            print(
                f"[WARNING] loss_weights.{key}={weight} has no effect: no radiance "
                "loss is implemented for this sensor.",
                flush=True,
            )
    ignored_loss = sorted(
        k
        for k in loss_cfg
        if k not in loss_params
        and k not in TRAIN_LOOP_LOSS_KEYS
        and k not in UNIMPLEMENTED_SENSOR_WEIGHTS
    )
    if ignored_loss:
        print(
            "[WARNING] Ignored config keys in 'loss_weights' (not used by "
            f"AIDASurrogateLoss or the training loop): {', '.join(ignored_loss)}",
            flush=True,
        )


def save_checkpoint(filepath: str, model, optimizer, epoch: int, cfg: dict, criterion):
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    stats_dict = {}
    for attr in [
        "mu_ln_t",
        "std_ln_t",
        "mu_ln_rho",
        "std_ln_rho",
        "mu_ln_p",
        "std_ln_p",
    ]:
        if hasattr(criterion, attr):
            stats_dict[attr] = getattr(criterion, attr)

    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
            "stats": stats_dict,
        },
        filepath,
    )
    print(
        f"[CHECKPOINT] Successfully saved epoch {epoch} state to '{filepath}'",
        flush=True,
    )


def train_epoch(
    epoch: int,
    total_epochs: int,
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    edge_index,
    edge_index_vert,
    graph_mesh_ops,
    amsua_op,
    amsua_obs_err,
    iasi_op,
    iasi_obs_err,
    hms_op,
    hms_obs_err,
    atms_op,
    atms_obs_err,
    cris_op,
    cris_obs_err,
    seviri_op,
    seviri_obs_err,
    gsrasr_op,
    gsrasr_obs_err,
    gsrcsr_op,
    gsrcsr_obs_err,
    ahicsr_op,
    ahicsr_obs_err,
    loss_cfg,
    accum_steps: int = 4,
    log_batch_freq: int = 50,
    rollout_discount: float = 0.5,
):
    model.train()
    epoch_losses = {}
    num_batches = len(dataloader)
    optimizer.zero_grad()

    start_time = time.time()
    batch_start_time = time.time()

    print(
        f"\n[TRAIN] >>> Starting Epoch {epoch:03d}/{total_epochs:03d} | Total Batches: {num_batches} <<<",
        flush=True,
    )

    for batch_idx, batch_data in enumerate(dataloader):
        if isinstance(batch_data, dict):
            x_batch = batch_data.get(
                "input_trajectory",
                batch_data.get("background", batch_data.get("background_0h")),
            ).to(device)
            y_batch = batch_data.get(
                "target_state",
                batch_data.get("target", batch_data.get("target_analysis_0h")),
            ).to(device)
            y_batch_12h = batch_data.get("target_12h", None)
            if y_batch_12h is not None:
                y_batch_12h = y_batch_12h.to(device)

            valid_mask = batch_data.get("valid_mask", None)
            if valid_mask is not None:
                valid_mask = valid_mask.to(device)
            valid_mask_12h = batch_data.get("valid_mask_12h", None)
            if valid_mask_12h is not None:
                valid_mask_12h = valid_mask_12h.to(device)

            static_topo = batch_data.get("static_topo", None)
            if static_topo is not None:
                static_topo = static_topo.to(device)
            static_topo_12h = batch_data.get("static_topo_12h", None)
            if static_topo_12h is not None:
                static_topo_12h = static_topo_12h.to(device)

            h_3d = batch_data.get("h_3d", None)
            if h_3d is not None:
                h_3d = h_3d.to(device)
            h_3d_12h = batch_data.get("h_3d_12h", None)
            if h_3d_12h is not None:
                h_3d_12h = h_3d_12h.to(device)

            # Observations Extraction
            obs_amsua_tb = batch_data.get("obs_amsua_tb", None)
            obs_amsua_mask = batch_data.get("obs_amsua_mask", None)
            obs_iasi_tb = batch_data.get("obs_iasi_tb", None)
            obs_iasi_mask = batch_data.get("obs_iasi_mask", None)

            # RESTORED: Conventional Observation Keys
            obs_conv_val = batch_data.get("obs_conv_val", None)
            obs_conv_mask = batch_data.get("obs_conv_mask", None)
        else:
            x_batch = batch_data[0].to(device)
            y_batch = batch_data[1].to(device)
            y_batch_12h = None
            valid_mask, static_topo, h_3d = None, None, None
            valid_mask_12h, static_topo_12h, h_3d_12h = None, None, None
            obs_amsua_tb, obs_amsua_mask = None, None
            obs_iasi_tb, obs_iasi_mask = None, None
            obs_conv_val, obs_conv_mask = None, None

        x_batch = torch.nan_to_num(x_batch, nan=0.0, posinf=10.0, neginf=-10.0)
        y_batch = torch.nan_to_num(y_batch, nan=0.0, posinf=10.0, neginf=-10.0)
        if y_batch_12h is not None:
            y_batch_12h = torch.nan_to_num(
                y_batch_12h, nan=0.0, posinf=10.0, neginf=-10.0
            )
        if static_topo is not None:
            static_topo = torch.nan_to_num(static_topo, nan=0.0, posinf=1.0, neginf=0.0)
        if static_topo_12h is not None:
            static_topo_12h = torch.nan_to_num(
                static_topo_12h, nan=0.0, posinf=1.0, neginf=0.0
            )

        # Fail fast: the model must see the same [X(t-6h), X(t)] input as the
        # forecast rollout, never a duplicated single state.
        if batch_idx == 0 and x_batch.shape[1] != model.in_vars:
            raise ValueError(
                f"[ERROR] Training input has {x_batch.shape[1]} channels but the "
                f"model expects in_vars={model.in_vars} ([X(t-6h), X(t)]). Check the "
                "dataset ('input_trajectory') and model.in_vars."
            )

        # ---------------------------------------------------------------------
        # ROLLOUT STEP 1: Predict t+6h state from initial x_batch
        # ---------------------------------------------------------------------
        pred = model(
            x_batch,
            edge_index,
            edge_index_vert=edge_index_vert,
            static_topo=static_topo,
        )
        pred = torch.nan_to_num(pred, nan=0.0, posinf=10.0, neginf=-10.0)

        loss, metrics = criterion(
            pred=pred,
            target=y_batch,
            edge_index=edge_index,
            edge_index_vert=edge_index_vert,
            graph_mesh_ops=graph_mesh_ops,
            valid_mask=valid_mask,
            h_3d=h_3d,
            static_topo=static_topo,
        )
        total_loss = loss

        # ---------------------------------------------------------------------
        # ROLLOUT STEP 2: Predict t+12h state from predicted t+6h state
        # ---------------------------------------------------------------------
        if y_batch_12h is not None:
            # Shift the window exactly like the forecast rollout:
            # [X(t), X_pred(t+6h)] -> X(t+12h)
            out_vars = pred.shape[1]
            pred_in_12h = torch.cat(
                [x_batch[:, out_vars : 2 * out_vars, :, :], pred], dim=1
            )
            static_topo_step2 = (
                static_topo_12h if static_topo_12h is not None else static_topo
            )
            pred_12h = model(
                pred_in_12h,
                edge_index,
                edge_index_vert=edge_index_vert,
                static_topo=static_topo_step2,
            )
            pred_12h = torch.nan_to_num(pred_12h, nan=0.0, posinf=10.0, neginf=-10.0)

            loss_12h, _ = criterion(
                pred=pred_12h,
                target=y_batch_12h,
                edge_index=edge_index,
                edge_index_vert=edge_index_vert,
                graph_mesh_ops=graph_mesh_ops,
                valid_mask=valid_mask_12h if valid_mask_12h is not None else valid_mask,
                h_3d=h_3d_12h if h_3d_12h is not None else h_3d,
                static_topo=static_topo_step2,
            )
            total_loss += rollout_discount * loss_12h

        # Satellite Forward Operators: the state is already ln(T [K]) / ln(P [Pa])
        t_k = torch.clamp(torch.exp(pred[:, 0, :, :]), min=180.0, max=330.0)
        p_hpa = torch.clamp(torch.exp(pred[:, 6, :, :]) / 100.0, min=0.01, max=1050.0)
        p_pa = p_hpa * 100.0

        op_kwargs = {"h_3d": h_3d} if h_3d is not None else {}

        # Conventional Observation Loss
        w_conv = loss_cfg.get("w_conv", 0.05)
        if w_conv > 0.0 and obs_conv_val is not None:
            conv_val = torch.nan_to_num(obs_conv_val.to(device), nan=0.0)
            if obs_conv_mask is not None:
                conv_m = torch.nan_to_num(obs_conv_mask.to(device), nan=0.0)
                loss_conv = torch.sum(((pred - conv_val) ** 2) * conv_m) / (
                    torch.sum(conv_m) + 1e-8
                )
            else:
                loss_conv = F.mse_loss(pred, conv_val)
        else:
            loss_conv = torch.tensor(0.0, device=device)

        total_loss += w_conv * loss_conv
        metrics["loss_conv"] = loss_conv.item()

        # AMSU-A Radiance Loss
        w_rad_amsua = loss_cfg.get("w_rad_amsua", loss_cfg.get("w_rad", 0.01))
        if w_rad_amsua > 0.0 and obs_amsua_tb is not None:
            tb_sim = torch.nan_to_num(amsua_op(t_k, p_hpa, **op_kwargs), nan=240.0)
            tb_obs = torch.nan_to_num(obs_amsua_tb.to(device), nan=240.0)

            if tb_sim.dim() == 3 and tb_sim.shape[1] != 15 and tb_sim.shape[2] == 15:
                tb_sim = tb_sim.permute(0, 2, 1)
            if tb_obs.dim() == 3 and tb_obs.shape[1] != 15 and tb_obs.shape[2] == 15:
                tb_obs = tb_obs.permute(0, 2, 1)

            err = amsua_obs_err.view(1, 15, 1)
            innov = (tb_obs - tb_sim) / err
            if obs_amsua_mask is not None:
                m = torch.nan_to_num(obs_amsua_mask.to(device), nan=0.0)
                if m.dim() == 3 and m.shape[1] != 15 and m.shape[2] == 15:
                    m = m.permute(0, 2, 1)
                loss_rad_amsua = torch.sum((innov**2) * m) / (
                    15.0 * torch.sum(m) + 1e-8
                )
            else:
                loss_rad_amsua = torch.mean(innov**2) / 15.0
        else:
            loss_rad_amsua = torch.tensor(0.0, device=device)

        total_loss += w_rad_amsua * loss_rad_amsua
        metrics["loss_rad_amsua"] = loss_rad_amsua.item()

        # IASI Radiance Loss
        w_rad_iasi = loss_cfg.get("w_rad_iasi", loss_cfg.get("w_rad", 0.01))
        if w_rad_iasi > 0.0 and obs_iasi_tb is not None:
            tb_sim = torch.nan_to_num(iasi_op(t_k, p_pa, **op_kwargs), nan=240.0)
            tb_obs = torch.nan_to_num(obs_iasi_tb.to(device), nan=240.0)

            if tb_sim.dim() == 3 and tb_sim.shape[1] != 30 and tb_sim.shape[2] == 30:
                tb_sim = tb_sim.permute(0, 2, 1)
            if tb_obs.dim() == 3 and tb_obs.shape[1] != 30 and tb_obs.shape[2] == 30:
                tb_obs = tb_obs.permute(0, 2, 1)

            err = iasi_obs_err.view(1, 30, 1)
            innov = (tb_obs - tb_sim) / err
            if obs_iasi_mask is not None:
                m = torch.nan_to_num(obs_iasi_mask.to(device), nan=0.0)
                if m.dim() == 3 and m.shape[1] != 30 and m.shape[2] == 30:
                    m = m.permute(0, 2, 1)
                loss_rad_iasi = torch.sum((innov**2) * m) / (30.0 * torch.sum(m) + 1e-8)
            else:
                loss_rad_iasi = torch.mean(innov**2) / 30.0
        else:
            loss_rad_iasi = torch.tensor(0.0, device=device)

        total_loss += w_rad_iasi * loss_rad_iasi
        metrics["loss_rad_iasi"] = loss_rad_iasi.item()

        metrics["loss_total"] = total_loss.item()

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(
                f"  [WARNING] Batch {batch_idx + 1}/{num_batches} yielded non-finite loss. Skipping step...",
                flush=True,
            )
            optimizer.zero_grad()
            continue

        loss_accum = total_loss / accum_steps
        loss_accum.backward()

        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == num_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        if not epoch_losses:
            epoch_losses = dict.fromkeys(metrics.keys(), 0.0)

        for k, v in metrics.items():
            epoch_losses[k] += v / num_batches

        if (batch_idx + 1) % log_batch_freq == 0 or (batch_idx + 1) == num_batches:
            elapsed_batch_time = time.time() - batch_start_time
            rate = (
                log_batch_freq / elapsed_batch_time if elapsed_batch_time > 0 else 0.0
            )
            pct = ((batch_idx + 1) / num_batches) * 100.0

            print(
                f"[Epoch {epoch:03d}] Batch {batch_idx + 1:04d}/{num_batches:04d} ({pct:5.1f}%)\n"
                f"\tTotal Loss: {metrics['loss_total']:.5e}\n"
                f"\t\tState MSE: {metrics.get('loss_mse', 0.0):.5e}\n"
                f"\t\tMOMENTUM: {metrics.get('loss_momentum', 0.0):.5e}\n"
                f"\t\tVertical MOMENTUM: {metrics.get('loss_vert_dynamics', 0.0):.5e}\n"
                f"\t\tContinuity: {metrics.get('loss_continuity', 0.0):.5e}\n"
                f"\t\tSpeed: {rate:.2f} batch/s",
                flush=True,
            )
            batch_start_time = time.time()

    total_epoch_time = time.time() - start_time
    print(f"[TRAIN] Epoch {epoch:03d} Completed in {total_epoch_time:.2f}s", flush=True)
    return epoch_losses


def train_model(
    cfg: dict, synthetic: bool = False, checkpoint_path_overridden: bool = False
):
    """Train the surrogate.

    ``synthetic`` trains on random data (dry run); checkpoints then go to
    ``<checkpoint_path>_synthetic<ext>`` unless ``checkpoint_path_overridden``
    (an explicit --checkpoint_path), and training never resumes.
    """
    paths = cfg["paths"]
    mesh_cfg = cfg["mesh"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    loss_cfg = cfg["loss_weights"]

    print("=" * 80, flush=True)
    print("[TRAIN] Initializing AIDA GNN Surrogate Model Training", flush=True)
    print(
        f"[TRAIN] Epochs: {train_cfg['epochs']} | "
        f"Batch Size: {train_cfg['batch_size']} | Learning Rate: {train_cfg['lr']}",
        flush=True,
    )
    print("=" * 80, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Operating on compute device: {device}", flush=True)

    # model.num_levels is authoritative (mesh.num_levels is a legacy alias)
    num_levels = resolve_num_levels(cfg)
    rollout_steps = int((cfg.get("dataset") or {}).get("rollout_steps", 1))
    print(
        f"[TRAIN] Vertical levels: {num_levels} | Rollout steps: {rollout_steps}",
        flush=True,
    )

    zarr_path = paths.get("zarr_path")
    if not synthetic:
        if not zarr_path or not os.path.exists(zarr_path):
            raise FileNotFoundError(
                f"[ERROR] Zarr dataset '{zarr_path}' not found; pass --synthetic for "
                "a dry run on random data."
            )
        print(f"[TRAIN] Loading Zarr dataset store from: '{zarr_path}'...", flush=True)
        obs_dir = paths.get("obs_dir", None)
        if obs_dir and os.path.exists(obs_dir):
            print(
                f"[TRAIN] Loading observation directory from: '{obs_dir}'...",
                flush=True,
            )
        else:
            obs_dir = None
        dataset = LogState4DForecastDataset(
            zarr_path=zarr_path, obs_dir=obs_dir, rollout_steps=rollout_steps
        )
        if dataset.num_levels != num_levels:
            raise ValueError(
                f"[ERROR] Zarr dataset has {dataset.num_levels} levels but the config "
                f"sets num_levels={num_levels} (model.num_levels / mesh.num_levels)."
            )
        num_nodes = dataset.num_nodes
        if dataset.has_node_coords:
            # Pentagon handling is index-based (nodes 0-11); make sure it is valid
            validate_pentagon_latitudes(dataset.latitudes)
        else:
            print(
                "[WARNING] Zarr dataset has no node latitudes; skipped the check that "
                "nodes 0-11 are the 12 icosahedron pentagons.",
                flush=True,
            )
        lat_deg = torch.tensor(dataset.latitudes, dtype=torch.float32)
        lon_deg = torch.tensor(dataset.longitudes, dtype=torch.float32)
    else:
        print(
            "\n" + "!" * 80 + "\n"
            "[WARNING] --synthetic: training on RANDOM data (dry run). The resulting "
            "checkpoint is NOT a usable weather model.\n" + "!" * 80 + "\n",
            flush=True,
        )
        num_nodes = mesh_cfg.get("num_nodes", 40962)
        dataset = SyntheticAIDAStateDataset(
            num_samples=mesh_cfg.get("samples", 100),
            num_nodes=num_nodes,
            num_levels=num_levels,
            rollout_steps=rollout_steps,
        )
        lat_deg = torch.linspace(-90, 90, num_nodes)
        lon_deg = torch.linspace(-180, 180, num_nodes)

    dataloader = DataLoader(dataset, batch_size=train_cfg["batch_size"], shuffle=True)
    print(
        f"[TRAIN] DataLoader created with {len(dataloader)} total batches.", flush=True
    )

    print(
        "[GRAPH] Setting up mesh connectivity edge indices (Horizontal & Vertical)...",
        flush=True,
    )
    edge_index = generate_or_load_edge_index(
        num_nodes=num_nodes, edge_file=paths["edges_path"]
    ).to(device)

    edge_index_vert = generate_vertical_edge_index(
        num_nodes=num_nodes, num_levels=num_levels
    ).to(device)

    print(
        "[GRAPH] Pre-computing M4 mesh sparse differential operators (Grad/Div)...",
        flush=True,
    )
    Gx_sparse, Gy_sparse = build_icosahedral_differential_operators(
        lat_deg=lat_deg, lon_deg=lon_deg, edge_index=edge_index.cpu()
    )
    graph_mesh_ops = M4MeshOperators(
        Gx_sparse=Gx_sparse, Gy_sparse=Gy_sparse, lat_deg=lat_deg
    ).to(device)

    in_vars = model_cfg.get("in_vars", 14)
    out_vars = model_cfg.get("out_vars", 7)
    num_static_feats = model_cfg.get("num_static_feats", 4)

    print("[MODEL] Building Icosahedral GNN Surrogate Network...", flush=True)
    model = IcosahedralGNNSurrogate(
        in_vars=in_vars,
        out_vars=out_vars,
        num_static_feats=num_static_feats,
        hidden_dim=model_cfg["hidden_dim"],
        num_levels=num_levels,
        num_layers=model_cfg.get("num_layers", 4),
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"[MODEL] Total Parameters    : {total_params:,}", flush=True)
    print(f"[MODEL] Trainable Parameters: {trainable_params:,}", flush=True)

    criterion = AIDASurrogateLoss(num_levels=num_levels, **loss_cfg).to(device)

    print("[MODEL] Initializing Satellite Radiance Operators...", flush=True)
    amsua_op = DifferentiableAMSUAOperator().to(device)
    amsua_obs_err = torch.tensor(
        [
            2.5,
            2.2,
            1.2,
            0.6,
            0.3,
            0.25,
            0.25,
            0.25,
            0.25,
            0.35,
            0.55,
            0.8,
            1.2,
            1.8,
            3.5,
        ],
        dtype=torch.float32,
        device=device,
    )

    iasi_op = DifferentiableIASIOperator(num_levels=num_levels).to(device)
    iasi_obs_err = iasi_op.obs_errors.to(device)

    hms_op = DifferentiableHMSOperator(num_levels=num_levels).to(device)
    hms_obs_err = hms_op.obs_errors.to(device)

    atms_op = DifferentiableATMSOperator(num_levels=num_levels).to(device)
    atms_obs_err = atms_op.obs_errors.to(device)

    cris_op = DifferentiableCrISOperator(num_levels=num_levels).to(device)
    cris_obs_err = cris_op.obs_errors.to(device)

    seviri_op = DifferentiableSEVIRIOperator(num_levels=num_levels).to(device)
    seviri_obs_err = seviri_op.obs_errors.to(device)

    gsrasr_op = DifferentiableGSRASROperator(num_levels=num_levels).to(device)
    gsrasr_obs_err = gsrasr_op.obs_errors.to(device)

    gsrcsr_op = DifferentiableGSRCSROperator(num_levels=num_levels).to(device)
    gsrcsr_obs_err = gsrcsr_op.obs_errors.to(device)

    ahicsr_op = DifferentiableAHICSROperator(num_levels=num_levels).to(device)
    ahicsr_obs_err = ahicsr_op.obs_errors.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )

    checkpoint_path = paths["checkpoint_path"]
    if synthetic and not checkpoint_path_overridden:
        base_name, ext = os.path.splitext(checkpoint_path)
        checkpoint_path = f"{base_name}_synthetic{ext}"
        print(
            f"[TRAIN] --synthetic: checkpoints are written to '{checkpoint_path}'.",
            flush=True,
        )
    save_interval = train_cfg.get("save_interval", 5)
    epochs = train_cfg["epochs"]
    log_interval = train_cfg.get("log_interval", 1)
    accum_steps = train_cfg.get("accum_steps", 4)
    log_batch_freq = train_cfg.get("log_batch_freq", 50)

    print(
        f"[TRAIN] Active Satellite Weights: AMSU-A={loss_cfg.get('w_rad_amsua', 0.05)}, "
        f"IASI={loss_cfg.get('w_rad_iasi', 0.05)}, ATMS={loss_cfg.get('w_rad_atms', 0.0)}",
        flush=True,
    )

    print("\n[TRAIN] Beginning Main Training Loop...", flush=True)

    start_epoch = 1
    resume_ckpt = train_cfg.get("resume_checkpoint", checkpoint_path)
    if synthetic:
        if resume_ckpt and os.path.exists(resume_ckpt):
            print(
                f"[TRAIN] --synthetic: not resuming from '{resume_ckpt}'.", flush=True
            )
        resume_ckpt = None
    if resume_ckpt and os.path.exists(resume_ckpt):
        print(f"[TRAIN] Resuming training from checkpoint: '{resume_ckpt}'", flush=True)
        ckpt_data = torch.load(resume_ckpt, map_location=device, weights_only=True)
        ckpt_version = (
            ckpt_data.get("format_version") if isinstance(ckpt_data, dict) else None
        )
        if ckpt_version is None or int(ckpt_version) < CHECKPOINT_FORMAT_VERSION:
            raise RuntimeError(
                f"[ERROR] Checkpoint '{resume_ckpt}' has format_version="
                f"{ckpt_version} (< {CHECKPOINT_FORMAT_VERSION}): it was trained "
                "before the Phase 3 numerics fixes (forecast pairs, loss units, "
                "pentagon handling) and cannot be resumed. Remove "
                "training.resume_checkpoint from the config, or move the file away "
                "if it is the default paths.checkpoint_path, to start fresh."
            )
        state_dict = dict(ckpt_data["model_state_dict"])
        # Pentagon-filter buffers are derived from the graph and rebuilt on the
        # first forward pass; checkpoints saved before they became
        # non-persistent still contain them, so drop them here.
        derived_keys = [k for k in state_dict if k.startswith("pentagon_filter.")]
        for key in derived_keys:
            state_dict.pop(key)
        if derived_keys:
            print(
                f"[TRAIN] Ignoring derived checkpoint buffer(s) {derived_keys} "
                "(rebuilt from the graph).",
                flush=True,
            )
        model.load_state_dict(state_dict)
        if "optimizer_state_dict" in ckpt_data:
            optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
        start_epoch = ckpt_data.get("epoch", 0) + 1
        print(
            f"[TRAIN] Successfully loaded state! Resuming from Epoch {start_epoch:03d}...",
            flush=True,
        )

    for epoch in range(start_epoch, epochs + 1):
        epoch_losses = train_epoch(
            epoch=epoch,
            total_epochs=epochs,
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            edge_index=edge_index,
            edge_index_vert=edge_index_vert,
            graph_mesh_ops=graph_mesh_ops,
            amsua_op=amsua_op,
            amsua_obs_err=amsua_obs_err,
            iasi_op=iasi_op,
            iasi_obs_err=iasi_obs_err,
            hms_op=hms_op,
            hms_obs_err=hms_obs_err,
            atms_op=atms_op,
            atms_obs_err=atms_obs_err,
            cris_op=cris_op,
            cris_obs_err=cris_obs_err,
            seviri_op=seviri_op,
            seviri_obs_err=seviri_obs_err,
            gsrasr_op=gsrasr_op,
            gsrasr_obs_err=gsrasr_obs_err,
            gsrcsr_op=gsrcsr_op,
            gsrcsr_obs_err=gsrcsr_obs_err,
            ahicsr_op=ahicsr_op,
            ahicsr_obs_err=ahicsr_obs_err,
            loss_cfg=loss_cfg,
            accum_steps=accum_steps,
            log_batch_freq=log_batch_freq,
        )

        if epoch % log_interval == 0 or epoch == epochs:
            print(
                "\n" + "=" * 110 + "\n"
                f" EPOCH {epoch:03d}/{epochs:03d} SUMMARY LOSS BREAKDOWN\n"
                f" " + "-" * 108 + "\n"
                f"  TOTAL LOSS    : {epoch_losses.get('loss_total', 0.0):12.5e} | "
                f"STATE MSE     : {epoch_losses.get('loss_mse', 0.0):12.5e}\n"
                f"  WIND KE LOSS  : {epoch_losses.get('loss_wind_ke', 0.0):12.5e} | "
                f"WIND DIR LOSS : {epoch_losses.get('loss_wind_dir', 0.0):12.5e}\n"
                f"  CONV OBS LOSS : {epoch_losses.get('loss_conv', 0.0):12.5e} | "
                f"LAPLACIAN P   : {epoch_losses.get('loss_laplacian_p', 0.0):12.5e}\n"
                f"  AMSU-A RAD    : {epoch_losses.get('loss_rad_amsua', 0.0):12.5e} | "
                f"IASI RAD      : {epoch_losses.get('loss_rad_iasi', 0.0):12.5e}\n"
                f"=" * 110 + "\n",
                flush=True,
            )

        if epoch % save_interval == 0 or epoch == epochs:
            base_name, ext = os.path.splitext(checkpoint_path)
            epoch_ckpt_path = f"{base_name}_epoch_{epoch:03d}{ext}"
            save_checkpoint(epoch_ckpt_path, model, optimizer, epoch, cfg, criterion)
            save_checkpoint(checkpoint_path, model, optimizer, epoch, cfg, criterion)


def main():
    parser = argparse.ArgumentParser(
        description="Train AIDA GNN Surrogate Model via YAML Config"
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config",
    )
    for key in CONFIG_PATH_KEYS:
        parser.add_argument(
            f"--{key}",
            type=str,
            default=None,
            help=f"Override paths.{key} from the config (relative to the current directory)",
        )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help=(
            "Dry run on random data instead of the Zarr dataset; checkpoints go to "
            "<name>_synthetic.pt next to paths.checkpoint_path (e.g. "
            "aida_gnn_synthetic.pt) unless --checkpoint_path is given, and training "
            "never resumes"
        ),
    )
    args = parser.parse_args()
    overrides = {key: getattr(args, key) for key in CONFIG_PATH_KEYS}
    cfg = load_config(args.config, overrides=overrides)
    warn_config_issues(cfg)
    train_model(
        cfg,
        synthetic=args.synthetic,
        checkpoint_path_overridden=bool(args.checkpoint_path),
    )


if __name__ == "__main__":
    main()
