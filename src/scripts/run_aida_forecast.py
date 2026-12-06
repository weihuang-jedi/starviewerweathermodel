#!/usr/bin/env python3
"""
scripts/run_aida_forecast.py
-----------------------------
Autoregressive Evaluation & Inference Pipeline for AIDA GNN Model.
Executes multi-step forecast rollouts and exports complete NetCDF files
cloned directly from the truth/initial NetCDF dataset structure and attributes.

Time convention of every output file (cfgrib/CF):
  time = X0 (forecast reference time), step = lead, valid_time = X0 + lead,
  plus scalar forecast_reference_time (X0) and lead_time (hours) and the global
  attributes forecast_reference_time / lead_time_hours. Output files are named
  by the template with {lead} = hours since X0.
"""

import argparse
import os
import string
import sys
from datetime import datetime, timedelta, timezone

import netCDF4 as nc
import numpy as np
import torch

# Ensure src directory is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.config_utils import CHECKPOINT_FORMAT_VERSION, resolve_num_levels
from models.dataset import FORECAST_STEP_HOURS as STEP_HOURS
from models.dataset import (
    NUM_BASE_STATIC_FEATS,
    STATIC_LSM_NAMES,
    STATIC_TERRAIN_NAMES,
    build_static_features,
    normalize_lat_lon,
    select_surface_feature,
)
from models.gnn import IcosahedralGNNSurrogate
from models.graph import (
    generate_vertical_edge_index,
    pentagon_indices,
    validate_pentagon_latitudes,
)

# Fallback model hyper-parameters, used only for checkpoints without a saved
# training config (the values of the original hardcoded forecast setup).
DEFAULT_MODEL_KWARGS = {
    "in_vars": 14,
    "out_vars": 7,
    "num_static_feats": 4,
    "hidden_dim": 256,
    "num_levels": 32,
    "num_layers": 4,
}

# Time-related variables rewritten for every forecast step instead of being
# cloned from the X0 template.
TIME_METADATA_VARS = (
    "time",
    "valid_time",
    "step",
    "forecast_reference_time",
    "lead_time",
)
STEP_UNIT_FACTORS = {"hours": 1.0, "minutes": 60.0, "seconds": 3600.0, "days": 1 / 24}


def remove_pentagon_artifacts(field_3d, edge_index, num_nodes=40962, passes=2):
    """
    Applies multi-pass 2-hop ring smoothing strictly to the 12 pentagonal nodes
    and their immediate neighbor ring on a physical 3D field [Levels, Nodes].
    """
    src_raw, dst_raw = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
    base_mask = (src_raw < num_nodes) & (dst_raw < num_nodes)
    src, dst = src_raw[base_mask], dst_raw[base_mask]

    # The 12 pentagon nodes are 0-11 by mesh construction (see models.graph)
    pent_idx = pentagon_indices(num_nodes).numpy()

    field_clean = (
        field_3d.copy() if isinstance(field_3d, np.ndarray) else field_3d.clone()
    )

    for _ in range(passes):
        for p_node in pent_idx:
            # 1-hop neighbors
            nbrs1 = src[dst == p_node]
            if len(nbrs1) == 0:
                nbrs1 = dst[src == p_node]
            nbrs1 = np.unique(nbrs1)

            # 2-hop neighbors (neighbors of 1-hop nodes excluding the pentagon itself)
            nbrs2_list = []
            for n1 in nbrs1:
                n2 = src[dst == n1]
                nbrs2_list.extend(n2)
            nbrs2 = np.unique(nbrs2_list)
            nbrs2 = nbrs2[nbrs2 != p_node]

            # Smooth 1-hop ring nodes using 2-hop context
            for n1 in nbrs1:
                sub_nbrs = src[dst == n1]
                sub_nbrs = sub_nbrs[sub_nbrs != p_node]
                if len(sub_nbrs) > 0:
                    if isinstance(field_clean, np.ndarray):
                        field_clean[:, n1] = np.mean(field_clean[:, sub_nbrs], axis=-1)
                    else:
                        field_clean[:, n1] = torch.mean(
                            field_clean[:, sub_nbrs], dim=-1
                        )

            # Smooth center pentagon node
            if isinstance(field_clean, np.ndarray):
                field_clean[:, p_node] = np.mean(field_clean[:, nbrs1], axis=-1)
            else:
                field_clean[:, p_node] = torch.mean(field_clean[:, nbrs1], dim=-1)

    return field_clean


def _read_float_array(var) -> np.ndarray:
    """Read a netCDF4 variable as a float ndarray with masked values set to NaN."""
    raw = np.ma.asarray(var[:])
    if not np.issubdtype(raw.dtype, np.floating):
        raw = raw.astype(np.float32)
    return np.ma.filled(raw, np.nan)


def load_logstate_file(filepath):
    """
    Loads an initial-condition NetCDF file into natural log-states
    [1, 7, Levels, Nodes] and returns the raw static inputs
    (terrain height, land-sea mask, latitude, longitude) used to build the
    static node features exactly as in training (models.dataset.build_static_features).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"[ERROR] Required file not found: '{filepath}'")

    with nc.Dataset(filepath, "r") as ds:
        var_spec = [
            ["ln_t_icosahedral", "log_T", "ln_T", "T"],  # Ch 0: ln(T) ~ [5.10, 5.85]
            ["u_icosahedral", "u", "U"],  # Ch 1: u
            ["v_icosahedral", "v", "V"],  # Ch 2: v
            ["w_icosahedral", "w", "W"],  # Ch 3: w
            ["q_icosahedral", "q", "Q"],  # Ch 4: q
            ["ln_rho_icosahedral", "log_rho", "ln_rho", "rho"],  # Ch 5: ln(rho)
            [
                "ln_p_icosahedral",
                "log_P",
                "ln_P",
                "P",
            ],  # Ch 6: ln(P_Pa) ~ [4.60, 11.60]
        ]

        data_list = []
        for aliases in var_spec:
            found_key = next((k for k in aliases if k in ds.variables), None)
            if found_key is None:
                raise KeyError(f"[ERROR] Missing key {aliases} in '{filepath}'")

            # Masked values become NaN (integer types are cast to float first);
            # refuse missing values outright instead of feeding them to the model.
            var_data = _read_float_array(ds.variables[found_key])
            if np.isnan(var_data).any():
                n_missing = int(np.isnan(var_data).sum())
                raise ValueError(
                    f"[ERROR] Variable '{found_key}' in '{filepath}' contains "
                    f"{n_missing} missing (masked/NaN) values; refusing to run the "
                    "forecast on incomplete initial conditions."
                )
            if var_data.ndim == 2:
                var_data = var_data[np.newaxis, ...]

            # Convert raw physical variables to natural log IF necessary
            if found_key == "T":
                var_data = np.log(np.maximum(var_data, 100.0))
            elif found_key == "P":
                p_pa = var_data * 100.0 if np.mean(var_data) < 2000.0 else var_data
                var_data = np.log(np.maximum(p_pa, 1.0))
            elif found_key == "rho":
                var_data = np.log(np.maximum(var_data, 1e-6))

            data_list.append(var_data)

        state = np.stack(data_list, axis=1)  # [1, 7, Levels, Nodes]

        # Raw static inputs, selected and cleaned exactly like the training dataset
        num_nodes = state.shape[-1]
        if "latitude" not in ds.variables or "longitude" not in ds.variables:
            raise KeyError(
                f"[ERROR] '{filepath}' has no latitude/longitude variables, which "
                "are required for the static features (Coriolis, cos SZA)."
            )
        lats, lons = normalize_lat_lon(
            _read_float_array(ds.variables["latitude"]),
            _read_float_array(ds.variables["longitude"]),
        )
        surface = {
            name: _read_float_array(ds.variables[name])
            for name in STATIC_TERRAIN_NAMES + STATIC_LSM_NAMES
            if name in ds.variables
        }
        for label, names in (
            ("terrain height", STATIC_TERRAIN_NAMES),
            ("land-sea mask", STATIC_LSM_NAMES),
        ):
            if not any(name in surface for name in names):
                print(
                    f"[WARNING] '{filepath}' has no {label} variable {list(names)}; "
                    "using zeros (the same fallback as the training dataset)."
                )
        static_inputs = {
            "h_terrain": select_surface_feature(
                surface, STATIC_TERRAIN_NAMES, num_nodes
            ),
            "land_sea_mask": select_surface_feature(
                surface, STATIC_LSM_NAMES, num_nodes
            ),
            "latitudes": lats,
            "longitudes": lons,
        }

        return torch.from_numpy(state).float(), static_inputs


def read_valid_time(filepath):
    """Return an analysis (step-0) file's ``time`` as a naive UTC datetime, or
    None if unusable. For the X(X0) and X(X0-6h) input files ``time`` is the
    analysis time, i.e. the valid time of the state.

    Unusable means: no ``time`` variable, no CF ``units``, a missing value, more
    than one time, an undecodable value, or the 1970-01-01T00:00 Unix epoch
    (the symptom of a lost/zero timestamp).
    """
    with nc.Dataset(filepath, "r") as ds:
        if "time" not in ds.variables:
            return None
        tvar = ds.variables["time"]
        units = getattr(tvar, "units", None)
        if not units or "since" not in units:
            return None
        values = np.ma.asarray(tvar[:]).ravel()
        if values.size != 1 or np.ma.is_masked(values[0]):
            return None
        try:
            dt = nc.num2date(
                values[0],
                units,
                getattr(tvar, "calendar", "standard"),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )
        except (ValueError, TypeError):
            return None
    dt = datetime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
    if dt == datetime(1970, 1, 1):
        print(f"[WARNING] '{filepath}' time is the 1970-01-01 epoch; ignoring it.")
        return None
    return dt


def resolve_init_time(zero_file, m06h_file, init_time_arg):
    """Determine X0 (forecast reference time) as a naive UTC datetime.

    Uses the X0 file's ``time``; ``--init_time`` is required when that is
    unusable and must agree with it when both exist. Never falls back to 1970.
    """
    file_time = read_valid_time(zero_file)
    if (
        file_time is not None
        and init_time_arg is not None
        and file_time != init_time_arg
    ):
        raise ValueError(
            f"[ERROR] --init_time {init_time_arg:%Y%m%d%H} disagrees with the time "
            f"{file_time:%Y-%m-%d %H:%M} stored in '{zero_file}'."
        )
    init_time = file_time if file_time is not None else init_time_arg
    if init_time is None:
        raise ValueError(
            f"[ERROR] '{zero_file}' has no usable time variable; pass "
            "--init_time YYYYMMDDHH (the X0 analysis time)."
        )

    prev_time = read_valid_time(m06h_file)
    expected_prev = init_time - timedelta(hours=STEP_HOURS)
    if prev_time is None:
        print(
            f"[WARNING] '{m06h_file}' has no usable time; skipped the check that it "
            f"is valid at X0 - {STEP_HOURS}h = {expected_prev:%Y-%m-%d %H:%M}."
        )
    elif prev_time != expected_prev:
        raise ValueError(
            f"[ERROR] '{m06h_file}' is valid at {prev_time:%Y-%m-%d %H:%M}, but the "
            f"-6h input must be valid at X0 - {STEP_HOURS}h = {expected_prev:%Y-%m-%d %H:%M}."
        )
    return init_time


def _unix_seconds(dt: datetime) -> float:
    return dt.replace(tzinfo=timezone.utc).timestamp()


def build_model_from_checkpoint(checkpoint, device):
    """Instantiate IcosahedralGNNSurrogate from the checkpoint's training config.

    Falls back to DEFAULT_MODEL_KWARGS (plus the legacy num_layers guess) only
    when the checkpoint carries no ``config["model"]``. Raises if any model
    parameter is missing from the checkpoint.
    """
    is_dict = isinstance(checkpoint, dict)
    state_dict = (
        checkpoint.get("model_state_dict", checkpoint) if is_dict else checkpoint
    )
    cfg = checkpoint.get("config") if is_dict else None
    model_cfg = (cfg or {}).get("model") or {}

    format_version = checkpoint.get("format_version") if is_dict else None
    if format_version is None or int(format_version) < CHECKPOINT_FORMAT_VERSION:
        print(
            f"[WARNING] Checkpoint format_version={format_version} "
            f"(< {CHECKPOINT_FORMAT_VERSION}): the model was trained before the "
            "Phase 3 numerics fixes (forecast pairs, loss units, pentagon handling); "
            "its forecasts may be inconsistent with the current pipeline."
        )

    kwargs = dict(DEFAULT_MODEL_KWARGS)
    if model_cfg:
        for key in (
            "in_vars",
            "out_vars",
            "num_static_feats",
            "hidden_dim",
            "num_layers",
        ):
            if key in model_cfg:
                kwargs[key] = int(model_cfg[key])
        # Match training exactly: model.num_levels is authoritative,
        # mesh.num_levels a legacy alias (default 32).
        kwargs["num_levels"] = resolve_num_levels(cfg)
        print(f"[FORECAST] Model hyper-parameters from checkpoint config: {kwargs}")
    else:
        kwargs["num_layers"] = 8 if any("gnn_layers.4" in k for k in state_dict) else 4
        print(
            "[WARNING] Checkpoint has no training config; using default model "
            f"hyper-parameters {kwargs}."
        )

    if kwargs["in_vars"] != 2 * kwargs["out_vars"]:
        raise ValueError(
            f"[ERROR] The rollout needs in_vars == 2 * out_vars ([X(t-6h), X(t)]); "
            f"checkpoint has in_vars={kwargs['in_vars']}, out_vars={kwargs['out_vars']}."
        )
    if kwargs["num_static_feats"] > NUM_BASE_STATIC_FEATS + 1:
        raise ValueError(
            f"[ERROR] num_static_feats={kwargs['num_static_feats']} is not supported; "
            f"build_static_features provides at most {NUM_BASE_STATIC_FEATS + 1}."
        )

    model = IcosahedralGNNSurrogate(**kwargs).to(device)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if unexpected_keys:
        print(f"[FORECAST] Ignored non-matching keys: {unexpected_keys}")
    if missing_keys:
        raise RuntimeError(
            f"[ERROR] Checkpoint is missing {len(missing_keys)} model parameter(s): "
            f"{missing_keys}"
        )
    model.eval()
    return model, kwargs


def _copy_var_attrs(src_var, out_var, skip_fill: bool = False) -> None:
    attrs = {k: src_var.getncattr(k) for k in src_var.ncattrs()}
    if skip_fill:
        attrs.pop("_FillValue", None)
    out_var.setncatts(attrs)


def _write_scalar_like(src, dst, name, value) -> None:
    """Clone variable ``name`` from ``src`` and set it to ``value``.

    Integer variables are promoted to float64 if ``value`` is not integral.
    """
    tvar = src.variables[name]
    datatype = tvar.datatype
    promote = (
        np.issubdtype(np.dtype(datatype), np.integer) and not float(value).is_integer()
    )
    if promote:
        datatype = "f8"
    out_var = dst.createVariable(name, datatype, tvar.dimensions)
    _copy_var_attrs(tvar, out_var, skip_fill=promote)
    out_var[...] = value


def write_time_metadata(src, dst, init_time: datetime, lead_hours: int) -> None:
    """Write time metadata following the cfgrib/CF forecast convention.

    - ``time``       = X0, the forecast reference (initial) time
    - ``step``       = lead, in the template's step units (only if the template has it)
    - ``valid_time`` = X0 + lead (created if the template has none)
    - ``forecast_reference_time`` = X0 and ``lead_time`` = lead hours (int)
    - Global attributes ``forecast_reference_time`` (ISO 8601) and ``lead_time_hours``.

    Template units/calendars are kept; without a usable template ``time`` the
    units are ``hours since X0`` (proleptic_gregorian).
    """
    valid_time = init_time + timedelta(hours=lead_hours)
    ref_units = f"hours since {init_time:%Y-%m-%d %H:%M:%S}"
    ref_calendar = "proleptic_gregorian"

    def cf_units(name):
        if name not in src.variables:
            return None, None
        tvar = src.variables[name]
        units = getattr(tvar, "units", None)
        if not units or "since" not in units:
            print(f"[WARNING] Template '{name}' has no CF time units; rewriting it.")
            return None, None
        return units, getattr(tvar, "calendar", "standard")

    def write_new_time(name, value_dt, units, calendar, long_name, standard_name):
        out_var = dst.createVariable(name, "f8", ())
        out_var.setncatts(
            {
                "standard_name": standard_name,
                "long_name": long_name,
                "units": units,
                "calendar": calendar,
            }
        )
        out_var[...] = nc.date2num(value_dt, units, calendar)

    # time = X0
    time_units, time_calendar = cf_units("time")
    if time_units:
        _write_scalar_like(
            src, dst, "time", nc.date2num(init_time, time_units, time_calendar)
        )
        ref_units, ref_calendar = time_units, time_calendar
    else:
        write_new_time(
            "time",
            init_time,
            ref_units,
            ref_calendar,
            "forecast reference (initial) time X0",
            "forecast_reference_time",
        )

    # valid_time = X0 + lead
    vt_units, vt_calendar = cf_units("valid_time")
    if vt_units:
        _write_scalar_like(
            src, dst, "valid_time", nc.date2num(valid_time, vt_units, vt_calendar)
        )
    else:
        write_new_time(
            "valid_time",
            valid_time,
            ref_units,
            ref_calendar,
            "forecast valid time (X0 + lead)",
            "time",
        )

    # step = lead
    if "step" in src.variables:
        units = str(getattr(src.variables["step"], "units", "")).strip().lower()
        if units in STEP_UNIT_FACTORS:
            _write_scalar_like(src, dst, "step", lead_hours * STEP_UNIT_FACTORS[units])
        else:
            print(
                f"[WARNING] Template 'step' has unsupported units '{units}'; dropped."
            )

    ref_var = dst.createVariable("forecast_reference_time", "f8", ())
    ref_var.setncatts(
        {
            "standard_name": "forecast_reference_time",
            "long_name": "forecast initial (analysis) time X0",
            "units": ref_units,
            "calendar": ref_calendar,
        }
    )
    ref_var[...] = nc.date2num(init_time, ref_units, ref_calendar)

    lead_var = dst.createVariable("lead_time", "i4", ())
    lead_var.setncatts(
        {
            "standard_name": "forecast_period",
            "long_name": "lead time since forecast_reference_time",
            "units": "hours",
        }
    )
    lead_var[...] = int(lead_hours)

    dst.setncatts(
        {
            "forecast_reference_time": f"{init_time:%Y-%m-%dT%H:%M:%SZ}",
            "lead_time_hours": int(lead_hours),
        }
    )


def save_forecast_netcdf(
    output_filepath,
    pred_tensor,
    edge_index,
    template_filepath,
    init_time: datetime,
    lead_hours: int,
):
    """
    Clones global attributes, dimensions, coordinates, and topological variables
    directly from template_filepath (the X0 file), writes model forecast fields in
    natural log space, and sets the time metadata for X0 + lead_hours.
    """
    os.makedirs(os.path.dirname(output_filepath) or ".", exist_ok=True)

    # Work on a private copy: on CPU, .numpy() shares memory with the tensor and
    # the smoothing below must never leak into the state fed to the next step.
    pred_data = pred_tensor.detach().squeeze(0).cpu().numpy().copy()  # [7, L, N]

    # 1. Pentagon 1-hop ring smoothing directly on natural log predictions
    num_nodes = pred_data.shape[-1]
    pred_data[0] = remove_pentagon_artifacts(
        pred_data[0], edge_index, num_nodes=num_nodes
    )  # ln(T)
    pred_data[6] = remove_pentagon_artifacts(
        pred_data[6], edge_index, num_nodes=num_nodes
    )  # ln(P_Pa)

    with (
        nc.Dataset(template_filepath, "r") as src,
        nc.Dataset(output_filepath, "w", format="NETCDF4") as dst,
    ):
        # Clone Global Attributes
        dst.setncatts({k: src.getncattr(k) for k in src.ncattrs()})

        # Clone Dimensions
        for name, dimension in src.dimensions.items():
            dst.createDimension(
                name, (len(dimension) if not dimension.isunlimited() else None)
            )

        # Copy non-dynamic variables (coordinates, mesh topology, terrain, elevation)
        dynamic_fcst_keys = [
            "ln_t_icosahedral",
            "ln_p_icosahedral",
            "ln_rho_icosahedral",
            "u_icosahedral",
            "v_icosahedral",
            "w_icosahedral",
            "q_icosahedral",
        ]

        for var_name, var in src.variables.items():
            if var_name not in dynamic_fcst_keys and var_name not in TIME_METADATA_VARS:
                out_var = dst.createVariable(var_name, var.datatype, var.dimensions)
                out_var.setncatts({k: var.getncattr(k) for k in var.ncattrs()})
                out_var[:] = var[:]

        # Time metadata (cfgrib/CF): time = X0, step = lead, valid_time = X0 + lead
        write_time_metadata(src, dst, init_time, lead_hours)

        # Populate forecast dynamic fields with exact truth variable names and attributes
        field_payload = {
            "ln_t_icosahedral": pred_data[0],  # ln(T) in Kelvin
            "u_icosahedral": pred_data[1],  # u wind
            "v_icosahedral": pred_data[2],  # v wind
            "w_icosahedral": pred_data[3],  # w velocity
            "q_icosahedral": pred_data[4],  # specific humidity
            "ln_rho_icosahedral": pred_data[5],  # ln(rho) in kg/m3
            "ln_p_icosahedral": pred_data[6],  # ln(P) in Pa
        }

        for var_name, data_arr in field_payload.items():
            if var_name in src.variables:
                template_var = src.variables[var_name]
                out_var = dst.createVariable(
                    var_name, template_var.datatype, template_var.dimensions
                )
                out_var.setncatts(
                    {k: template_var.getncattr(k) for k in template_var.ncattrs()}
                )
            else:
                out_var = dst.createVariable(var_name, "f4", ("level", "node"))

            out_var[:] = data_arr

    print(f"[FORECAST] Exported full forecast step to: '{output_filepath}'")


def validate_output_template(template: str):
    """Return an error message if ``template`` is not a valid output template.

    The only replacement field allowed is ``lead`` (a format spec such as
    ``{lead:03d}`` is fine), and it must appear at least once; otherwise every
    rollout step would overwrite the same file or ``str.format`` would fail.
    """
    usage = "e.g. 'output/20260101/t12z/fcst.0p25.f{lead:03d}.nc'"
    try:
        fields = [
            (name, conv, spec)
            for _, name, spec, conv in string.Formatter().parse(template)
            if name is not None
        ]
    except ValueError as exc:
        return f"--output_template '{template}' is malformed ({exc}); {usage}"
    bad = [name for name, conv, _ in fields if name != "lead" or conv is not None]
    if bad:
        return (
            f"--output_template '{template}' has unsupported field(s) {bad}; "
            f"only '{{lead}}' (optionally with a format spec) is allowed; {usage}"
        )
    if not fields:
        return (
            f"--output_template '{template}' must contain a '{{lead}}' placeholder "
            f"so each rollout step writes its own file; {usage}"
        )
    try:
        template.format(lead=6)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return f"--output_template '{template}' has an invalid format spec ({exc})"
    return None


def _parse_init_time(value: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y%m%d%H")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --init_time '{value}', expected YYYYMMDDHH"
        ) from exc


def run_forecast():
    parser = argparse.ArgumentParser(
        description="AIDA GNN Autoregressive Forecast Runner"
    )
    parser.add_argument(
        "-e",
        "--edge_index",
        type=str,
        required=True,
        help="Path to graph edge_index .pt file",
    )
    parser.add_argument(
        "-k",
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint .pt file",
    )
    parser.add_argument(
        "-s",
        "--steps",
        type=int,
        default=20,
        help="Number of 6-hour forecast rollout steps",
    )
    parser.add_argument(
        "-m",
        "--m06h_file",
        type=str,
        required=True,
        help="Path to -6h initial logstate NetCDF file",
    )
    parser.add_argument(
        "-z",
        "--zero_file",
        type=str,
        required=True,
        help="Path to 0h initial logstate NetCDF file",
    )
    parser.add_argument(
        "-o",
        "--output_template",
        type=str,
        required=True,
        help=(
            "Output template; {lead} is the lead time in hours since X0, "
            "e.g. output/20260101/t12z/fcst.0p25.f{lead:03d}.nc. Each file has "
            "time = X0, step = lead and valid_time = X0 + lead."
        ),
    )
    parser.add_argument(
        "--init_time",
        type=_parse_init_time,
        default=None,
        help=(
            "X0 (forecast initial time) as YYYYMMDDHH, UTC. Required only if the "
            "-z file has no usable time variable; must match it otherwise."
        ),
    )

    args = parser.parse_args()
    template_error = validate_output_template(args.output_template)
    if template_error:
        parser.error(template_error)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FORECAST] Operating on compute device: {device}")

    # 1. Load Topology Edge Index
    edge_data = torch.load(args.edge_index, map_location=device, weights_only=True)
    if isinstance(edge_data, dict):
        edge_index = edge_data["edge_index"].to(device)
        edge_index_vert = edge_data.get("edge_index_vert", None)
        if edge_index_vert is not None:
            edge_index_vert = edge_index_vert.to(device)
    else:
        edge_index = edge_data.to(device)
        edge_index_vert = None

    # 2. Build and Load GNN Model from the checkpoint's training config
    print(f"[FORECAST] Loading Model Checkpoint: '{args.checkpoint}'...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model, model_kwargs = build_model_from_checkpoint(checkpoint, device)
    num_levels = model_kwargs["num_levels"]
    out_vars = model_kwargs["out_vars"]
    use_cos_sza = model_kwargs["num_static_feats"] > NUM_BASE_STATIC_FEATS

    # 3. Forecast reference time X0 (never defaults to the 1970 epoch)
    init_time = resolve_init_time(args.zero_file, args.m06h_file, args.init_time)
    print(f"[FORECAST] Forecast reference time X0: {init_time:%Y-%m-%d %H:%M} UTC")

    # 4. Load Initial States X(X0 - 6h) and X(X0)
    print(f"[FORECAST] Ingesting -6h state: '{args.m06h_file}'")
    print(f"[FORECAST] Ingesting  0h state: '{args.zero_file}'")

    x_m6h, _ = load_logstate_file(args.m06h_file)
    x_0h, static_inputs = load_logstate_file(args.zero_file)
    if x_0h.shape != x_m6h.shape:
        raise ValueError(
            f"[ERROR] Initial states differ in shape: {tuple(x_m6h.shape)} vs "
            f"{tuple(x_0h.shape)}"
        )
    num_nodes = x_0h.shape[-1]
    # Pentagon handling is index-based (nodes 0-11); make sure the mesh agrees
    validate_pentagon_latitudes(static_inputs["latitudes"])
    if x_0h.shape[1] != out_vars or x_0h.shape[2] != num_levels:
        raise ValueError(
            f"[ERROR] Initial state shape {tuple(x_0h.shape)} does not match the "
            f"model (vars={out_vars}, levels={num_levels})."
        )

    x_m6h = x_m6h.to(device)
    x_0h = x_0h.to(device)

    # Vertical edges: same 3D message-passing path as training
    if edge_index_vert is None:
        print(
            f"[GRAPH] Edge file has no 'edge_index_vert'; generating vertical edges "
            f"for {num_nodes} nodes x {num_levels} levels (as in training)."
        )
        edge_index_vert = generate_vertical_edge_index(
            num_nodes=num_nodes, num_levels=num_levels
        ).to(device)

    def static_topo_at(valid_time: datetime) -> torch.Tensor:
        """Static features exactly as in training; cos(SZA) uses ``valid_time``,
        the time of the most recent state in the model input."""
        feats = build_static_features(
            static_inputs["h_terrain"],
            static_inputs["land_sea_mask"],
            static_inputs["latitudes"],
            static_inputs["longitudes"],
            timestamp_unix=_unix_seconds(valid_time) if use_cos_sza else None,
        )
        return torch.from_numpy(feats).float().to(device)

    static_topo = static_topo_at(init_time)

    # Combine into the 2*out_vars-channel initial condition [X(X0-6h), X(X0)]
    curr_input = torch.cat([x_m6h, x_0h], dim=1)

    # 5. Autoregressive Rollout Loop
    print(
        f"[FORECAST] Starting {args.steps}-step ({args.steps * STEP_HOURS} hours) "
        "Autoregressive Rollout..."
    )

    with torch.no_grad():
        for step in range(1, args.steps + 1):
            lead_hours = step * STEP_HOURS
            output_filepath = args.output_template.format(lead=lead_hours)
            if use_cos_sza and step > 1:
                static_topo = static_topo_at(
                    init_time + timedelta(hours=lead_hours - STEP_HOURS)
                )

            # Predict next step log-state [1, out_vars, Levels, Nodes]
            pred_next = model(
                curr_input,
                edge_index,
                edge_index_vert=edge_index_vert,
                static_topo=static_topo,
            )

            # Save NetCDF prediction cloned from zero_file, valid at X0 + lead
            save_forecast_netcdf(
                output_filepath,
                pred_next,
                edge_index,
                template_filepath=args.zero_file,
                init_time=init_time,
                lead_hours=lead_hours,
            )

            # Shift state for next step using the raw (unsmoothed) model output
            curr_input = torch.cat(
                [curr_input[:, out_vars : 2 * out_vars, :, :], pred_next], dim=1
            )

    print(f"[SUCCESS] Completed all {args.steps} rollout steps successfully!")


if __name__ == "__main__":
    run_forecast()
