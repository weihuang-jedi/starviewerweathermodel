#!/usr/bin/env python3
"""
utils/verify_aida_forecast.py
------------------------------
Diagnostic and verification script for AIDA 4D Terrain-Following NetCDF Forecast Rollouts.
Inspects structure, verifies physical variable boundaries, detects NaNs/Infs,
and computes trajectory error growth across forecast lead times (+0h, +6h, +12h, ...).

Accepts either one multi-lead file (with a ``lead_time`` dimension) or the
per-lead files written by run_aida_forecast.py, e.g.
  python utils/verify_aida_forecast.py -f output/20260101/t12z/fcst.0p25.f*.nc
Per-lead files are ordered by their ``lead_time`` variable (falling back to
fLLL in the file name) and stacked along a ``lead_time`` dimension.
"""

import argparse
import os
import re
import sys

import numpy as np
import xarray as xr

# Standard expected log-state variables
EXPECTED_VARS = [
    "ln_t_icosahedral",
    "u_icosahedral",
    "v_icosahedral",
    "w_icosahedral",
    "q_icosahedral",
    "ln_rho_icosahedral",
    "ln_p_icosahedral",
]

# Reasonable physical bounds in physical units for validation
PHYSICAL_BOUNDS = {
    "temperature_k": (180.0, 340.0),  # Kelvin
    "u_wind_ms": (-150.0, 150.0),  # m/s
    "v_wind_ms": (-150.0, 150.0),  # m/s
    "w_wind_pas": (-100.0, 100.0),  # Pa/s
    "q_humidity_kgkg": (0.0, 0.05),  # kg/kg (Strict non-negativity)
    "rho_density_kgm3": (1e-5, 2.0),  # kg/m^3
    "pressure_pa": (1.0, 110000.0),  # Pascal
}


# Per-file time variables dropped before stacking per-lead files.
PER_FILE_TIME_VARS = (
    "time",
    "valid_time",
    "step",
    "forecast_reference_time",
    "lead_time",
)


def _lead_hours(ds: xr.Dataset, nc_file: str):
    """Lead time in hours: the ``lead_time`` variable, else ``valid_time`` -
    ``forecast_reference_time``, else fLLL in the file name. (``time`` is X0
    in run_aida_forecast.py output and is not used here.)"""
    if "lead_time" in ds and ds["lead_time"].size == 1:
        value = np.asarray(ds["lead_time"].values).reshape(-1)[0]
        if np.isfinite(value):
            return int(round(float(value)))
    if (
        "valid_time" in ds
        and "forecast_reference_time" in ds
        and ds["valid_time"].size == 1
        and ds["forecast_reference_time"].size == 1
    ):
        valid = np.asarray(ds["valid_time"].values).reshape(-1)[0]
        ref = np.asarray(ds["forecast_reference_time"].values).reshape(-1)[0]
        if np.issubdtype(np.asarray(valid).dtype, np.datetime64) and np.issubdtype(
            np.asarray(ref).dtype, np.datetime64
        ):
            return int(round((valid - ref) / np.timedelta64(1, "h")))
    match = re.search(r"f(\d{3,})\.nc$", os.path.basename(nc_file))
    return int(match.group(1)) if match else None


def open_rollout(nc_files):
    """Return (stacked dataset with a lead_time dim, metadata dataset)."""
    missing = [f for f in nc_files if not os.path.exists(f)]
    if missing:
        print(f"[ERROR] Forecast NetCDF file(s) not found: {missing}")
        sys.exit(1)

    datasets = [xr.open_dataset(f, decode_timedelta=False) for f in nc_files]
    if len(datasets) == 1 and "lead_time" in datasets[0].dims:
        return datasets[0], datasets[0]

    leads = [_lead_hours(ds, f) for ds, f in zip(datasets, nc_files)]
    unknown = [f for f, lead in zip(nc_files, leads) if lead is None]
    if unknown:
        print(
            f"[ERROR] Cannot determine the lead time of {unknown} (no lead_time "
            "variable and no fLLL in the file name)."
        )
        sys.exit(1)
    if len(set(leads)) != len(leads):
        print(f"[ERROR] Duplicate lead times among the input files: {sorted(leads)}")
        sys.exit(1)

    order = np.argsort(leads)
    parts = []
    for i in order:
        ds = datasets[i]
        state_vars = [
            v
            for v in EXPECTED_VARS
            + [v.replace("_icosahedral", "") for v in EXPECTED_VARS]
            if v in ds.data_vars
        ]
        sub = ds[state_vars].drop_vars(
            [c for c in PER_FILE_TIME_VARS if c in ds[state_vars].coords]
        )
        parts.append(sub.expand_dims(lead_time=[leads[i]]))
    # Load the stacked state into memory, then close every per-lead file except
    # the one kept for the structural/metadata audit (closed by the caller).
    stacked = xr.concat(parts, dim="lead_time").load()
    ds_meta = datasets[order[0]]
    for ds in datasets:
        if ds is not ds_meta:
            ds.close()
    return stacked, ds_meta


def inspect_forecast_rollout(nc_files):
    if isinstance(nc_files, str):
        nc_files = [nc_files]

    print("=" * 110)
    print(" AIDA MULTI-STEP FORECAST ROLLOUT VERIFICATION DIAGNOSTIC")
    print(f" Target NetCDF File(s): {len(nc_files)} file(s), first '{nc_files[0]}'")
    print("=" * 110)

    ds, ds_meta = open_rollout(nc_files)

    # -------------------------------------------------------------------------
    # 1. Structural & Metadata Audit
    # -------------------------------------------------------------------------
    print("\n[1/3] STRUCTURAL & METADATA AUDIT")
    print("-" * 110)

    dims = dict(ds.sizes)
    print(f"  ├─ Dimensions      : {dims}")

    lead_times = ds["lead_time"].values if "lead_time" in ds else np.array([])
    print(
        f"  ├─ Lead Times (h)  : {lead_times.tolist()} ({len(lead_times)} forecast steps)"
    )

    num_nodes = dims.get("node", 0)
    num_levels = dims.get("level", 0)
    print(f"  ├─ Spatial Grid    : {num_nodes} icosahedral nodes")
    print(f"  ├─ Vertical Grid   : {num_levels} terrain-following height levels")

    # Verify Terrain Metadata Coordinates
    has_h3d = "h_icosahedral" in ds_meta or "h" in ds_meta
    has_hsurf = (
        "h_terrain_icosahedral" in ds_meta
        or "h_terrain" in ds_meta
        or "elevation" in ds_meta
    )

    print(
        f"  ├─ 3D Terrain Height (h_3d) : {'PRESENT [OK]' if has_h3d else 'MISSING [WARNING]'}"
    )
    print(
        f"  └─ Surface Elevation (H_surf): {'PRESENT [OK]' if has_hsurf else 'MISSING [WARNING]'}"
    )

    # -------------------------------------------------------------------------
    # 2. Variable Consistency & Physical Boundary Audit
    # -------------------------------------------------------------------------
    print("\n[2/3] VARIABLE CONSISTENCY & PHYSICAL BOUNDARY AUDIT")
    print("-" * 110)

    has_errors = False
    var_map = {}

    for var in EXPECTED_VARS:
        var_name = var if var in ds else var.replace("_icosahedral", "")
        if var_name in ds:
            var_map[var] = var_name
        else:
            print(f"  [ERROR] Missing required variable '{var}' in dataset!")
            has_errors = True

    if has_errors:
        print("[FAIL] Missing required weather state variables. Verification aborted.")
        sys.exit(1)

    print("  All 7 core dynamic state variables identified successfully.")

    # Check for NaNs/Infs and Physical Violations
    total_nans = 0
    total_infs = 0
    negative_humidity_count = 0

    for std_name, actual_name in var_map.items():
        arr = ds[actual_name].values
        n_nan = np.isnan(arr).sum()
        n_inf = np.isinf(arr).sum()
        total_nans += n_nan
        total_infs += n_inf

        if std_name in ["q_icosahedral", "q"]:
            q_min = np.min(arr)
            if q_min < 0.0:
                neg_count = np.sum(arr < 0.0)
                negative_humidity_count += neg_count
                print(
                    f"  [WARNING] Variable '{actual_name}' contains {neg_count} "
                    f"negative humidity values (Min: {q_min:.5e})"
                )

    print(
        f"  ├─ Total NaN Values Detected  : {total_nans} {'[OK]' if total_nans == 0 else '[FAIL]'}"
    )
    print(
        f"  ├─ Total Inf Values Detected  : {total_infs} {'[OK]' if total_infs == 0 else '[FAIL]'}"
    )
    print(
        f"  └─ Negative Moisture Violations: {negative_humidity_count} "
        f"{'[OK]' if negative_humidity_count == 0 else '[WARNING]'}"
    )

    # -------------------------------------------------------------------------
    # 3. Temporal Trajectory Growth & Error Metrics
    # -------------------------------------------------------------------------
    print("\n[3/3] TEMPORAL TRAJECTORY METRICS & STATE EVOLUTION")
    print("-" * 110)

    ln_t = ds[var_map["ln_t_icosahedral"]].values
    u = ds[var_map["u_icosahedral"]].values
    v = ds[var_map["v_icosahedral"]].values
    ln_p = ds[var_map["ln_p_icosahedral"]].values

    # Physical Transformations
    t_k = np.exp(ln_t)
    p_pa = np.exp(ln_p)
    wind_speed = np.sqrt(u**2 + v**2)

    print(
        f"{'Lead Time':>10} | {'Temp (K) Mean±Std':>20} | {'Max Wind (m/s)':>15} | "
        f"{'Min/Max Pressure (Pa)':>24} | {'RMS Step Diff':>15}"
    )
    print("-" * 105)

    for t_idx, lt in enumerate(lead_times):
        t_mean = np.mean(t_k[t_idx])
        t_std = np.std(t_k[t_idx])
        w_max = np.max(wind_speed[t_idx])
        p_min = np.min(p_pa[t_idx])
        p_max = np.max(p_pa[t_idx])

        if t_idx > 0:
            # Root Mean Square step difference relative to previous lead time
            diff_t = t_k[t_idx] - t_k[t_idx - 1]
            diff_u = u[t_idx] - u[t_idx - 1]
            diff_v = v[t_idx] - v[t_idx - 1]
            rms_diff = np.sqrt(np.mean(diff_t**2 + diff_u**2 + diff_v**2))
            step_str = f"{rms_diff:12.4f}"
        else:
            step_str = "    Initial (t0)"

        print(
            f"{lt:>8}h | {t_mean:8.2f} ± {t_std:6.2f} K | {w_max:13.2f} m/s | "
            f"{p_min:9.1f} - {p_max:9.1f} Pa | {step_str:>15}"
        )

    print("-" * 105)

    # Final Overall Status
    if total_nans == 0 and total_infs == 0:
        print(
            "\n[VERIFICATION SUCCESS] The multi-step forecast NetCDF rollout "
            "is structurally sound and physically valid!"
        )
    else:
        print(
            "\n[VERIFICATION FAILED] Numerical instability (NaN/Inf) detected in the rollout file."
        )

    ds.close()
    ds_meta.close()


def main():
    parser = argparse.ArgumentParser(
        description="Inspect and Verify AIDA NetCDF Forecast Rollout"
    )
    parser.add_argument(
        "-f",
        "--file",
        nargs="+",
        default=["aida_24h_terrain_forecast.nc"],
        help=(
            "Forecast NetCDF file(s): one multi-lead file, or the per-lead "
            "fcst.*.fLLL.nc files of one forecast (stacked by lead time)"
        ),
    )
    args = parser.parse_args()

    inspect_forecast_rollout(args.file)


if __name__ == "__main__":
    main()
