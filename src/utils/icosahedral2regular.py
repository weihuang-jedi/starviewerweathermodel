#!/usr/bin/env python3
"""
utils/icosahedral2regular.py
----------------------------
Regrid an icosahedral (node-based) AIDA NetCDF file to a regular lat-lon grid in
physical units (T in K, P in Pa, rho in kg m-3; ln_* fields are exponentiated).

Forecast files from run_aida_forecast.py follow the cfgrib/CF convention
time = X0 (forecast reference time), step = lead, valid_time = X0 + lead; these
scalars and forecast_reference_time / lead_time are carried to the output.
"""

import argparse
import os
import sys

import numpy as np
import xarray as xr
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

# Shared name-based unit conversion (utils/physical_units.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physical_units import base_variable_name, to_physical_units

# Physical Gas Constant
R_D = 287.058


# Output name and CF attributes for the thermodynamic state variables.
PHYSICAL_VARIABLES = {
    "t": {
        "long_name": "Absolute Temperature",
        "units": "K",
        "standard_name": "air_temperature",
    },
    "p": {
        "long_name": "Air Pressure",
        "units": "Pa",
        "standard_name": "air_pressure",
    },
    "rho": {
        "long_name": "Air Density",
        "units": "kg m**-3",
        "standard_name": "air_density",
    },
}

# Scalar time metadata (run_aida_forecast.py / cfgrib), carried through when
# stored as data variables rather than coordinates.
SCALAR_METADATA_VARS = (
    "time",
    "step",
    "valid_time",
    "forecast_reference_time",
    "lead_time",
)


def transform_log_variable(var_name: str, da: xr.DataArray):
    """
    Converts state variables to physical space based on the variable NAME:
    ln_t / ln_p / ln_rho are exponentiated to T (K), P (Pa) and rho (kg m-3);
    raw t / p / rho are passed through (pressure in hPa is converted to Pa).
    Returns (output name, data, attributes).
    """
    clean_name = (
        var_name[: -len("_icosahedral")]
        if var_name.endswith("_icosahedral")
        else var_name
    )
    base = base_variable_name(var_name)
    if base not in PHYSICAL_VARIABLES:
        return clean_name, da.values.copy(), da.attrs

    phys_data = to_physical_units(
        var_name, da.values, da.attrs.get("units"), pressure_unit="Pa"
    )
    return base, phys_data, dict(PHYSICAL_VARIABLES[base])


def regrid_dataset(
    input_file: str, output_file: str, grid_file: str = None, resolution: float = 1.0
):
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    print(f"[AIDA REGRID] Opening dataset: {input_file}")
    ds = xr.open_dataset(input_file, decode_timedelta=False)

    num_nodes = ds.sizes.get("node")

    if grid_file:
        if not os.path.exists(grid_file):
            raise FileNotFoundError(f"Specified grid file not found: {grid_file}")
        print(f"[AIDA REGRID] Inspecting grid coordinates from: {grid_file}")
        ds_grid = xr.open_dataset(grid_file)

        lons_raw, lats_raw = None, None
        for lon_key in ["longitude", "lon", "clon"]:
            if lon_key in ds_grid:
                lons_raw = ds_grid[lon_key].values
                break
        for lat_key in ["latitude", "lat", "clat"]:
            if lat_key in ds_grid:
                lats_raw = ds_grid[lat_key].values
                break

        if num_nodes and lons_raw.size != num_nodes:
            print(
                f"[AIDA WARNING] External grid file points ({lons_raw.size}) do not match "
                f"source dataset node count ({num_nodes}). Falling back to input dataset coordinates."
            )
            src_lons = np.squeeze(ds["longitude"].values)
            src_lats = np.squeeze(ds["latitude"].values)
        else:
            src_lons = np.squeeze(lons_raw)
            src_lats = np.squeeze(lats_raw)
    else:
        src_lons = np.squeeze(ds["longitude"].values)
        src_lats = np.squeeze(ds["latitude"].values)

    if np.nanmax(src_lons) <= 2 * np.pi and np.nanmax(src_lats) <= np.pi:
        print("[AIDA REGRID] Converting coordinate units from radians to degrees...")
        src_lons = np.degrees(src_lons)
        src_lats = np.degrees(src_lats)

    src_lons = np.where(src_lons < 0, src_lons + 360, src_lons)

    valid_coord_mask = ~np.isnan(src_lons) & ~np.isnan(src_lats)
    src_lons_clean = src_lons[valid_coord_mask].astype(np.float64)
    src_lats_clean = src_lats[valid_coord_mask].astype(np.float64)
    points = np.vstack((src_lons_clean, src_lats_clean)).T

    print(f"[AIDA REGRID] Loaded {len(points)} valid source coordinate points.")

    grid_lons = np.arange(0.0, 360.0, resolution, dtype=np.float64)
    grid_lats = np.arange(90.0, -90.0 - resolution, -resolution, dtype=np.float64)
    lon_mesh, lat_mesh = np.meshgrid(grid_lons, grid_lats)

    print(
        f"[AIDA REGRID] Grid boundaries: Lats ({grid_lats[0]} -> {grid_lats[-1]}), "
        f"Lons ({grid_lons[0]} -> {grid_lons[-1]})"
    )

    print("[AIDA REGRID] Building spatial triangulation interpolators...")
    dummy_values = np.zeros(len(points), dtype=np.float64)
    linear_interp = LinearNDInterpolator(points, dummy_values)
    nearest_interp = NearestNDInterpolator(points, dummy_values)

    node_vars = [v for v in ds.data_vars if "node" in ds[v].dims]
    print(
        f"[AIDA REGRID] Variables targeted for physical conversion & regridding:\n -> {node_vars}\n"
    )

    regrid_dict = {}
    used_dims = set()

    for raw_var_name in node_vars:
        da = ds[raw_var_name]

        out_var_name, phys_array_data, updated_attrs = transform_log_variable(
            raw_var_name, da
        )
        print(
            f"Processing: {raw_var_name} -> Converting to Physical Field: [{out_var_name}]"
        )

        # Interpolate every horizontal slice; all non-node dimensions (e.g.
        # time, level or height) are kept with their source names.
        lead_dims = tuple(d for d in da.dims if d != "node")
        node_axis = da.dims.index("node")
        arr = np.moveaxis(np.asarray(phys_array_data), node_axis, -1)
        lead_shape = arr.shape[:-1]

        def interpolate_layer(layer_raw):
            layer_flat = (
                np.squeeze(layer_raw).flatten()[valid_coord_mask].astype(np.float64)
            )

            linear_interp.values = layer_flat.reshape(-1, 1)
            grid_data = linear_interp(lon_mesh, lat_mesh)

            if np.isnan(grid_data).any():
                nearest_interp.values = layer_flat.reshape(-1, 1)
                nearest_evaluated = nearest_interp(lon_mesh, lat_mesh)

                grid_flat = grid_data.ravel()
                nan_mask_flat = np.isnan(grid_flat)
                nearest_flat = nearest_evaluated.ravel()

                grid_flat[nan_mask_flat] = nearest_flat[nan_mask_flat]
                grid_data = grid_flat.reshape(lon_mesh.shape)

            return grid_data.astype(np.float32)

        layers = arr.reshape(-1, arr.shape[-1])
        regrid_array = np.stack([interpolate_layer(layer) for layer in layers], axis=0)
        regrid_array = regrid_array.reshape(lead_shape + lon_mesh.shape)
        dims = lead_dims + ("lat", "lon")
        used_dims.update(lead_dims)

        regrid_dict[out_var_name] = xr.DataArray(
            data=regrid_array, dims=dims, attrs=updated_attrs
        )

    coords = {
        "lon": (
            "lon",
            grid_lons.astype(np.float32),
            {"units": "degrees_east", "standard_name": "longitude"},
        ),
        "lat": (
            "lat",
            grid_lats.astype(np.float32),
            {
                "units": "degrees_north",
                "standard_name": "latitude",
                "stored_direction": "decreasing",
            },
        ),
    }

    # Keep source coordinates that live on the retained dimensions (level/height,
    # eta, target_level, time, ...) and scalar coordinates such as a scalar time.
    for name, coord in ds.coords.items():
        if name in ("lon", "lat") or "node" in coord.dims:
            continue
        if set(coord.dims) <= used_dims:
            coords[name] = xr.Variable(coord.dims, coord.values, attrs=coord.attrs)

    for name in SCALAR_METADATA_VARS:
        if name in ds.data_vars and ds[name].ndim == 0:
            regrid_dict[name] = ds[name].variable.copy()

    output_ds = xr.Dataset(data_vars=regrid_dict, coords=coords, attrs=ds.attrs)
    output_ds.attrs["aida_regrid_status"] = "REGULAR_LATLON_PHYSICAL_UNITS"

    print(
        f"\n[AIDA SUCCESS] Saving structured regular lat-lon NetCDF to: {output_file}"
    )
    output_ds.to_netcdf(output_file, format="NETCDF4")


def main():
    parser = argparse.ArgumentParser(
        description="Regrid unstructured icosahedral log-state NetCDF to regular physical lat-lon."
    )
    parser.add_argument(
        "-i", "--input", required=True, help="Input unstructured NetCDF file"
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output regular lat-lon NetCDF destination",
    )
    parser.add_argument(
        "-g",
        "--grid",
        required=False,
        help="Path to external grid NetCDF file containing longitude/latitude",
    )
    parser.add_argument(
        "-r",
        "--res",
        type=float,
        default=1.0,
        help="Grid resolution in degrees (default: 1.0)",
    )

    args = parser.parse_args()
    regrid_dataset(args.input, args.output, args.grid, args.res)


if __name__ == "__main__":
    main()
