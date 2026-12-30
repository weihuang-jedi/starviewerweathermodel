#!/usr/bin/env python3
"""
pack_icosahedral_zarr.py
------------------------
Memory-optimized, incremental streaming packer to convert large M6 unstructured
icosahedral weather NetCDF files into a consolidated Zarr dataset without OOM errors.
"""

import argparse
import glob
import os
import shutil
import warnings

import xarray as xr
from numcodecs import Blosc

# Silence library notifications
warnings.filterwarnings("ignore")


def _check_safe_to_delete(path: str) -> None:
    """Raise unless ``path`` is a directory that is safe to ``rmtree``.

    Applies even with --overwrite: refuses a regular file, the filesystem root,
    the home directory, the current directory and the repository root, or any
    directory that contains one of them.
    """
    path = os.path.normpath(path)
    if not os.path.isdir(path) or os.path.islink(path):
        raise FileExistsError(
            f"[ERROR] Output path '{path}' exists but is not a real directory (it is a file or symlink; Zarr "
            "stores are directories); remove it manually or choose another -o."
        )
    target = os.path.realpath(path)
    repo_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    protected = {
        "filesystem root": os.path.realpath(os.sep),
        "home directory": os.path.realpath(os.path.expanduser("~")),
        "current directory": os.path.realpath(os.getcwd()),
        "repository root": repo_root,
    }
    for label, prot in protected.items():
        if prot == target or prot.startswith(target.rstrip(os.sep) + os.sep):
            raise PermissionError(
                f"[ERROR] Refusing to delete '{path}': it is (or contains) the "
                f"{label} '{prot}'."
            )


class MemorySafeIcosahedralPacker:
    """
    Sequentially streams multi-file icosahedral NetCDF datasets into Zarr to prevent RAM exhaustion.
    """

    def __init__(
        self, file_pattern: str, output_zarr_path: str, time_chunk_size: int = 1
    ):
        self.file_pattern = file_pattern
        self.output_zarr_path = output_zarr_path
        self.time_chunk_size = time_chunk_size

    def execute_conversion(
        self, compression_level: int = 3, overwrite: bool = False
    ) -> None:
        matched_files = sorted(glob.glob(self.file_pattern))
        if not matched_files:
            raise FileNotFoundError(
                f"[ERROR] No files matched the pattern: '{self.file_pattern}'"
            )

        print(f"[STAGE 1] Found {len(matched_files)} matching NetCDF files.")
        print(
            f"[STAGE 2] Target Zarr Store: '{self.output_zarr_path}' (Time Chunk Size = {self.time_chunk_size})"
        )

        # Clean destination directory if present. Only delete paths that are
        # clearly Zarr stores (``*.zarr``) unless --overwrite was given, so a
        # mistyped -o can never wipe an unrelated directory.
        # Strip trailing separators first: on POSIX, islink("link.zarr/") is
        # False and rmtree("link.zarr/") follows the link, deleting its target.
        self.output_zarr_path = os.path.normpath(self.output_zarr_path)
        if os.path.exists(self.output_zarr_path):
            _check_safe_to_delete(self.output_zarr_path)
            is_zarr_path = self.output_zarr_path.endswith(".zarr")
            if not (is_zarr_path or overwrite):
                raise FileExistsError(
                    f"[ERROR] Output path '{self.output_zarr_path}' exists and does "
                    "not end with '.zarr'; refusing to delete it. Pass --overwrite "
                    "to replace it anyway."
                )
            print(
                f" -> Removing existing Zarr store at '{self.output_zarr_path}' for clean initialization..."
            )
            shutil.rmtree(self.output_zarr_path)

        compressor = Blosc(
            cname="zstd", clevel=compression_level, shuffle=Blosc.BITSHUFFLE
        )

        # Batch files into small chunks to avoid loading too many files at once
        batch_size = max(1, self.time_chunk_size)
        total_files = len(matched_files)

        for i in range(0, total_files, batch_size):
            file_batch = matched_files[i : i + batch_size]
            print(
                f" -> Processing batch {i // batch_size + 1}/"
                f"{(total_files + batch_size - 1) // batch_size} "
                f"({len(file_batch)} files)...",
                flush=True,
            )

            # Open current batch lazily
            ds_batch = xr.open_mfdataset(
                file_batch,
                concat_dim="time",
                combine="nested",
                join="outer",
                data_vars="minimal",
                coords="minimal",
                compat="override",
            )

            # Determine vertical dimension
            vert_dim = (
                "level"
                if "level" in ds_batch.dims
                else ("height" if "height" in ds_batch.dims else None)
            )

            # Set chunking
            chunk_spec = {"time": len(file_batch)}
            if vert_dim and vert_dim in ds_batch.dims:
                chunk_spec[vert_dim] = -1
            if "node" in ds_batch.dims:
                chunk_spec["node"] = -1
            if "face" in ds_batch.dims:
                chunk_spec["face"] = -1

            ds_batch = ds_batch.chunk(chunk_spec)

            encoding = {var: {"compressor": compressor} for var in ds_batch.data_vars}

            if i == 0:
                # Write initial store metadata and first batch
                ds_batch.to_zarr(
                    self.output_zarr_path,
                    mode="w",
                    encoding=encoding,
                    consolidated=True,
                )
            else:
                # Append subsequent batches along the time dimension
                ds_batch.to_zarr(
                    self.output_zarr_path, append_dim="time", consolidated=True
                )

            ds_batch.close()

        print(
            f"\n[SUCCESS] Successfully compiled {total_files} NetCDF files into "
            f"'{self.output_zarr_path}' without OOM issues!\n"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Memory-Safe Incremental NetCDF to Compressed Zarr Packer for M6 Datasets."
    )
    parser.add_argument(
        "-i",
        "--input",
        default="icosahedral-grid/icosahedral_logstate_m6.202*.nc",
        help="Input shell glob matching NetCDF files",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="icosahedral_logstate.zarr",
        help="Output Zarr target path",
    )
    parser.add_argument(
        "-c",
        "--chunk_size",
        type=int,
        default=4,
        help=(
            "Number of NetCDF files (time steps) read and written per batch; "
            "also the Zarr time-chunk length (default: 4)"
        ),
    )
    parser.add_argument(
        "-l",
        "--compression_level",
        "--level",
        dest="compression_level",
        type=int,
        default=3,
        help="Zstd compression level [1-9] (default: 3)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow deleting an existing output path that does not end with '.zarr'",
    )

    args = parser.parse_args()

    packer = MemorySafeIcosahedralPacker(
        file_pattern=args.input,
        output_zarr_path=args.output,
        time_chunk_size=args.chunk_size,
    )
    packer.execute_conversion(
        compression_level=args.compression_level, overwrite=args.overwrite
    )


if __name__ == "__main__":
    main()
