"""
02_build_monthly_series.py — Region Cropping & Monthly Aggregation
===================================================================
Corresponds to Section 5.3—5.4 in the paper.

Steps (per region):
  1. Convert longitude from -180~180 to 0~360 if needed
  2. Crop data to region bounding box
  3. Rename variables via mapping table
  4. Compute spatial mean over lat/lon (vectorized, all time steps at once)
  5. Output monthly-scale region-average CSV files

Performance note: spatial means are computed via xarray's vectorized
.mean(dim=["lat","lon"]) which is O(ntime*nlat*nlon) in C/Fortran,
not a Python loop over time steps.
"""

import os
import time
import numpy as np
import pandas as pd
import xarray as xr
from config import NETCDF_PATH, VARIABLE_MAP, REGIONS, OUTPUT_DIR, OUTPUT_PATHS


def convert_longitude(ds: xr.Dataset) -> xr.Dataset:
    """Convert longitude from (-180, 180) to (0, 360) if needed."""
    lon = ds["lon"].values
    if lon.min() < 0:
        ds = ds.assign_coords(lon=((ds["lon"] + 360) % 360))
        ds = ds.sortby("lon")
    return ds


def crop_region(ds: xr.Dataset, region_cfg: dict) -> xr.Dataset:
    """Crop dataset to region bounding box."""
    lat_min, lat_max = region_cfg["lat_range"]
    lon_min, lon_max = region_cfg["lon_range"]

    # Latitude: ascending in this dataset (-89.5 to 89.5)
    ds = ds.sel(lat=slice(lat_min, lat_max))
    # Longitude (0-360 after conversion)
    ds = ds.sel(lon=slice(lon_min, lon_max))
    return ds


def resolve_variables(ds: xr.Dataset) -> dict:
    """Find the first matching variable name for each standard name."""
    resolved = {}
    for std_name, candidates in VARIABLE_MAP.items():
        for cand in candidates:
            if cand in ds.variables or cand in ds.data_vars:
                resolved[std_name] = cand
                break
    return resolved


def build_monthly_series(ds_region: xr.Dataset, var_map: dict) -> pd.DataFrame:
    """
    Compute spatial mean (over lat/lon) for ALL time steps at once.
    Returns a DataFrame with datetime index and standard variable columns.

    Uses xarray's vectorized .mean() which is much faster than per-time-step loops.
    """
    data = {}
    valid_cells = None  # track number of valid (non-NaN) cells per time step

    for std_name, raw_name in var_map.items():
        da = ds_region[raw_name]
        # Compute spatial mean over lat and lon (skipping NaN automatically)
        spatial_mean = da.mean(dim=["lat", "lon"], skipna=True)
        data[std_name] = spatial_mean.values

        # Track valid cell counts from first variable
        if valid_cells is None:
            valid_cells = da.notnull().sum(dim=["lat", "lon"]).values

    # Build DataFrame
    df = pd.DataFrame(data)

    # Convert time to datetime
    try:
        time_vals = pd.to_datetime(ds_region["time"].values)
    except Exception:
        time_vals = ds_region["time"].values

    df["time"] = time_vals
    df = df.set_index("time").sort_index()

    # Attach valid-cell-count metadata for diagnostics
    if valid_cells is not None:
        df.attrs["valid_cells_mean"] = float(np.nanmean(valid_cells))
        df.attrs["valid_cells_min"] = float(np.nanmin(valid_cells))

    return df


def interpolate_missing(df: pd.DataFrame, max_consecutive: int = 3) -> pd.DataFrame:
    """
    Linear interpolation for small gaps.
    Only fills gaps <= max_consecutive consecutive NaNs.
    For monthly ocean data, this handles occasional missing months
    without over-interpolating seasonal gaps.
    """
    for col in df.columns:
        if df[col].isna().sum() == 0:
            continue
        df[col] = df[col].interpolate(method="linear", limit=max_consecutive)
    return df


def main(var_map: dict = None):
    print("=" * 72)
    print("02_build_monthly_series.py — Region Cropping & Monthly Aggregation")
    print("=" * 72)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --------------------------------------------------------
    # Open data
    # --------------------------------------------------------
    try:
        t0 = time.time()
        ds = xr.open_dataset(NETCDF_PATH, decode_times=True)
        print(f"  [OK] Opened: {NETCDF_PATH}  ({time.time()-t0:.1f}s)")
        print(f"  Dimensions: time={ds.dims['time']}, lat={ds.dims['lat']}, lon={ds.dims['lon']}")
    except FileNotFoundError:
        print(f"\n  [SKIP] File not found: {NETCDF_PATH}")
        print("  Run with --synthetic or place data in expected path.\n")
        return {"status": "no_data", "monthly_files": {}}

    # Convert longitude to 0-360
    t0 = time.time()
    ds = convert_longitude(ds)
    print(f"  [OK] Longitude converted to 0-360 ({time.time()-t0:.1f}s)")

    # Resolve variables
    if var_map is None:
        var_map = resolve_variables(ds)
    print(f"  Variable map: {var_map}")

    # Verify all variables resolved
    for std_name in ["pH", "fCO2", "DIC", "TA", "Omega_arag"]:
        if std_name not in var_map:
            print(f"  [WARN] '{std_name}' not resolved — will be NaN")

    # --------------------------------------------------------
    # Process each region
    # --------------------------------------------------------
    monthly_files = {}

    for region_id, region_cfg in REGIONS.items():
        print(f"\n--- Processing: {region_cfg['name']} ({region_id}) ---")
        t_region = time.time()

        ds_region = crop_region(ds, region_cfg)
        n_lat = ds_region.dims.get("lat", 0)
        n_lon = ds_region.dims.get("lon", 0)
        total_cells = n_lat * n_lon
        print(f"  Cropped grid: {n_lat} lat × {n_lon} lon = {total_cells} cells")

        if n_lat == 0 or n_lon == 0:
            print(f"  [WARN] Region {region_id} is empty after cropping! Check lon format.")
            continue

        # Compute spatial means (vectorized)
        t_mean = time.time()
        df = build_monthly_series(ds_region, var_map)
        print(f"  Spatial mean computed ({time.time()-t_mean:.1f}s)")

        if hasattr(df, 'attrs'):
            print(f"  Valid cells: mean={df.attrs.get('valid_cells_mean', '?'):.0f}, "
                  f"min={df.attrs.get('valid_cells_min', '?'):.0f}  "
                  f"(of {total_cells})")

        # Missing stats
        for col in df.columns:
            miss = df[col].isna().mean()
            if miss > 0.01:
                print(f"    {col}: {miss:.1%} missing (before interpolation)")

        # Interpolate small gaps
        df = interpolate_missing(df)

        # Print summary
        print(f"  Time range: {df.index[0]} → {df.index[-1]}  ({len(df)} months)")
        for col in df.columns:
            vals = df[col].dropna()
            if len(vals) > 0:
                print(f"    {col}: mean={vals.mean():.3f}, std={vals.std():.3f}, "
                      f"min={vals.min():.3f}, max={vals.max():.3f}")

        # Save
        fname = OUTPUT_PATHS["monthly_csv_template"].format(region=region_id.lower())
        fpath = os.path.join(OUTPUT_DIR, fname)
        df.to_csv(fpath, float_format="%.6f")
        print(f"  Saved: {fpath}  ({time.time()-t_region:.1f}s total)")

        monthly_files[region_id] = fpath

    ds.close()
    print(f"\n  [DONE] Processed {len(monthly_files)} regions")
    return {"status": "ok", "monthly_files": monthly_files}


if __name__ == "__main__":
    main()
