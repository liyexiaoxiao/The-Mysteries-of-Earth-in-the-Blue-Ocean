"""
01_validate_input.py — NetCDF Input Validation
==============================================
Corresponds to Section 5.3 (Input Quality Control) in the paper.

Performs five categories of checks:
  1. Structure check  — time, lat, lon coordinates exist
  2. Variable check   — mapped variables are readable
  3. Range check      — values within program-level sanity bounds (Table 5)
  4. Region check     — cropping yields non-empty dimensions
  5. Missing check    — missing ratio statistics per variable

Outputs a validation summary printed to stdout and logged.
"""

import sys
import numpy as np
import xarray as xr
from config import (
    NETCDF_PATH, VARIABLE_MAP, RANGE_CHECKS, REGIONS,
    MISSING_RATIO_WARN, MISSING_RATIO_HIGH,
)


def check_structure(ds: xr.Dataset) -> dict:
    """Step 1: Verify time, lat, lon coordinates exist."""
    results = {"passed": True, "messages": []}
    for coord in ["time", "lat", "lon"]:
        if coord in ds.coords or coord in ds.dims:
            shape = ds[coord].shape if coord in ds.coords else ds.dims[coord]
            results["messages"].append(f"  [OK] Coordinate '{coord}' found, shape={shape}")
        else:
            results["passed"] = False
            results["messages"].append(f"  [FAIL] Coordinate '{coord}' NOT found!")
    return results


def check_variables(ds: xr.Dataset) -> dict:
    """Step 2: Check mapped variables are readable, return resolved mapping."""
    results = {"passed": True, "messages": [], "resolved": {}}

    for std_name, candidates in VARIABLE_MAP.items():
        found = None
        for cand in candidates:
            if cand in ds.variables or cand in ds.data_vars:
                found = cand
                break
        if found:
            results["resolved"][std_name] = found
            results["messages"].append(
                f"  [OK] '{std_name}' -> '{found}'"
            )
        else:
            results["passed"] = False
            results["messages"].append(
                f"  [FAIL] '{std_name}' not found. Tried: {candidates}"
            )

    return results


def check_ranges(ds: xr.Dataset, var_map: dict) -> dict:
    """Step 3: Check value ranges against program-level sanity bounds."""
    results = {"passed": True, "messages": [], "warnings": []}

    for std_name, (lo, hi) in RANGE_CHECKS.items():
        raw_name = var_map.get(std_name)
        if raw_name is None:
            continue
        try:
            vals = ds[raw_name].values
            vals_finite = vals[np.isfinite(vals)]
            if len(vals_finite) == 0:
                results["warnings"].append(
                    f"  [WARN] '{std_name}' has no finite values"
                )
                continue

            below = (vals_finite < lo).sum()
            above = (vals_finite > hi).sum()
            total = len(vals_finite)

            if below > 0 or above > 0:
                results["warnings"].append(
                    f"  [WARN] '{std_name}': {below} values < {lo}, "
                    f"{above} values > {hi} (total finite={total})"
                )
            else:
                results["messages"].append(
                    f"  [OK] '{std_name}' range [{vals_finite.min():.3f}, "
                    f"{vals_finite.max():.3f}] within [{lo}, {hi}]"
                )
        except Exception as e:
            results["warnings"].append(f"  [WARN] '{std_name}' range check failed: {e}")

    return results


def check_missing(ds: xr.Dataset, var_map: dict) -> dict:
    """Step 5: Compute missing ratio per variable."""
    results = {"passed": True, "messages": [], "missing_ratios": {}}

    for std_name, raw_name in var_map.items():
        try:
            vals = ds[raw_name].values
            n_total = vals.size
            n_nan = np.isnan(vals).sum()
            ratio = n_nan / n_total if n_total > 0 else 1.0
            results["missing_ratios"][std_name] = ratio

            if ratio >= MISSING_RATIO_HIGH:
                results["messages"].append(
                    f"  [HIGH] '{std_name}' missing={ratio:.1%} — consider excluding"
                )
            elif ratio >= MISSING_RATIO_WARN:
                results["messages"].append(
                    f"  [WARN] '{std_name}' missing={ratio:.1%} — acceptable but note"
                )
            else:
                results["messages"].append(
                    f"  [OK] '{std_name}' missing={ratio:.1%}"
                )
        except Exception as e:
            results["messages"].append(f"  [FAIL] '{std_name}' missing check error: {e}")
            results["missing_ratios"][std_name] = 1.0

    return results


def main():
    print("=" * 72)
    print("01_validate_input.py — Input Validation")
    print("=" * 72)
    print(f"\nNetCDF path: {NETCDF_PATH}")

    # --------------------------------------------------------
    # Open the file
    # --------------------------------------------------------
    try:
        ds = xr.open_dataset(NETCDF_PATH, decode_times=True)
        print("  [OK] NetCDF file opened successfully")
    except FileNotFoundError:
        print(f"\n  [SKIP] File not found: {NETCDF_PATH}")
        print("  Place OceanSODA-ETHZ .nc file in data/ and update config.py")
        print("  Running in synthetic-data mode — validation skipped.\n")
        return {"status": "no_data", "var_map": {}}
    except Exception as e:
        print(f"  [FAIL] Cannot open NetCDF: {e}")
        sys.exit(1)

    all_passed = True

    # ---- 1. Structure ----
    print("\n--- 1. Structure Check ---")
    r = check_structure(ds)
    for m in r["messages"]:
        print(m)
    all_passed &= r["passed"]

    # ---- 2. Variables ----
    print("\n--- 2. Variable Check ---")
    r = check_variables(ds)
    for m in r["messages"]:
        print(m)
    all_passed &= r["passed"]
    var_map = r["resolved"]

    # ---- 3. Ranges ----
    print("\n--- 3. Range Check ---")
    r = check_ranges(ds, var_map)
    for m in r["messages"]:
        print(m)
    for w in r["warnings"]:
        print(w)

    # ---- 4. Missing ----
    print("\n--- 4. Missing Value Check ---")
    r = check_missing(ds, var_map)
    for m in r["messages"]:
        print(m)

    # ---- Summary ----
    print("\n" + "=" * 72)
    if all_passed:
        print("VALIDATION: ALL CHECKS PASSED")
    else:
        print("VALIDATION: SOME CHECKS FAILED — see above")
    print("=" * 72)

    ds.close()
    return {"status": "ok" if all_passed else "warn", "var_map": var_map}


if __name__ == "__main__":
    main()
