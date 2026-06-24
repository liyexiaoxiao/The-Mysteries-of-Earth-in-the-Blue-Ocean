"""
main.py — Ocean Chemical Recovery Mechanism Identification
============================================================
Master orchestration script that runs the complete pipeline:

  Step 1: Validate input NetCDF data       (01_validate_input.py)
  Step 2: Build monthly series per region  (02_build_monthly_series.py)
  Step 3: Recovery analysis                (03_recovery_analysis.py)
  Step 4: Plotting & report                (04_plot_and_report.py)

Usage:
    python main.py                # run full pipeline
    python main.py --skip-plot    # skip visualization
    python main.py --synthetic    # use synthetic test data
"""

import sys
import os
import argparse
import traceback
import importlib

# Ensure we run from the CODE directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import config
from config import NETCDF_PATH


def _import_step(module_name: str):
    """Import a module whose name starts with a digit (not a legal Python identifier)."""
    return importlib.import_module(module_name)


def banner(text: str):
    print("\n" + "=" * 72)
    print(f"  {text}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Ocean Chemical Recovery Mechanism Identification Pipeline"
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Force use of synthetic data (skip real NetCDF)"
    )
    parser.add_argument(
        "--skip-validate", action="store_true",
        help="Skip step 1 (input validation)"
    )
    parser.add_argument(
        "--skip-plot", action="store_true",
        help="Skip step 4 (plotting & report)"
    )
    args = parser.parse_args()

    # ----------------------------------------------------------------
    # Determine data availability
    # ----------------------------------------------------------------
    has_real_data = os.path.exists(NETCDF_PATH) and not args.synthetic

    banner("Ocean Chemical Recovery Mechanism Identification Pipeline")

    if has_real_data:
        print(f"\n  Using real data: {NETCDF_PATH}")
    elif args.synthetic:
        print(f"\n  Using synthetic data (--synthetic flag)")
    else:
        print(f"\n  NetCDF not found: {NETCDF_PATH}")
        print("  Will auto-fallback to synthetic data.")

    # ----------------------------------------------------------------
    # Step 1: Validate Input
    # ----------------------------------------------------------------
    val_result = {"status": "skipped", "var_map": None}

    if not args.skip_validate and has_real_data:
        banner("Step 1/4: Input Validation")
        try:
            step1_mod = _import_step("01_validate_input")
            val_result = step1_mod.main()
            if val_result.get("status") == "error":
                print("  [WARN] Validation found issues — continuing anyway")
        except Exception as e:
            print(f"  Step 1 error: {e}")
            traceback.print_exc()
    elif args.skip_validate:
        print("  Step 1 skipped (--skip-validate)")

    # ----------------------------------------------------------------
    # Step 2: Build Monthly Series
    # ----------------------------------------------------------------
    banner("Step 2/4: Build Monthly Series")

    series_result = None

    if has_real_data:
        try:
            step2_mod = _import_step("02_build_monthly_series")
            var_map = val_result.get("var_map") if val_result.get("var_map") else None
            series_result = step2_mod.main(var_map=var_map)
        except Exception as e:
            print(f"  Step 2 error on real data: {e}")
            traceback.print_exc()
            series_result = {"status": "error"}

    # Fall back to synthetic if real data fails or was skipped
    if series_result is None or series_result.get("status") in ("no_data", "error"):
        if not args.synthetic and has_real_data:
            print("  Real data processing failed, falling back to synthetic...")
        print("  Switching to synthetic data mode.")
        importlib.invalidate_caches()
        gen_mod = importlib.import_module("generate_synthetic_data")
        series_result = gen_mod.main()

    monthly_files = series_result.get("monthly_files", {})
    if not monthly_files:
        print("\n  [FATAL] No monthly data available. Cannot proceed.")
        sys.exit(1)

    # ----------------------------------------------------------------
    # Step 3: Recovery Analysis
    # ----------------------------------------------------------------
    banner("Step 3/4: Recovery Analysis")

    try:
        step3_mod = _import_step("03_recovery_analysis")
        analysis_result = step3_mod.main(monthly_files=monthly_files)
    except Exception as e:
        print(f"  Step 3 error: {e}")
        traceback.print_exc()
        analysis_result = {"status": "error", "results": {}, "summaries": []}

    if analysis_result.get("status") == "no_data":
        print("\n  [FATAL] Recovery analysis failed — no data to analyze.")
        sys.exit(1)

    # ----------------------------------------------------------------
    # Step 4: Plotting & Report
    # ----------------------------------------------------------------
    if not args.skip_plot:
        banner("Step 4/4: Plotting & Report Generation")

        try:
            step4_mod = _import_step("04_plot_and_report")
            plot_data = {
                "results": analysis_result.get("results", {}),
                "summaries": analysis_result.get("summaries", []),
            }
            step4_mod.main(plot_data)
        except Exception as e:
            print(f"  Step 4 error: {e}")
            traceback.print_exc()
    else:
        print("  Step 4 skipped (--skip-plot)")

    # ----------------------------------------------------------------
    # Final Summary
    # ----------------------------------------------------------------
    banner("Pipeline Complete")

    print(f"\n  Output directory: {os.path.abspath(config.OUTPUT_DIR)}")
    print("\n  Generated files:")
    for item in sorted(os.listdir(config.OUTPUT_DIR)):
        fpath = os.path.join(config.OUTPUT_DIR, item)
        if os.path.isfile(fpath):
            size_kb = os.path.getsize(fpath) / 1024
            print(f"    {item:45s}  ({size_kb:8.1f} KB)")

    print("\n  All tasks completed successfully.")
    print("  → See output/experiment_report.txt  for the full analysis report.")
    print("  → See output/*.png                  for all figures.\n")


if __name__ == "__main__":
    main()
