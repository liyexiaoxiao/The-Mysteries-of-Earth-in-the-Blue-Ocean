"""
generate_synthetic_data.py — Synthetic OceanSODA-ETHZ-like Data Generator
=========================================================================
Generates realistic placeholder data for code testing when real .nc files
are not yet available. The generated data mimics the statistical
characteristics of four ocean regions as described in the paper.

This file should be REMOVED or disabled once real data is downloaded.
"""

import os
import numpy as np
import pandas as pd
from config import REGIONS, OUTPUT_DIR, OUTPUT_PATHS

np.random.seed(42)


def generate_region_series(
    n_months: int,
    pH_mean: float,
    pH_trend: float,
    fCO2_mean: float,
    fCO2_trend: float,
    Omega_mean: float,
    Omega_trend: float,
    variability: float,
    seasonal_amp: float,
) -> pd.DataFrame:
    """
    Generate a synthetic monthly carbonate chemistry time series.

    Parameters control the region's character:
    - pH_mean, pH_trend: mean and linear trend for pH
    - fCO2_mean, fCO2_trend: mean and linear trend for fCO2
    - Omega_mean, Omega_trend: mean and linear trend for Omega_arag
    - variability: magnitude of interannual noise
    - seasonal_amp: magnitude of seasonal cycle
    """
    t = np.arange(n_months)

    # Seasonal component (12-month cycle)
    seasonal = seasonal_amp * np.sin(2 * np.pi * t / 12 + np.random.uniform(0, np.pi))

    # Interannual noise (AR(1) process)
    noise = np.zeros(n_months)
    noise[0] = np.random.normal(0, variability)
    for i in range(1, n_months):
        noise[i] = 0.5 * noise[i - 1] + np.random.normal(0, variability * 0.87)

    # Generate variables
    pH = pH_mean + pH_trend * t / n_months + seasonal * 0.05 + noise * 0.02
    fCO2 = fCO2_mean + fCO2_trend * t / n_months + seasonal * 5 + noise * 8
    Omega = Omega_mean + Omega_trend * t / n_months + seasonal * 0.1 + noise * 0.05

    # DIC and TA derived from pH and fCO2 with some noise
    DIC = 2100 + (pH - 8.0) * (-100) + noise * 15
    TA = 2300 + (pH - 8.0) * (-50) + noise * 10

    # Clip to reasonable ranges
    pH = np.clip(pH, 7.7, 8.3)
    fCO2 = np.clip(fCO2, 200, 600)
    Omega = np.clip(Omega, 0.5, 5.0)
    DIC = np.clip(DIC, 1800, 2400)
    TA = np.clip(TA, 2000, 2600)

    # Build DataFrame with datetime index
    dates = pd.date_range(start="2000-01-01", periods=n_months, freq="MS")
    df = pd.DataFrame({
        "pH": pH,
        "fCO2": fCO2,
        "DIC": DIC,
        "TA": TA,
        "Omega_arag": Omega,
    }, index=dates)

    return df


def main():
    print("=" * 72)
    print("Generating Synthetic Ocean Carbonate Data for Testing")
    print("=" * 72)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Region parameters (based on paper Table 6 characterization)
    region_params = {
        "NP": {  # North Pacific: persistent acidification
            "n_months": 300,
            "pH_mean": 8.05,       "pH_trend": -0.036,
            "fCO2_mean": 370,      "fCO2_trend": 65,
            "Omega_mean": 3.0,     "Omega_trend": -0.42,
            "variability": 0.015,
            "seasonal_amp": 0.08,
        },
        "NA": {  # North Atlantic: stronger acidification
            "n_months": 300,
            "pH_mean": 8.06,       "pH_trend": -0.045,
            "fCO2_mean": 380,      "fCO2_trend": 80,
            "Omega_mean": 3.1,     "Omega_trend": -0.54,
            "variability": 0.018,
            "seasonal_amp": 0.10,
        },
        "SO": {  # Southern Ocean: milder trends, stable adaptation
            "n_months": 300,
            "pH_mean": 8.10,       "pH_trend": -0.018,
            "fCO2_mean": 350,      "fCO2_trend": 40,
            "Omega_mean": 2.5,     "Omega_trend": -0.21,
            "variability": 0.025,
            "seasonal_amp": 0.15,
        },
        "TP": {  # Tropical Pacific: ENSO-dominated, weak trends
            "n_months": 300,
            "pH_mean": 8.08,       "pH_trend": -0.009,
            "fCO2_mean": 400,      "fCO2_trend": 26,
            "Omega_mean": 3.5,     "Omega_trend": -0.12,
            "variability": 0.040,
            "seasonal_amp": 0.06,
        },
    }

    files = {}

    for region_id, params in region_params.items():
        df = generate_region_series(**params)
        fname = OUTPUT_PATHS["monthly_csv_template"].format(region=region_id.lower())
        fpath = os.path.join(OUTPUT_DIR, fname)
        df.to_csv(fpath, float_format="%.6f")
        print(f"  Generated: {fpath}  ({len(df)} months, "
              f"pH=[{df['pH'].min():.2f}, {df['pH'].max():.2f}], "
              f"fCO2=[{df['fCO2'].min():.0f}, {df['fCO2'].max():.0f}])")
        files[region_id] = fpath

    print(f"\n  [DONE] Generated synthetic data for {len(files)} regions")
    print("  NOTE: Replace with real OceanSODA-ETHZ data when downloaded.")
    return {"status": "ok", "monthly_files": files}


if __name__ == "__main__":
    main()
