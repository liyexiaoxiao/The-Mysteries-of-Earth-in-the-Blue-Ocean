"""
Configuration file for the Ocean Chemical Recovery Mechanism Identification project.
All parameters follow the definitions in the paper: Sections 5 (Experimental Design)
and Section 4 (Calculation Formulas).
"""

# ============================================================
# 1. Input Data
# ============================================================
# Path to OceanSODA-ETHZ NetCDF file
NETCDF_PATH = "data/0220059/6.6/data/0-data/OceanSODA_ETHZ-v2025.OCADS.01-1982-2024.nc"

# ============================================================
# 2. Variable Mapping
# Maps standard variable names to actual names in the NetCDF file.
# Order: the first matching variable in the file will be used.
# The OceanSODA-ETHZ v2025 file uses:
#   ph_total, sfco2, dic, talk, omega_ar
# ============================================================
VARIABLE_MAP = {
    "pH":            ["ph_total", "ph", "pH", "ph_free"],
    "fCO2":          ["sfco2", "fCO2", "fco2", "spco2"],
    "DIC":           ["dic", "dissolved_inorganic_carbon", "DIC", "tco2"],
    "TA":            ["talk", "total_alkalinity", "TA", "alkalinity"],
    "Omega_arag":    ["omega_ar", "omega_arag", "Omega_arag", "omega_aragonite"],
}

# ============================================================
# 3. Value Range Checks (Table 5 in paper)
# Program-level sanity checks. Out-of-range -> warning, not deletion.
# Widened for real global data (coastal/freshwater extremes exist).
# The paper's original tight ranges are noted in comments.
# ============================================================
RANGE_CHECKS = {
    "pH":          (7.0, 12.0),   # paper: 7.0-9.0; coastal can exceed 9
    "fCO2":        (50, 4500),    # paper: 100-1000; upwelling/coastal can exceed
    "DIC":         (500, 2500),   # paper: 1500-2500; freshwater influence
    "TA":          (1000, 2800),  # paper: 1800-2600; freshwater/Baltic etc.
    "Omega_arag":  (0, 12),       # paper: 0-6; tropical surface can exceed 6
}

# ============================================================
# 4. Four Study Regions (Section 5.2, Table 3 in paper)
# Each region: (lat_min, lat_max, lon_min, lon_max)
# Longitude in 0-360 convention.
# ============================================================
REGIONS = {
    "NP": {  # North Pacific
        "name": "North Pacific",
        "lat_range": (0, 60),
        "lon_range": (120, 240),
    },
    "NA": {  # North Atlantic
        "name": "North Atlantic",
        "lat_range": (0, 60),
        "lon_range": (280, 360),
    },
    "SO": {  # Southern Ocean
        "name": "Southern Ocean",
        "lat_range": (-70, -40),
        "lon_range": (0, 360),
    },
    "TP": {  # Tropical Pacific
        "name": "Tropical Pacific",
        "lat_range": (-15, 15),
        "lon_range": (160, 280),
    },
}

# ============================================================
# 5. Anomaly Detection Parameters (Section 4.5)
# ============================================================
ZSCORE_THRESHOLD = 3.0        # |z| > 3  -> global anomaly
SLIDING_WINDOW_SIZE = 12      # 12-month sliding window
LOCAL_STD_MULTIPLIER = 2.0    # > 2 * local_std -> local anomaly

# ============================================================
# 6. MEI_stable Parameters (Section 4.4)
# ============================================================
CV_MAX = 0.5  # CV threshold for S_stability

# ============================================================
# 7. Confidence Weights (Section 4.6)
# ============================================================
CONFIDENCE_WEIGHTS = {
    "C_d": 0.3,   # data completeness
    "C_t": 0.3,   # trend stability
    "C_i": 0.2,   # indicator consistency
    "C_a": 0.2,   # anomaly stability
}

# ============================================================
# 8. MEI Weights (Section 4.4)
# ============================================================
MEI_BUFFER_WEIGHTS = {"TA": 0.4, "pH": 0.3, "Omega_arag": 0.3}
MEI_CO2_WEIGHTS    = {"fCO2": 0.4, "pH": 0.3, "Omega_arag": 0.3}
MEI_STABLE_WEIGHTS = {"stability": 0.5, "anomaly": 0.3, "consistency": 0.2}

# ============================================================
# 9. Trend Direction Classification
# pH ↓, fCO2 ↑, Ω_arag ↓  -> persistent acidification pattern
# ============================================================
# If all three directions match acidification -> persistent_disturbance
# Otherwise, use the MEI ranking to determine the dominant path.

# ============================================================
# 10. Output Paths (Section 5.5)
# ============================================================
OUTPUT_DIR = "output"
OUTPUT_PATHS = {
    "monthly_csv_template":    "{region}_monthly_carbonate.csv",
    "recovery_csv_template":   "{region}_recovery_results.csv",
    "comparison_csv":          "four_region_comparison.csv",
    "confidence_csv":          "four_region_confidence.csv",
    "report_txt":              "experiment_report.txt",
    "fig_ph_trend":            "fig_four_region_ph_trend.png",
    "fig_fco2_trend":          "fig_four_region_fco2_trend.png",
    "fig_omega_trend":         "fig_four_region_omega_trend.png",
    "fig_rsi_anomaly":         "fig_four_region_rsi_anomaly.png",
    "fig_mei_comparison":      "fig_four_region_mei_comparison.png",
    "fig_variables_combined":  "fig_four_region_variables_combined.png",
}

# ============================================================
# 11. General Settings
# ============================================================
MISSING_RATIO_WARN = 0.05    # warn if > 5%
MISSING_RATIO_HIGH = 0.20    # serious if > 20%
INTERPOLATE_LIMIT = 3        # max consecutive NaN to interpolate
