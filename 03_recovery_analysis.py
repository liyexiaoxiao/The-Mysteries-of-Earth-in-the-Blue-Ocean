"""
03_recovery_analysis.py — Recovery Mechanism Identification
=============================================================
Corresponds to Sections 4 and 5 in the paper.

Implements the full computational pipeline:
  1. Min-Max normalization (Eqs. 3-4)
  2. Recovery State Index RSI (Eq. 5)
  3. Trend slope via OLS (Eq. 6)
  4. Mechanism Evidence Indices MEI (Eqs. 7-9)
  5. Anomaly detection — Z-score + sliding window (Section 4.5)
  6. Confidence scoring (Eq. 11, Section 4.6)
  7. State classification (Section 4.4 / 5.6)
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from config import (
    REGIONS, OUTPUT_DIR, OUTPUT_PATHS,
    ZSCORE_THRESHOLD, SLIDING_WINDOW_SIZE, LOCAL_STD_MULTIPLIER,
    CV_MAX,
    MEI_BUFFER_WEIGHTS, MEI_CO2_WEIGHTS, MEI_STABLE_WEIGHTS,
    CONFIDENCE_WEIGHTS,
    INTERPOLATE_LIMIT,
)


# ============================================================
# 1. Standardization — Min-Max to [0, 1]  (Section 4.1)
# ============================================================
def minmax_normalize(series: np.ndarray, forward: bool = True) -> np.ndarray:
    """
    Min-Max normalization to [0, 1].

    forward=True  (pH, Omega_arag, TA):
        S_i = (x_i - x_min) / (x_max - x_min)   — Eq. (3)
    forward=False (fCO2):
        S_i = (x_max - x_i) / (x_max - x_min)   — Eq. (4)

    If x_max == x_min, returns 0.5 (no directional information).
    """
    finite = series[np.isfinite(series)]
    if len(finite) == 0:
        return np.full_like(series, 0.5, dtype=float)

    x_min, x_max = finite.min(), finite.max()
    if x_max == x_min:
        return np.full_like(series, 0.5, dtype=float)

    if forward:
        return (series - x_min) / (x_max - x_min)
    else:
        return (x_max - series) / (x_max - x_min)


# ============================================================
# 2. Trend Slope — OLS  (Section 4.3, Eq. 6)
# ============================================================
def ols_slope(y: np.ndarray) -> float:
    """
    Ordinary least squares slope: beta = sum((t-t̄)(y-ȳ)) / sum((t-t̄)²)
    """
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(y)
    if mask.sum() < 3:
        return 0.0
    t = np.arange(len(y), dtype=float)
    t, y = t[mask], y[mask]
    t_mean, y_mean = t.mean(), y.mean()
    num = np.sum((t - t_mean) * (y - y_mean))
    den = np.sum((t - t_mean) ** 2)
    return num / den if den != 0 else 0.0


# ============================================================
# 3. RSI — Recovery State Index  (Section 4.2, Eq. 5)
# ============================================================
def compute_rsi(S_pH: np.ndarray, S_Omega: np.ndarray, S_fCO2: np.ndarray) -> np.ndarray:
    """
    RSI = (S_pH + S_Omega_arag + S_fCO2) / 3
    All S_* must already be forward-normalized (higher = better).
    fCO2 uses reverse normalization.
    """
    return (S_pH + S_Omega + S_fCO2) / 3.0


# ============================================================
# 4. MEI — Mechanism Evidence Indices  (Section 4.4, Eqs. 7-9)
# ============================================================
def compute_mei_buffer(S_TA: np.ndarray, S_pH: np.ndarray, S_Omega: np.ndarray) -> np.ndarray:
    """MEI_buffer = 0.4*S_TA + 0.3*S_pH + 0.3*S_Omega_arag  — Eq. (7)"""
    return (
        MEI_BUFFER_WEIGHTS["TA"] * S_TA
        + MEI_BUFFER_WEIGHTS["pH"] * S_pH
        + MEI_BUFFER_WEIGHTS["Omega_arag"] * S_Omega
    )


def compute_mei_co2(S_fCO2: np.ndarray, S_pH: np.ndarray, S_Omega: np.ndarray) -> np.ndarray:
    """MEI_CO2 = 0.4*S_fCO2 + 0.3*S_pH + 0.3*S_Omega_arag  — Eq. (8)"""
    return (
        MEI_CO2_WEIGHTS["fCO2"] * S_fCO2
        + MEI_CO2_WEIGHTS["pH"] * S_pH
        + MEI_CO2_WEIGHTS["Omega_arag"] * S_Omega
    )


def compute_S_stability(rsi: np.ndarray) -> float:
    """
    S_stability = 1 - min(1, CV_RSI / CV_max)  — Eq. (10)
    CV_RSI = sigma_RSI / mu_RSI
    """
    rsi_finite = rsi[np.isfinite(rsi)]
    if len(rsi_finite) < 2 or rsi_finite.mean() == 0:
        return 0.5
    cv = np.std(rsi_finite) / np.mean(rsi_finite)
    return 1.0 - min(1.0, cv / CV_MAX)


def compute_S_consistency(beta_pH: float, beta_fCO2: float, beta_Omega: float) -> float:
    """
    S_consistency — checks if pH↓, fCO2↑, Omega_arag↓ all point to acidification.
    Eq. (11): S_consistency = mean of three indicator functions.

    Note: Only equals 1.0 when ALL three directions are consistent with
    acidification. Lower values indicate mixed / inconsistent signals.
    """
    indicators = [
        1.0 if beta_pH < 0 else 0.0,
        1.0 if beta_fCO2 > 0 else 0.0,
        1.0 if beta_Omega < 0 else 0.0,
    ]
    return np.mean(indicators)


def compute_mei_stable(
    rsi: np.ndarray,
    p_anom: float,
    beta_pH: float,
    beta_fCO2: float,
    beta_Omega: float,
) -> float:
    """
    MEI_stable = 0.5*S_stability + 0.3*S_anomaly + 0.2*S_consistency  — Eq. (9)

    Returns a scalar (mean over the study period).
    """
    S_stab = compute_S_stability(rsi)
    S_anom = 1.0 - p_anom
    S_cons = compute_S_consistency(beta_pH, beta_fCO2, beta_Omega)

    return (
        MEI_STABLE_WEIGHTS["stability"] * S_stab
        + MEI_STABLE_WEIGHTS["anomaly"] * S_anom
        + MEI_STABLE_WEIGHTS["consistency"] * S_cons
    ), {"S_stability": S_stab, "S_anomaly": S_anom, "S_consistency": S_cons}


# ============================================================
# 5. Anomaly Detection  (Section 4.5)
# ============================================================
def detect_anomalies_zscore(series: np.ndarray, threshold: float = ZSCORE_THRESHOLD) -> np.ndarray:
    """
    Global Z-score anomaly detection.
    |z| > threshold  ->  anomaly  (a_t = 1)
    """
    s = np.asarray(series, dtype=float)
    mu = np.nanmean(s)
    sigma = np.nanstd(s)
    if sigma == 0:
        return np.zeros(len(s), dtype=int)
    z = np.abs((s - mu) / sigma)
    return (z > threshold).astype(int)


def detect_anomalies_sliding(
    series: np.ndarray,
    window: int = SLIDING_WINDOW_SIZE,
    multiplier: float = LOCAL_STD_MULTIPLIER,
) -> np.ndarray:
    """
    Sliding-window local anomaly detection.
    |RSI_t - mu_win| > multiplier * sigma_win  ->  anomaly
    """
    s = np.asarray(series, dtype=float)
    n = len(s)
    labels = np.zeros(n, dtype=int)

    for t in range(window - 1, n):
        win = s[t - window + 1 : t + 1]
        win = win[np.isfinite(win)]
        if len(win) < 3:
            continue
        mu = np.mean(win)
        sigma = np.std(win)
        if sigma == 0:
            continue
        if abs(s[t] - mu) > multiplier * sigma:
            labels[t] = 1
    return labels


def anomaly_labels(series: np.ndarray) -> tuple:
    """
    Combined anomaly detection: union of Z-score and sliding-window.
    Returns (a_t array, a_zscore array, a_sliding array, p_anom).
    """
    a_z = detect_anomalies_zscore(series)
    a_s = detect_anomalies_sliding(series)
    a_combined = ((a_z + a_s) > 0).astype(int)
    p_anom = a_combined.mean()
    return a_combined, a_z, a_s, p_anom


# ============================================================
# 6. Confidence Scoring  (Section 4.6, Eq. 11 + Table 12)
# ============================================================
def compute_confidence(
    missing_ratios: dict,
    S_stability: float,
    S_consistency: float,
    p_anom: float,
) -> dict:
    """
    Confidence = 0.3*C_d + 0.3*C_t + 0.2*C_i + 0.2*C_a

    C_d = data completeness   (1 - mean missing ratio)
    C_t = trend stability     (= S_stability)
    C_i = indicator consistency (= S_consistency)
    C_a = anomaly stability   (= 1 - p_anom)
    """
    C_d = 1.0 - np.mean(list(missing_ratios.values())) if missing_ratios else 1.0
    C_t = S_stability
    C_i = S_consistency
    C_a = 1.0 - p_anom

    confidence = (
        CONFIDENCE_WEIGHTS["C_d"] * C_d
        + CONFIDENCE_WEIGHTS["C_t"] * C_t
        + CONFIDENCE_WEIGHTS["C_i"] * C_i
        + CONFIDENCE_WEIGHTS["C_a"] * C_a
    )

    return {
        "C_d": C_d,
        "C_t": C_t,
        "C_i": C_i,
        "C_a": C_a,
        "confidence": confidence,
    }


# ============================================================
# 7. State Classification  (Section 4.4)
# ============================================================
def classify_state(
    beta_pH: float,
    beta_fCO2: float,
    beta_Omega: float,
    beta_RSI: float,
    mei_buffer_mean: float,
    mei_co2_mean: float,
    mei_stable_val: float,
    p_anom: float,
) -> str:
    """
    Classify the region into one of four state types.

    Follows the paper's diagnostic logic (Section 2.2, 4.4):

    PRIMARY RULE (Section 2.2):
      "如果观测期内 pH 持续下降、fCO₂ 持续上升且 Ω_arag 持续下降，
       则表明研究区域仍以持续扰动为主"
      → When ALL THREE acidification indicators are present,
        the region is "persistent_disturbance".

    SECONDARY RULE (Section 4.4):
      Only when at least one indicator does NOT follow the acidification
      direction (e.g. fCO₂ declining, or pH rising), examine the MEI
      ranking to determine which recovery path has strongest evidence.

    This prevents the methodological artifact where high MEI_stable
    (inflated by S_consistency=1.0 under consistent acidification)
    would wrongly classify an acidifying region as "stable_adaptation".

    S_consistency (Eq.11) measures acidification-direction consistency —
    it is high when acidification is consistent, NOT when recovery is
    happening. Therefore, S_consistency=1.0 under persistent acidification
    is expected and should NOT drive a "stable_adaptation" label.
    """
    # ---- Primary check: persistent acidification ----
    # All three indicators point to acidification
    full_acidification = (beta_pH < 0) and (beta_fCO2 > 0) and (beta_Omega < 0)

    if full_acidification and beta_RSI < 0:
        # Per Section 2.2: persistent acidification signals → disturbance
        return "persistent_disturbance"

    # ---- Secondary check: at least one signal is NOT acidifying ----
    # Now MEI ranking determines the dominant recovery path
    mei_scores = {
        "buffer_regulation": mei_buffer_mean,
        "CO2_pressure_release": mei_co2_mean,
        "stable_adaptation": mei_stable_val,
    }

    # Only under mixed/no acidification do we consider recovery paths
    dominant = max(mei_scores, key=mei_scores.get)
    runner_up = sorted(mei_scores, key=mei_scores.get, reverse=True)[1]
    margin = mei_scores[dominant] - mei_scores[runner_up]

    if margin >= 0.03:
        return dominant
    else:
        return f"{dominant}/{runner_up}"


# ============================================================
# Main analysis for a single region
# ============================================================
def analyze_region(df: pd.DataFrame, region_id: str, missing_ratios: dict = None) -> dict:
    """
    Full analysis pipeline for one region.

    Parameters
    ----------
    df : pd.DataFrame
        Monthly time series with columns: pH, fCO2, DIC, TA, Omega_arag.
    region_id : str
        Region identifier (NP/NA/SO/TP).
    missing_ratios : dict
        Optional pre-computed missing ratios.

    Returns
    -------
    dict with all results: RSI, MEIs, trends, anomalies, confidence, classification.
    """
    # Extract data
    vals = {}
    for var in ["pH", "fCO2", "DIC", "TA", "Omega_arag"]:
        if var in df.columns:
            vals[var] = df[var].values.astype(float)
        else:
            vals[var] = np.full(len(df), np.nan)

    N = len(df)

    # ---- 4.1: Standardization ----
    S_pH = minmax_normalize(vals["pH"], forward=True)
    S_Omega = minmax_normalize(vals["Omega_arag"], forward=True)
    S_fCO2 = minmax_normalize(vals["fCO2"], forward=False)  # reverse
    S_TA = minmax_normalize(vals["TA"], forward=True)

    # ---- 4.2: RSI ----
    rsi = compute_rsi(S_pH, S_Omega, S_fCO2)

    # ---- 4.3: Trend slopes ----
    beta_pH = ols_slope(vals["pH"])
    beta_fCO2 = ols_slope(vals["fCO2"])
    beta_Omega = ols_slope(vals["Omega_arag"])
    beta_DIC = ols_slope(vals["DIC"])
    beta_TA = ols_slope(vals["TA"])
    beta_RSI = ols_slope(rsi)

    # ---- 4.4: MEIs ----
    mei_buffer = compute_mei_buffer(S_TA, S_pH, S_Omega)
    mei_co2 = compute_mei_co2(S_fCO2, S_pH, S_Omega)

    # Anomaly detection (needed for MEI_stable and confidence)
    a_combined, a_z, a_s, p_anom = anomaly_labels(rsi)
    mei_stable_val, stable_sub = compute_mei_stable(
        rsi, p_anom, beta_pH, beta_fCO2, beta_Omega
    )

    # ---- 4.5: Confidence ----
    if missing_ratios is None:
        missing_ratios = {v: 0.0 for v in ["pH", "fCO2", "DIC", "TA", "Omega_arag"]}
    conf = compute_confidence(missing_ratios, stable_sub["S_stability"],
                              stable_sub["S_consistency"], p_anom)

    # ---- 4.6: Classification ----
    state = classify_state(
        beta_pH, beta_fCO2, beta_Omega, beta_RSI,
        np.nanmean(mei_buffer), np.nanmean(mei_co2), mei_stable_val, p_anom,
    )

    # ---- Build results DataFrame ----
    results_df = pd.DataFrame({
        "time":               df.index,
        "pH_raw":             vals["pH"],
        "fCO2_raw":           vals["fCO2"],
        "DIC_raw":            vals["DIC"],
        "TA_raw":             vals["TA"],
        "Omega_arag_raw":     vals["Omega_arag"],
        "S_pH":               S_pH,
        "S_fCO2":             S_fCO2,
        "S_Omega_arag":       S_Omega,
        "S_TA":               S_TA,
        "RSI":                rsi,
        "MEI_buffer":         mei_buffer,
        "MEI_CO2":            mei_co2,
        "anomaly_zscore":     a_z,
        "anomaly_sliding":    a_s,
        "anomaly_combined":   a_combined,
    }).set_index("time")

    # ---- Summary dict ----
    summary = {
        "region_id":       region_id,
        "n_months":        N,
        "beta_pH":         beta_pH,
        "beta_fCO2":       beta_fCO2,
        "beta_Omega_arag": beta_Omega,
        "beta_DIC":        beta_DIC,
        "beta_TA":         beta_TA,
        "beta_RSI":        beta_RSI,
        "MEI_buffer_mean": np.nanmean(mei_buffer),
        "MEI_CO2_mean":    np.nanmean(mei_co2),
        "MEI_stable":      mei_stable_val,
        "S_stability":     stable_sub["S_stability"],
        "S_anomaly":       stable_sub["S_anomaly"],
        "S_consistency":   stable_sub["S_consistency"],
        "p_anom":          p_anom,
        "conf_C_d":        conf["C_d"],
        "conf_C_t":        conf["C_t"],
        "conf_C_i":        conf["C_i"],
        "conf_C_a":        conf["C_a"],
        "confidence":      conf["confidence"],
        "state":           state,
    }

    return {"df": results_df, "summary": summary}


# ============================================================
# Batch analysis for all regions
# ============================================================
def main(monthly_files: dict = None):
    print("=" * 72)
    print("03_recovery_analysis.py — Recovery Mechanism Identification")
    print("=" * 72)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if monthly_files is None:
        # Try to load from default paths
        monthly_files = {}
        for region_id in REGIONS:
            fname = OUTPUT_PATHS["monthly_csv_template"].format(region=region_id.lower())
            fpath = os.path.join(OUTPUT_DIR, fname)
            if os.path.exists(fpath):
                monthly_files[region_id] = fpath

    if not monthly_files:
        print("  [SKIP] No monthly CSV files found. Run 02 first or provide data.")
        return {"status": "no_data", "results": {}}

    all_summaries = []
    all_results = {}

    for region_id, fpath in monthly_files.items():
        print(f"\n--- Analyzing: {REGIONS[region_id]['name']} ({region_id}) ---")
        df = pd.read_csv(fpath, index_col=0, parse_dates=True,
                        keep_default_na=False, na_values=[""])
        print(f"  Loaded {len(df)} months, columns: {list(df.columns)}")

        # Compute missing ratios from raw data
        missing_ratios = {}
        for var in ["pH", "fCO2", "DIC", "TA", "Omega_arag"]:
            if var in df.columns:
                missing_ratios[var] = df[var].isna().mean()

        result = analyze_region(df, region_id, missing_ratios)

        # Save per-region results CSV
        out_csv = OUTPUT_PATHS["recovery_csv_template"].format(region=region_id.lower())
        out_path = os.path.join(OUTPUT_DIR, out_csv)
        result["df"].to_csv(out_path, float_format="%.6f")
        print(f"  Saved: {out_path}")

        # Print summary
        s = result["summary"]
        print(f"  pH trend:      {s['beta_pH']:+.2e}/month")
        print(f"  fCO2 trend:    {s['beta_fCO2']:+.2e}/month")
        print(f"  Omega trend:   {s['beta_Omega_arag']:+.2e}/month")
        print(f"  RSI trend:     {s['beta_RSI']:+.2e}/month")
        print(f"  MEI_buffer:    {s['MEI_buffer_mean']:.3f}")
        print(f"  MEI_CO2:       {s['MEI_CO2_mean']:.3f}")
        print(f"  MEI_stable:    {s['MEI_stable']:.3f}")
        print(f"  Anomaly ratio: {s['p_anom']:.1%}")
        print(f"  Confidence:    {s['confidence']:.3f}")
        print(f"  State:         {s['state']}")

        all_summaries.append(s)
        all_results[region_id] = result

    # ---- Four-region comparison table (Table 7 in paper) ----
    if all_summaries:
        comp_df = pd.DataFrame(all_summaries)
        comp_out = os.path.join(OUTPUT_DIR, OUTPUT_PATHS["comparison_csv"])
        comp_df.to_csv(comp_out, index=False, float_format="%.6f")
        print(f"\n  Comparison table saved: {comp_out}")

        # Confidence table (Table 8 in paper)
        conf_cols = [c for c in comp_df.columns if c.startswith("conf_") or c == "region_id"]
        conf_df = comp_df[conf_cols]
        conf_out = os.path.join(OUTPUT_DIR, OUTPUT_PATHS["confidence_csv"])
        conf_df.to_csv(conf_out, index=False, float_format="%.6f")
        print(f"  Confidence table saved: {conf_out}")

    print(f"\n  [DONE] Analyzed {len(all_results)} regions")
    return {"status": "ok", "results": all_results, "summaries": all_summaries,
            "comparison_df": comp_df if all_summaries else None}


if __name__ == "__main__":
    main()
