"""
03b_baseline_analysis.py — Fixed-Baseline Recovery Analysis
=============================================================
Implements the baseline-referenced approach described in Section 3.2
of the paper: "以前十年数据均值作为相对基准期，计算后续月份各指标
与基准期之间的偏离"

KEY DIFFERENCE from 03_recovery_analysis.py:
  03  uses min-max normalization over the ENTIRE study period
      → RSI always spans [0,1], hiding whether acidification is
        accelerating, decelerating, or plateauing.
  03b uses the FIRST N YEARS as a FIXED BASELINE
      → z-score anomalies preserve the magnitude and direction of
        deviation from the initial state.
      → A FLAT RSI means "no further deviation from baseline"
        → this IS stable_adaptation.
      → A RISING RSI means "returning toward baseline"
        → this IS recovery (buffer or CO2 release).
      → A FALLING RSI means "continuing to deviate"
        → this IS persistent_disturbance.

This is the approach the paper intended in Section 3.2 but did not
fully carry through to the computational formulas in Section 4.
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
)

# ============================================================
# Fixed-baseline parameters
# ============================================================
BASELINE_YEARS = 10          # first N years used as reference baseline
BASELINE_MIN_MONTHS = 24     # minimum months required for baseline

# ============================================================
# 1. Baseline-anchored standardization
# ============================================================

def baseline_zscore(series: np.ndarray, baseline_mask: np.ndarray,
                    forward: bool = True) -> np.ndarray:
    """
    Compute z-score anomalies relative to a fixed baseline period.

    forward=True  (pH, Omega_arag, TA):
        z = (x - μ_baseline) / σ_baseline
        Higher z = better state compared to baseline
    forward=False (fCO2):
        z = -(x - μ_baseline) / σ_baseline  (negated)
        Higher z = lower CO2 pressure compared to baseline

    This preserves the MAGNITUDE of deviation from baseline, unlike
    min-max which always stretches to [0,1].
    """
    s = np.asarray(series, dtype=float)
    baseline_vals = s[baseline_mask]
    baseline_vals = baseline_vals[np.isfinite(baseline_vals)]

    if len(baseline_vals) < BASELINE_MIN_MONTHS:
        # Fall back to using all data for baseline stats
        baseline_vals = s[np.isfinite(s)]
        if len(baseline_vals) < BASELINE_MIN_MONTHS:
            return np.zeros_like(s)

    mu_b = np.mean(baseline_vals)
    sigma_b = np.std(baseline_vals)

    if sigma_b == 0:
        return np.zeros_like(s)

    z = (s - mu_b) / sigma_b

    if not forward:
        z = -z  # reverse: high fCO2 → negative anomaly

    return z


# ============================================================
# 2. RSI from baseline anomalies
# ============================================================
def compute_rsi_baseline(z_pH: np.ndarray, z_Omega: np.ndarray,
                          z_fCO2: np.ndarray) -> np.ndarray:
    """
    RSI = mean of the three z-score anomalies.
    Positive RSI → state is BETTER than baseline
    Negative RSI → state is WORSE than baseline
    Zero RSI     → at baseline level
    """
    return (z_pH + z_Omega + z_fCO2) / 3.0


# ============================================================
# 3. MEI from baseline anomalies
# ============================================================
def compute_mei_buffer_baseline(z_TA: np.ndarray, z_pH: np.ndarray,
                                 z_Omega: np.ndarray) -> np.ndarray:
    return (MEI_BUFFER_WEIGHTS["TA"] * z_TA
            + MEI_BUFFER_WEIGHTS["pH"] * z_pH
            + MEI_BUFFER_WEIGHTS["Omega_arag"] * z_Omega)


def compute_mei_co2_baseline(z_fCO2: np.ndarray, z_pH: np.ndarray,
                              z_Omega: np.ndarray) -> np.ndarray:
    return (MEI_CO2_WEIGHTS["fCO2"] * z_fCO2
            + MEI_CO2_WEIGHTS["pH"] * z_pH
            + MEI_CO2_WEIGHTS["Omega_arag"] * z_Omega)


# ============================================================
# 4. Trend & stability (same as 03, but on baseline-anchored RSI)
# ============================================================
def ols_slope(y: np.ndarray) -> float:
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


def compute_S_stability(rsi: np.ndarray) -> float:
    """S_stability from CV of RSI (same as 03)."""
    rsi_finite = rsi[np.isfinite(rsi)]
    if len(rsi_finite) < 2 or np.abs(rsi_finite.mean()) < 1e-10:
        return 0.5
    cv = np.std(rsi_finite) / (np.abs(rsi_finite.mean()) + 1e-10)
    return 1.0 - min(1.0, cv / CV_MAX)


def compute_S_consistency(beta_pH: float, beta_fCO2: float, beta_Omega: float) -> float:
    """Consistency of acidification direction (same as 03)."""
    return np.mean([
        1.0 if beta_pH < 0 else 0.0,
        1.0 if beta_fCO2 > 0 else 0.0,
        1.0 if beta_Omega < 0 else 0.0,
    ])


def compute_mei_stable_baseline(rsi: np.ndarray, p_anom: float,
                                 beta_pH: float, beta_fCO2: float,
                                 beta_Omega: float) -> tuple:
    S_stab = compute_S_stability(rsi)
    S_anom = 1.0 - p_anom
    S_cons = compute_S_consistency(beta_pH, beta_fCO2, beta_Omega)

    mei = (MEI_STABLE_WEIGHTS["stability"] * S_stab
           + MEI_STABLE_WEIGHTS["anomaly"] * S_anom
           + MEI_STABLE_WEIGHTS["consistency"] * S_cons)
    return mei, {"S_stability": S_stab, "S_anomaly": S_anom, "S_consistency": S_cons}


# ============================================================
# 5. Anomaly detection (same logic as 03)
# ============================================================
def detect_anomalies_zscore(series: np.ndarray, threshold: float = ZSCORE_THRESHOLD) -> np.ndarray:
    s = np.asarray(series, dtype=float)
    mu = np.nanmean(s)
    sigma = np.nanstd(s)
    if sigma == 0:
        return np.zeros(len(s), dtype=int)
    z = np.abs((s - mu) / sigma)
    return (z > threshold).astype(int)


def detect_anomalies_sliding(series: np.ndarray, window: int = SLIDING_WINDOW_SIZE,
                              multiplier: float = LOCAL_STD_MULTIPLIER) -> np.ndarray:
    s = np.asarray(series, dtype=float)
    n = len(s)
    labels = np.zeros(n, dtype=int)
    for t in range(window - 1, n):
        win = s[t - window + 1: t + 1]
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
    a_z = detect_anomalies_zscore(series)
    a_s = detect_anomalies_sliding(series)
    a_combined = ((a_z + a_s) > 0).astype(int)
    p_anom = a_combined.mean()
    return a_combined, a_z, a_s, p_anom


# ============================================================
# 6. Confidence (same as 03)
# ============================================================
def compute_confidence(missing_ratios: dict, S_stability: float,
                       S_consistency: float, p_anom: float) -> dict:
    C_d = 1.0 - np.mean(list(missing_ratios.values())) if missing_ratios else 1.0
    C_t = S_stability
    C_i = S_consistency
    C_a = 1.0 - p_anom
    confidence = (CONFIDENCE_WEIGHTS["C_d"] * C_d
                  + CONFIDENCE_WEIGHTS["C_t"] * C_t
                  + CONFIDENCE_WEIGHTS["C_i"] * C_i
                  + CONFIDENCE_WEIGHTS["C_a"] * C_a)
    return {"C_d": C_d, "C_t": C_t, "C_i": C_i, "C_a": C_a, "confidence": confidence}


# ============================================================
# 7. Classification — baseline-aware
# ============================================================
def classify_state_baseline(
    beta_pH: float, beta_fCO2: float, beta_Omega: float,
    beta_RSI: float, rsi_recent_mean: float,
    mei_buffer_mean: float, mei_co2_mean: float, mei_stable_val: float,
    p_anom: float,
) -> str:
    """
    Classify state using baseline-anchored RSI.

    KEY INSIGHT with baseline approach:
      - RSI ≈ 0: system is at baseline level
      - RSI < 0: system is worse than baseline (acidified)
      - RSI decreasing: continuing to deviate → persistent_disturbance
      - RSI stable (flat trend): no further deviation → stable at new level
      - RSI increasing: returning toward baseline → recovery

    Classification logic:
      1. If RSI is significantly negative AND STILL DECLINING
         → persistent_disturbance
      2. If RSI is negative but TREND IS FLAT (not declining)
         → stable_adaptation (system has stabilized at a new state)
      3. If RSI is TRENDING UPWARD (toward baseline)
         → recovery — use MEI to determine which path
      4. If RSI ≈ 0 or positive → near baseline — check MEI for nuance
    """
    # Determine RSI trend direction and significance
    rsi_declining = beta_RSI < -1e-6     # RSI is worsening
    rsi_flat = abs(beta_RSI) <= 1e-6     # RSI is essentially flat
    rsi_rising = beta_RSI > 1e-6          # RSI is improving (toward baseline)
    rsi_negative = rsi_recent_mean < -0.5  # Recent state is notably worse than baseline

    # Condition 1: Persistent disturbance
    # All acidification signals + RSI still declining → continuing to worsen
    full_acidification = (beta_pH < 0) and (beta_fCO2 > 0) and (beta_Omega < 0)
    if full_acidification and rsi_declining:
        return "persistent_disturbance"

    # Condition 2: Stable adaptation
    # System is worse than baseline (negative RSI) but NOT getting worse (flat trend)
    if full_acidification and rsi_flat and rsi_negative:
        return "stable_adaptation"

    # Condition 3: Recovery (RSI moving back toward baseline)
    # Determine which MEI pathway dominates
    mei_scores = {
        "buffer_regulation": mei_buffer_mean,
        "CO2_pressure_release": mei_co2_mean,
        "stable_adaptation": mei_stable_val,
    }
    dominant = max(mei_scores, key=mei_scores.get)
    runner_up = sorted(mei_scores, key=mei_scores.get, reverse=True)[1]
    margin = mei_scores[dominant] - mei_scores[runner_up]

    if rsi_rising:
        # Recovery is happening — identify the path
        if margin >= 0.03:
            return dominant
        else:
            return f"{dominant}/{runner_up}"

    # Condition 4: RSI ≈ 0 (near baseline) — not worse, not better
    if not rsi_negative:
        if margin >= 0.03:
            return f"near_baseline_{dominant}"
        else:
            return "near_baseline"

    # Fallback
    return "persistent_disturbance"


# ============================================================
# Main analysis for a single region
# ============================================================
def analyze_region_baseline(df: pd.DataFrame, region_id: str,
                             missing_ratios: dict = None) -> dict:
    """
    Full baseline-anchored analysis for one region.
    """
    vals = {}
    for var in ["pH", "fCO2", "DIC", "TA", "Omega_arag"]:
        if var in df.columns:
            vals[var] = df[var].values.astype(float)
        else:
            vals[var] = np.full(len(df), np.nan)

    N = len(df)
    n_baseline = BASELINE_YEARS * 12
    baseline_mask = np.zeros(N, dtype=bool)
    baseline_mask[:n_baseline] = True

    # ---- Z-score anomalies relative to baseline ----
    z_pH = baseline_zscore(vals["pH"], baseline_mask, forward=True)
    z_Omega = baseline_zscore(vals["Omega_arag"], baseline_mask, forward=True)
    z_fCO2 = baseline_zscore(vals["fCO2"], baseline_mask, forward=False)  # reverse
    z_TA = baseline_zscore(vals["TA"], baseline_mask, forward=True)

    # ---- RSI ----
    rsi = compute_rsi_baseline(z_pH, z_Omega, z_fCO2)

    # ---- Trend slopes (on raw values, for acidification check) ----
    beta_pH = ols_slope(vals["pH"])
    beta_fCO2 = ols_slope(vals["fCO2"])
    beta_Omega = ols_slope(vals["Omega_arag"])
    beta_DIC = ols_slope(vals["DIC"])
    beta_TA = ols_slope(vals["TA"])
    beta_RSI = ols_slope(rsi)

    # Recent RSI (last 5 years)
    recent_n = min(60, N)
    rsi_recent_mean = np.nanmean(rsi[-recent_n:])

    # ---- MEIs (mean over full period) ----
    mei_buffer = compute_mei_buffer_baseline(z_TA, z_pH, z_Omega)
    mei_co2 = compute_mei_co2_baseline(z_fCO2, z_pH, z_Omega)

    # Anomaly + MEI_stable
    a_combined, a_z, a_s, p_anom = anomaly_labels(rsi)
    mei_stable_val, stable_sub = compute_mei_stable_baseline(
        rsi, p_anom, beta_pH, beta_fCO2, beta_Omega)

    # ---- Confidence ----
    if missing_ratios is None:
        missing_ratios = {v: 0.0 for v in ["pH", "fCO2", "DIC", "TA", "Omega_arag"]}
    conf = compute_confidence(missing_ratios, stable_sub["S_stability"],
                              stable_sub["S_consistency"], p_anom)

    # ---- Classification ----
    state = classify_state_baseline(
        beta_pH, beta_fCO2, beta_Omega, beta_RSI, rsi_recent_mean,
        np.nanmean(mei_buffer), np.nanmean(mei_co2), mei_stable_val, p_anom)

    # ---- Results DataFrame ----
    results_df = pd.DataFrame({
        "time":               df.index,
        "pH_raw":             vals["pH"],
        "fCO2_raw":           vals["fCO2"],
        "DIC_raw":            vals["DIC"],
        "TA_raw":             vals["TA"],
        "Omega_arag_raw":     vals["Omega_arag"],
        "z_pH":               z_pH,
        "z_fCO2":             z_fCO2,
        "z_Omega_arag":       z_Omega,
        "z_TA":               z_TA,
        "RSI_baseline":       rsi,
        "MEI_buffer":         mei_buffer,
        "MEI_CO2":            mei_co2,
        "anomaly_zscore":     a_z,
        "anomaly_sliding":    a_s,
        "anomaly_combined":   a_combined,
    }).set_index("time")

    # ---- Summary ----
    summary = {
        "region_id":        region_id,
        "n_months":         N,
        "baseline_start":   str(df.index[0]) if N > 0 else "",
        "baseline_end":     str(df.index[min(n_baseline-1, N-1)]) if N > 0 else "",
        "rsi_recent_mean":  rsi_recent_mean,
        "beta_pH":          beta_pH,
        "beta_fCO2":        beta_fCO2,
        "beta_Omega_arag":  beta_Omega,
        "beta_DIC":         beta_DIC,
        "beta_TA":          beta_TA,
        "beta_RSI":         beta_RSI,
        "MEI_buffer_mean":  np.nanmean(mei_buffer),
        "MEI_CO2_mean":     np.nanmean(mei_co2),
        "MEI_stable":       mei_stable_val,
        "S_stability":      stable_sub["S_stability"],
        "S_anomaly":        stable_sub["S_anomaly"],
        "S_consistency":    stable_sub["S_consistency"],
        "p_anom":           p_anom,
        "conf_C_d":         conf["C_d"],
        "conf_C_t":         conf["C_t"],
        "conf_C_i":         conf["C_i"],
        "conf_C_a":         conf["C_a"],
        "confidence":       conf["confidence"],
        "state":            state,
    }

    return {"df": results_df, "summary": summary}


# ============================================================
# Batch analysis
# ============================================================
def main(monthly_files: dict = None):
    print("=" * 72)
    print("03b_baseline_analysis.py — Fixed-Baseline Recovery Analysis")
    print(f"   Baseline: first {BASELINE_YEARS} years as reference period")
    print("=" * 72)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if monthly_files is None:
        monthly_files = {}
        for region_id in REGIONS:
            fname = OUTPUT_PATHS["monthly_csv_template"].format(region=region_id.lower())
            fpath = os.path.join(OUTPUT_DIR, fname)
            if os.path.exists(fpath):
                monthly_files[region_id] = fpath

    if not monthly_files:
        print("  [SKIP] No monthly CSV files found.")
        return {"status": "no_data", "results": {}}

    all_summaries = []
    all_results = {}

    for region_id, fpath in monthly_files.items():
        print(f"\n--- Baseline Analysis: {REGIONS[region_id]['name']} ({region_id}) ---")
        df = pd.read_csv(fpath, index_col=0, parse_dates=True)
        print(f"  Loaded {len(df)} months")

        # Baseline period
        n_baseline = BASELINE_YEARS * 12
        print(f"  Baseline period: {df.index[0]} → {df.index[min(n_baseline-1, len(df)-1)]}")
        for var in ["pH", "fCO2", "Omega_arag", "TA"]:
            if var in df.columns:
                base_vals = df[var].iloc[:n_baseline].dropna()
                if len(base_vals) > 0:
                    print(f"    {var} baseline: μ={base_vals.mean():.3f}, σ={base_vals.std():.3f}")

        missing_ratios = {}
        for var in ["pH", "fCO2", "DIC", "TA", "Omega_arag"]:
            if var in df.columns:
                missing_ratios[var] = df[var].isna().mean()

        result = analyze_region_baseline(df, region_id, missing_ratios)

        # Save
        out_name = f"{region_id.lower()}_baseline_results.csv"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        result["df"].to_csv(out_path, float_format="%.6f")
        print(f"  Saved: {out_path}")

        s = result["summary"]
        print(f"  RSI baseline trend:  {s['beta_RSI']:+.2e}/month")
        print(f"  RSI recent mean:     {s['rsi_recent_mean']:+.2f}  "
              f"({'below' if s['rsi_recent_mean'] < -0.5 else 'near'} baseline)")
        print(f"  MEI_buffer:  {s['MEI_buffer_mean']:+.2f}")
        print(f"  MEI_CO2:     {s['MEI_CO2_mean']:+.2f}")
        print(f"  MEI_stable:  {s['MEI_stable']:.3f}")
        print(f"  Anomaly ratio: {s['p_anom']:.1%}")
        print(f"  Confidence:  {s['confidence']:.3f}")
        print(f"  State:       {s['state']}")

        all_summaries.append(s)
        all_results[region_id] = result

    # Comparison table
    if all_summaries:
        comp_df = pd.DataFrame(all_summaries)
        comp_out = os.path.join(OUTPUT_DIR, "four_region_baseline_comparison.csv")
        comp_df.to_csv(comp_out, index=False, float_format="%.6f")
        print(f"\n  Baseline comparison saved: {comp_out}")

    return {"status": "ok", "results": all_results, "summaries": all_summaries,
            "comparison_df": comp_df if all_summaries else None}


if __name__ == "__main__":
    main()
