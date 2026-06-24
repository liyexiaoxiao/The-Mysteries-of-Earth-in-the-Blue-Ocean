"""
04_plot_and_report.py — Visualization & Automated Report
===========================================================
All text in Chinese (except units). Fonts 2x larger. No main titles.
Combined figure: 2x2 (a)pH (b)fCO2 (c)Omega (d)RSI — no e/f panels.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator
from config import REGIONS, OUTPUT_DIR, OUTPUT_PATHS

# ---------- Chinese font setup ----------
import matplotlib.font_manager as fm
FONT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "simhei.ttf")
if os.path.exists(FONT_PATH):
    fm.fontManager.addfont(FONT_PATH)
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 28,
    "axes.titlesize": 28,
    "axes.labelsize": 26,
    "axes.linewidth": 1.5,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 22,
    "lines.linewidth": 2.0,
    "lines.markersize": 10,
    "grid.alpha": 0.3,
})

# Chinese region names
REGION_NAMES_CN = {
    "NP": "北太平洋(NP)",
    "NA": "北大西洋(NA)",
    "SO": "南大洋(SO)",
    "TP": "热带太平洋(TP)",
}
REGION_NAMES = REGION_NAMES_CN
REGION_COLORS = {"NP": "#1f77b4", "NA": "#ff7f0e", "SO": "#2ca02c", "TP": "#d62728"}


# ============================================================
# Helper: load results
# ============================================================
def load_all_results(results_dict: dict = None):
    dfs = {}
    summaries = {}
    if results_dict:
        for rid, r in results_dict.items():
            dfs[rid] = r["df"]
            summaries[rid] = r["summary"]
        return dfs, summaries
    for rid in REGIONS:
        fname = OUTPUT_PATHS["recovery_csv_template"].format(region=rid.lower())
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(fpath):
            dfs[rid] = pd.read_csv(fpath, index_col=0, parse_dates=True,
                                    keep_default_na=False, na_values=[""])
    comp_path = os.path.join(OUTPUT_DIR, OUTPUT_PATHS["comparison_csv"])
    if os.path.exists(comp_path):
        comp = pd.read_csv(comp_path, keep_default_na=False, na_values=[""])
        for _, row in comp.iterrows():
            summaries[row["region_id"]] = row.to_dict()
    return dfs, summaries


# ============================================================
# Figure 1: pH, fCO2, Omega_arag trend plots (3 separate)
# ============================================================
def plot_variable_trends(dfs: dict, summaries: dict):
    variables = ["pH_raw", "fCO2_raw", "Omega_arag_raw"]
    ylabels = ["pH", "fCO$_2$ (µatm)", "Ω_arag"]
    filenames = [
        OUTPUT_PATHS["fig_ph_trend"],
        OUTPUT_PATHS["fig_fco2_trend"],
        OUTPUT_PATHS["fig_omega_trend"],
    ]

    for var_col, ylab, fname in zip(variables, ylabels, filenames):
        fig, ax = plt.subplots(figsize=(16, 8))

        for rid in ["NP", "NA", "SO", "TP"]:
            if rid not in dfs:
                continue
            df = dfs[rid]
            if var_col not in df.columns:
                continue
            s = df[var_col].dropna()
            t_num = np.arange(len(s))
            ax.plot(s.index, s.values, color=REGION_COLORS[rid],
                    alpha=0.4, linewidth=1.0, label=REGION_NAMES[rid])
            if len(s) > 3:
                z = np.polyfit(t_num, s.values, 1)
                p = np.poly1d(z)
                ax.plot(s.index, p(t_num), color=REGION_COLORS[rid],
                        linewidth=3.0, linestyle="--",
                        label=f"{REGION_NAMES[rid]} 趋势 ({z[0]:+.2e}/月)")

        ax.set_ylabel(ylab)
        ax.set_xlabel("时间")
        ax.legend(loc="best", ncol=2)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator(10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        fpath = os.path.join(OUTPUT_DIR, fname)
        fig.savefig(fpath)
        plt.close(fig)
        print(f"  Saved: {fpath}")


# ============================================================
# Figure 2: RSI + Anomaly Detection (2x2)
# ============================================================
def plot_rsi_anomaly(dfs: dict, summaries: dict):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes = axes.flatten()

    for idx, rid in enumerate(["NP", "NA", "SO", "TP"]):
        ax = axes[idx]
        if rid not in dfs:
            continue
        df = dfs[rid]
        if "RSI" not in df.columns:
            continue

        t = df.index
        rsi = df["RSI"].values
        anom = df.get("anomaly_combined", pd.Series(0, index=t)).values

        ax.plot(t, rsi, color=REGION_COLORS[rid], linewidth=1.5, label="RSI")

        anom_idx = np.where(anom == 1)[0]
        if len(anom_idx) > 0:
            ax.scatter(t[anom_idx], rsi[anom_idx], color="red", s=80,
                       zorder=5, label=f"异常月份 (n={len(anom_idx)})")

        mask = np.isfinite(rsi)
        if mask.sum() > 3:
            t_num = np.arange(len(rsi))
            z = np.polyfit(t_num[mask], rsi[mask], 1)
            p = np.poly1d(z)
            ax.plot(t, p(t_num), color="black", linewidth=2.5, linestyle="--",
                    label=f"趋势 ({z[0]:+.2e}/月)")

        ax.set_title(REGION_NAMES.get(rid, rid))
        ax.set_ylabel("RSI")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_locator(mdates.YearLocator(10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    fig.tight_layout()
    fpath = os.path.join(OUTPUT_DIR, OUTPUT_PATHS["fig_rsi_anomaly"])
    fig.savefig(fpath)
    plt.close(fig)
    print(f"  Saved: {fpath}")


# ============================================================
# Figure 3: MEI Comparison Bar Chart
# ============================================================
def plot_mei_comparison(summaries: dict):
    rid_list = ["NP", "NA", "SO", "TP"]
    mei_buffer_vals = []
    mei_co2_vals = []
    mei_stable_vals = []
    for rid in rid_list:
        s = summaries.get(rid, {})
        mei_buffer_vals.append(s.get("MEI_buffer_mean", 0))
        mei_co2_vals.append(s.get("MEI_CO2_mean", 0))
        mei_stable_vals.append(s.get("MEI_stable", 0))

    x = np.arange(len(rid_list))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width, mei_buffer_vals, width, label=r"$\mathrm{MEI_{buffer}}$",
                   color="#3498db", edgecolor="white")
    bars2 = ax.bar(x, mei_co2_vals, width, label=r"$\mathrm{MEI_{CO_2}}$",
                   color="#e74c3c", edgecolor="white")
    bars3 = ax.bar(x + width, mei_stable_vals, width, label=r"$\mathrm{MEI_{stable}}$",
                   color="#2ecc71", edgecolor="white")

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., h + 0.01,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=20)

    ax.set_xticks(x)
    ax.set_xticklabels([REGION_NAMES[r] for r in rid_list])
    ax.set_ylabel("MEI 得分")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    fpath = os.path.join(OUTPUT_DIR, OUTPUT_PATHS["fig_mei_comparison"])
    fig.savefig(fpath)
    plt.close(fig)
    print(f"  Saved: {fpath}")


# ============================================================
# Figure 4: Combined 2x2 Overview (no e/f panels)
# ============================================================
def plot_combined_overview(dfs: dict, summaries: dict):
    fig = plt.figure(figsize=(18, 12))

    # -- (a) pH --
    ax1 = fig.add_subplot(2, 2, 1)
    for rid in ["NP", "NA", "SO", "TP"]:
        if rid in dfs and "pH_raw" in dfs[rid].columns:
            s = dfs[rid]["pH_raw"].dropna()
            ax1.plot(s.index, s.values, color=REGION_COLORS[rid],
                     linewidth=1.0, alpha=0.6, label=REGION_NAMES[rid])
    ax1.set_ylabel("pH")
    ax1.set_title("(a) pH 月尺度趋势")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # -- (b) fCO2 --
    ax2 = fig.add_subplot(2, 2, 2)
    for rid in ["NP", "NA", "SO", "TP"]:
        if rid in dfs and "fCO2_raw" in dfs[rid].columns:
            s = dfs[rid]["fCO2_raw"].dropna()
            ax2.plot(s.index, s.values, color=REGION_COLORS[rid],
                     linewidth=1.0, alpha=0.6, label=REGION_NAMES[rid])
    ax2.set_ylabel("fCO$_2$ (µatm)")
    ax2.set_title("(b) fCO$_2$ 月尺度趋势")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # -- (c) Omega_arag --
    ax3 = fig.add_subplot(2, 2, 3)
    for rid in ["NP", "NA", "SO", "TP"]:
        if rid in dfs and "Omega_arag_raw" in dfs[rid].columns:
            s = dfs[rid]["Omega_arag_raw"].dropna()
            ax3.plot(s.index, s.values, color=REGION_COLORS[rid],
                     linewidth=1.0, alpha=0.6, label=REGION_NAMES[rid])
    ax3.set_ylabel("Ω_arag")
    ax3.set_title("(c) Ω_arag 月尺度趋势")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # -- (d) RSI --
    ax4 = fig.add_subplot(2, 2, 4)
    for rid in ["NP", "NA", "SO", "TP"]:
        if rid in dfs and "RSI" in dfs[rid].columns:
            ax4.plot(dfs[rid].index, dfs[rid]["RSI"].values,
                     color=REGION_COLORS[rid], linewidth=1.5, label=REGION_NAMES[rid])
    ax4.set_ylabel("RSI")
    ax4.set_title("(d) 恢复状态指数 (RSI)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 1)

    for ax in [ax1, ax2, ax3, ax4]:
        ax.xaxis.set_major_locator(mdates.YearLocator(10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    fig.tight_layout()
    fpath = os.path.join(OUTPUT_DIR, OUTPUT_PATHS["fig_variables_combined"])
    fig.savefig(fpath)
    plt.close(fig)
    print(f"  Saved: {fpath}")


# ============================================================
# Automated Text Report
# ============================================================
def _interpret_region(rid: str, s: dict) -> str:
    name = REGIONS[rid]["name"]
    state = s.get("state", "unknown")
    conf = s.get("confidence", 0)
    p_anom = s.get("p_anom", 0)
    beta_pH = s.get("beta_pH", 0)
    beta_fCO2 = s.get("beta_fCO2", 0)
    beta_Om = s.get("beta_Omega_arag", 0)
    mei_b = s.get("MEI_buffer_mean", 0)
    mei_c = s.get("MEI_CO2_mean", 0)
    mei_s = s.get("MEI_stable", 0)
    mei_vals = {"buffer_regulation": mei_b, "CO2_pressure_release": mei_c,
                "stable_adaptation": mei_s}
    dominant = max(mei_vals, key=mei_vals.get)
    parts = [f"{name}:"]
    acid_pattern = (beta_pH < 0 and beta_fCO2 > 0 and beta_Om < 0)
    if acid_pattern:
        parts.append(f"pH declining ({beta_pH:+.2e}/mo), fCO2 rising ({beta_fCO2:+.2e}/mo), "
                     f"Omega_arag declining ({beta_Om:+.2e}/mo).")
        parts.append("This indicates persistent acidification pressure.")
    else:
        direction_parts = []
        if beta_pH < 0: direction_parts.append("pH declining")
        elif beta_pH > 0: direction_parts.append("pH rising")
        if beta_fCO2 > 0: direction_parts.append("fCO2 rising")
        elif beta_fCO2 < 0: direction_parts.append("fCO2 declining")
        if beta_Om < 0: direction_parts.append("Omega_arag declining")
        elif beta_Om > 0: direction_parts.append("Omega_arag rising")
        parts.append("Mixed trend signals: " + ", ".join(direction_parts) + ".")
    mei_labels = {"buffer_regulation": "buffer regulation (TA-driven)",
                  "CO2_pressure_release": "CO2 pressure release (fCO2-driven)",
                  "stable_adaptation": "stable adaptation (low-variance)"}
    parts.append(f"Dominant mechanism evidence: {mei_labels.get(dominant, dominant)} "
                 f"(MEI_buffer={mei_b:.3f}, MEI_CO2={mei_c:.3f}, MEI_stable={mei_s:.3f}).")
    if conf >= 0.8:
        parts.append(f"Confidence is high ({conf:.2f}), supporting reliable diagnosis.")
    elif conf >= 0.6:
        parts.append(f"Confidence is moderate ({conf:.2f}); interpret with caution.")
    else:
        parts.append(f"Confidence is low ({conf:.2f}); diagnosis is tentative.")
    if p_anom > 0.1:
        parts.append(f"Note: elevated anomaly ratio ({p_anom:.1%}) may reflect strong "
                     f"natural variability or data quality issues.")
    state_labels = {
        "persistent_disturbance": "Classified as persistent_disturbance — "
            "no clear recovery path is active in the study period.",
        "buffer_regulation": "Classified as buffer_regulation — "
            "TA-driven buffering appears to be moderating acidification.",
        "CO2_pressure_release": "Classified as CO2_pressure_release — "
            "fCO2 decline suggests reduced CO2 pressure driving recovery.",
        "stable_adaptation": "Classified as stable_adaptation — "
            "system may be entering a new relative steady state.",
    }
    parts.append(state_labels.get(state, f"Classified as: {state}."))
    return " ".join(parts)


def generate_report(summaries: dict) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("EXPERIMENT REPORT")
    lines.append("Ocean Chemical Recovery Mechanism Identification")
    lines.append("=" * 72)
    lines.append("")
    rid_list = ["NP", "NA", "SO", "TP"]
    region_labels = {
        "NP": "North Pacific (0-60N, 120-240E)",
        "NA": "North Atlantic (0-60N, 280-360E)",
        "SO": "Southern Ocean (70-40S, 0-360E)",
        "TP": "Tropical Pacific (15S-15N, 160-280E)",
    }
    lines.append("STUDY REGIONS")
    lines.append("-" * 40)
    for rid in rid_list:
        lines.append(f"  {rid}: {region_labels[rid]}")
    lines.append("")
    lines.append("TABLE 1: Key Variable Trends & Mechanism Judgment")
    lines.append("-" * 72)
    header = (f"{'Region':<6} {'pH slope':>12} {'fCO2 slope':>12} "
              f"{'Omega slope':>12} {'RSI slope':>12} "
              f"{'MEI_buf':>8} {'MEI_CO2':>8} {'MEI_sta':>8} "
              f"{'Anom%':>7} {'State':<28}")
    lines.append(header)
    lines.append("-" * 72)
    for rid in rid_list:
        s = summaries.get(rid, {})
        state_str = s.get("state", "unknown")
        lines.append(
            f"{rid:<6} {s.get('beta_pH', 0):+12.2e} {s.get('beta_fCO2', 0):+12.2e} "
            f"{s.get('beta_Omega_arag', 0):+12.2e} {s.get('beta_RSI', 0):+12.2e} "
            f"{s.get('MEI_buffer_mean', 0):8.3f} {s.get('MEI_CO2_mean', 0):8.3f} "
            f"{s.get('MEI_stable', 0):8.3f} {s.get('p_anom', 0):6.1%} "
            f"{state_str:<28}"
        )
    lines.append("")
    lines.append("Note: slope units are per-month.")
    lines.append("")
    lines.append("TABLE 2: Confidence Score Components")
    lines.append("-" * 72)
    header2 = (f"{'Region':<6} {'C_d':>8} {'C_t':>8} {'C_i':>8} {'C_a':>8} "
               f"{'Confidence':>10} {'Assessment':<20}")
    lines.append(header2)
    lines.append("-" * 72)
    for rid in rid_list:
        s = summaries.get(rid, {})
        conf_val = s.get("confidence", 0)
        assess = "Reliable" if conf_val >= 0.8 else ("Use with caution" if conf_val >= 0.6 else "Low reliability")
        lines.append(
            f"{rid:<6} {s.get('conf_C_d', 0):8.3f} {s.get('conf_C_t', 0):8.3f} "
            f"{s.get('conf_C_i', 0):8.3f} {s.get('conf_C_a', 0):8.3f} "
            f"{conf_val:10.3f} {assess:<20}"
        )
    lines.append("")
    lines.append("REGIONAL INTERPRETATION")
    lines.append("-" * 72)
    for rid in rid_list:
        s = summaries.get(rid, {})
        interpretation = _interpret_region(rid, s)
        lines.append(f"\n  [{rid}] {REGIONS[rid]['name']}:")
        lines.append(f"  {interpretation}")
    lines.append("")
    lines.append("SUMMARY")
    lines.append("-" * 72)
    lines.append("Four-region comparison of surface ocean carbonate chemistry recovery "
                 "mechanisms using the indicator chain method.")
    lines.append("")
    from collections import Counter
    state_counts = Counter()
    for rid in rid_list:
        s = summaries.get(rid, {})
        state_counts[s.get("state", "unknown")] += 1
    n_disturbance = state_counts.get("persistent_disturbance", 0)
    n_recovery = len(rid_list) - n_disturbance
    lines.append(f"OVERVIEW: {n_disturbance}/{len(rid_list)} regions persistent_disturbance, "
                 f"{n_recovery}/{len(rid_list)} showing recovery-path evidence.")
    lines.append("")
    lines.append("IMPORTANT: This method is a diagnostic tool, not a physical prediction model.")
    lines.append("=" * 72)
    return "\n".join(lines)


# ============================================================
# Main
# ============================================================
def main(results: dict = None):
    print("=" * 72)
    print("04_plot_and_report.py — Visualization & Report")
    print("=" * 72)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if results and "results" in results:
        dfs, summaries = load_all_results(results["results"])
    elif results and "summaries" in results:
        dfs, summaries = load_all_results()
        summaries = {s["region_id"]: s for s in results["summaries"]}
    else:
        dfs, summaries = load_all_results()

    if not dfs:
        print("  [SKIP] No data to plot. Run 03 first or provide data.")
        return {"status": "no_data"}

    print("\n--- Generating Figures ---")
    plot_variable_trends(dfs, summaries)
    plot_rsi_anomaly(dfs, summaries)
    plot_mei_comparison(summaries)
    plot_combined_overview(dfs, summaries)

    print("\n--- Generating Report ---")
    report = generate_report(summaries)
    report_path = os.path.join(OUTPUT_DIR, OUTPUT_PATHS["report_txt"])
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Saved: {report_path}")

    print("\n  [DONE] All figures and report generated")
    return {"status": "ok"}


if __name__ == "__main__":
    main()
