from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# 1. Load Joseph's catalog and normalize column names
df_joseph = pd.read_csv("outputs/photometry_joseph.csv")
df_joseph.columns = [c.replace(r"\_", "_").strip() for c in df_joseph.columns]
for col in df_joseph.select_dtypes(include="object").columns:
    df_joseph[col] = (
        df_joseph[col].astype(str).str.replace(r"\\_", "_", regex=True).str.strip()
    )

# Enforce D/T = 0.0 when fit_model == "single_sersic"
if "fit_model" in df_joseph.columns:
    is_single = df_joseph["fit_model"].astype(str).str.lower() == "single_sersic"
    df_joseph.loc[is_single, "d_to_t"] = 0.0
    if "d_to_t_err" in df_joseph.columns:
        df_joseph.loc[is_single, "d_to_t_err"] = 0.0

if "observer" not in df_joseph.columns:
    df_joseph["observer"] = "Joseph"

# 2. Gabi's extracted values from her 6 decomposition plots
gabi_records = [
    {
        "galaxy_name": "NGC 2441",
        "observer": "Gabi",
        "g_minus_r_mag": 0.630,
        "d_to_t": 0.99,
    },
    {
        "galaxy_name": "NGC 2742",
        "observer": "Gabi",
        "g_minus_r_mag": 0.638,
        "d_to_t": 0.03,
    },
    {
        "galaxy_name": "NGC 3780",
        "observer": "Gabi",
        "g_minus_r_mag": 0.610,
        "d_to_t": 0.97,
    },
    {
        "galaxy_name": "NGC 4185",
        "observer": "Gabi",
        "g_minus_r_mag": 0.705,
        "d_to_t": 0.98,
    },
    {
        "galaxy_name": "NGC 5154",
        "observer": "Gabi",
        "g_minus_r_mag": 0.576,
        "d_to_t": 0.04,
    },
    {
        "galaxy_name": "NGC 5341",
        "observer": "Gabi",
        "g_minus_r_mag": 0.439,
        "d_to_t": 0.96,
    },
]
df_gabi = pd.DataFrame(gabi_records)
for col in df_joseph.columns:
    if col not in df_gabi.columns:
        df_gabi[col] = np.nan
df_gabi = df_gabi[df_joseph.columns]

# Combine and save merged CSV
combined_path = Path("outputs/photometry_combined.csv")
combined_path.parent.mkdir(parents=True, exist_ok=True)
df_all = pd.concat([df_joseph, df_gabi], ignore_index=True)
df_all.to_csv(combined_path, index=False)

for col in ["g_minus_r_mag", "d_to_t", "g_minus_r_err_mag", "d_to_t_err"]:
    if col in df_all.columns:
        df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

valid = df_all[
    np.isfinite(df_all["d_to_t"]) & np.isfinite(df_all["g_minus_r_mag"])
].copy()
j_sub = valid[valid["observer"].str.lower() != "gabi"].copy()
g_sub = valid[valid["observer"].str.lower() == "gabi"].copy()

r_pear, p_pear = stats.pearsonr(valid["g_minus_r_mag"], valid["d_to_t"])
r_spear, p_spear = stats.spearmanr(valid["g_minus_r_mag"], valid["d_to_t"])
print(
    f"Combined N={len(valid)} (Joseph={len(j_sub)}, Gabi={len(g_sub)}) | "
    f"Pearson r={r_pear:.3f} (p={p_pear:.3g}) | Spearman rho={r_spear:.3f} (p={p_spear:.3g})"
)

# 3. Plot combined D/T (and right-axis B/T) vs. (g - r)
fig, ax = plt.subplots(figsize=(9.0, 6.0), dpi=160)
ax_bt = ax.twinx()

x_all = valid["g_minus_r_mag"].to_numpy(dtype=float)
x_min = max(0.30, np.nanmin(x_all) - 0.05)
x_max = max(1.45, np.nanmax(x_all) + 0.08)

# Optical (g - r) color regime bands
gv_low, gv_high = 0.60, 0.75
ax.axvspan(
    x_min,
    gv_low,
    color="#2563eb",
    alpha=0.06,
    label=f"Bluer / Blue-cloud regime ($(g-r) < {gv_low:.2f}$)",
)
ax.axvspan(
    gv_low,
    gv_high,
    color="#10b981",
    alpha=0.08,
    label=f"Optical Green Valley band (${gv_low:.2f} < g-r < {gv_high:.2f}$)",
)
ax.axvspan(
    gv_high,
    x_max,
    color="#dc2626",
    alpha=0.06,
    label=f"Redder / Red-sequence regime ($(g-r) > {gv_high:.2f}$)",
)

# Combined linear trend
slope, intercept = np.polyfit(valid["g_minus_r_mag"], valid["d_to_t"], 1)
x_grid = np.linspace(x_min, x_max, 250)
ax.plot(
    x_grid,
    np.clip(slope * x_grid + intercept, 0.0, 1.0),
    linestyle="--",
    linewidth=1.6,
    color="#1e293b",
    alpha=0.85,
    zorder=3,
    label=f"Combined linear fit (N={len(valid)}, $r={r_pear:.2f}$, $\\rho={r_spear:.2f}$)",
)

# Joseph's sample with error bars
ax.errorbar(
    j_sub["g_minus_r_mag"],
    j_sub["d_to_t"],
    xerr=j_sub["g_minus_r_err_mag"] if "g_minus_r_err_mag" in j_sub else None,
    yerr=j_sub["d_to_t_err"] if "d_to_t_err" in j_sub else None,
    fmt="o",
    markersize=7.5,
    markerfacecolor="#f97316",
    markeredgecolor="#0f172a",
    markeredgewidth=1.1,
    ecolor="#475569",
    elinewidth=1.1,
    capsize=2.5,
    zorder=4,
    label=f"Joseph's Sample (N={len(j_sub)})",
)

# Gabi's extracted plot points
ax.scatter(
    g_sub["g_minus_r_mag"],
    g_sub["d_to_t"],
    marker="^",
    s=72,
    facecolor="#38bdf8",
    edgecolor="#0f172a",
    linewidth=1.1,
    zorder=5,
    label=f"Gabi's Plots (N={len(g_sub)})",
)

# Annotate key targets
highlight_names = {
    "NGC 315",
    "LEDA 2206752",
    "NGC 3613",
    "NGC 5614",
    "IC 2527",
    "NGC 5579",
    "NGC 3855",
    "MCG+07-28-057",
    "SDSS J133812.89+424937.4",
    "NGC 2441",
    "NGC 2742",
    "NGC 3780",
    "NGC 4185",
    "NGC 5154",
    "NGC 5341",
}
for _, row in valid.iterrows():
    if row["galaxy_name"] in highlight_names:
        dy = 5 if row["d_to_t"] < 0.90 else -12
        ax.annotate(
            row["galaxy_name"],
            (row["g_minus_r_mag"], row["d_to_t"]),
            textcoords="offset points",
            xytext=(5, dy),
            fontsize=7.2,
            color="#0f172a",
            alpha=0.92,
        )

y_lo, y_hi = -0.05, 1.05
ax.set_ylim(y_lo, y_hi)
ax_bt.set_ylim(1.0 - y_lo, 1.0 - y_hi)
ax.set_xlim(x_min, x_max)

ax.set_xlabel(r"Integrated Color $(g - r)$ [mag]", fontsize=11)
ax.set_ylabel(r"Disk-to-Total Ratio $D/T$", fontsize=11, color="#0f172a")
ax_bt.set_ylabel(r"Bulge-to-Total Ratio $B/T = 1 - D/T$", fontsize=11, color="#334155")
ax.set_title(
    r"Structural $D/T$ (and $B/T$) vs. Optical Color $(g - r)$ — Combined Sample",
    fontsize=12,
    fontweight="bold",
)
ax.grid(True, linestyle=":", alpha=0.45)
h1, l1 = ax.get_legend_handles_labels()
ax.legend(h1, l1, loc="lower left", fontsize=7.6, framealpha=0.93)

plt.tight_layout()
plt.savefig("dt_bt_vs_g_minus_r_combined.png", dpi=200)
