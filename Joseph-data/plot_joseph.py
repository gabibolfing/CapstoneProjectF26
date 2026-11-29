import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# 1. Load photometry catalog CSV
df = pd.read_csv("outputs/photometry_joseph.csv")

# Enforce D/T = 0.0 when fit_model == "single_sersic"
is_single = df["fit_model"].astype(str).str.lower() == "single_sersic"
df.loc[is_single, "d_to_t"] = 0.0
df.loc[is_single, "d_to_t_err"] = 0.0

# Filter valid rows
mask = np.isfinite(df["d_to_t"]) & np.isfinite(df["g_minus_r_mag"])
sub = df[mask].copy()

x = sub["g_minus_r_mag"].to_numpy(dtype=float)
y = sub["d_to_t"].to_numpy(dtype=float)
xerr = (
    sub["g_minus_r_err_mag"].to_numpy(dtype=float)
    if "g_minus_r_err_mag" in sub
    else None
)
yerr = sub["d_to_t_err"].to_numpy(dtype=float) if "d_to_t_err" in sub else None

# Correlations for Joseph's sample
r_pear, p_pear = stats.pearsonr(x, y)
r_spear, p_spear = stats.spearmanr(x, y)
print(
    f"N = {len(sub)} | Pearson r = {r_pear:.3f} (p={p_pear:.3g}) | Spearman rho = {r_spear:.3f} (p={p_spear:.3g})"
)

# 2. Figure with twin B/T axis on the right
fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=160)
ax_bt = ax.twinx()

x_min = max(0.30, np.nanmin(x) - 0.06)
x_max = max(1.45, np.nanmax(x) + 0.08)

# Literature-grounded optical (g - r) regime bands (~0.60-0.75 mag green valley window)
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

# Sample OLS linear fit (clipped to physical [0, 1] D/T domain)
slope, intercept = np.polyfit(x, y, 1)
x_grid = np.linspace(x_min, x_max, 250)
y_fit = np.clip(slope * x_grid + intercept, 0.0, 1.0)
ax.plot(
    x_grid,
    y_fit,
    linestyle="--",
    linewidth=1.7,
    color="#1e293b",
    alpha=0.88,
    zorder=3,
    label=f"Sample linear fit ($r={r_pear:.2f}$, $\\rho={r_spear:.2f}$)",
)

# Primary data points with error bars
ax.errorbar(
    x,
    y,
    xerr=xerr,
    yerr=yerr,
    fmt="o",
    markersize=7.5,
    markerfacecolor="#f97316",
    markeredgecolor="#0f172a",
    markeredgewidth=1.1,
    ecolor="#475569",
    elinewidth=1.1,
    capsize=2.5,
    zorder=4,
    label="Joseph's Sample Galaxies",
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
}
for _, row in sub.iterrows():
    if row["galaxy_name"] in highlight_names:
        ax.annotate(
            row["galaxy_name"],
            (row["g_minus_r_mag"], row["d_to_t"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
            color="#0f172a",
            alpha=0.92,
        )

# Left axis (D/T) and right axis (B/T = 1 - D/T) aligned on [-0.05, 1.05]
y_lo, y_hi = -0.05, 1.05
ax.set_ylim(y_lo, y_hi)
ax_bt.set_ylim(1.0 - y_lo, 1.0 - y_hi)

ax.set_xlim(x_min, x_max)
ax.set_xlabel(r"Integrated Color $(g - r)$ [mag]", fontsize=11)
ax.set_ylabel(r"Disk-to-Total Ratio $D/T$", fontsize=11, color="#0f172a")
ax_bt.set_ylabel(r"Bulge-to-Total Ratio $B/T = 1 - D/T$", fontsize=11, color="#334155")
ax.set_title(
    r"Structural $D/T$ (and $B/T$) vs. Optical Color $(g - r)$ — Joseph's Sample",
    fontsize=12,
    fontweight="bold",
)

ax.grid(True, linestyle=":", alpha=0.45)

# Combine legends cleanly
h1, l1 = ax.get_legend_handles_labels()
ax.legend(h1, l1, loc="lower left", fontsize=7.8, framealpha=0.93)

plt.tight_layout()
plt.savefig("dt_bt_vs_g_minus_r_joseph.png", dpi=200)
