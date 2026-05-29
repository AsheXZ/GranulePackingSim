"""
plot_realistic_window.py
========================
Re-plots the phi heatmap from sweep2d_energy_damp_results.csv and overlays
a shaded rectangle showing the 'realistic' parameter window, with separate
markers for the global and within-window optima.

Realistic window (adjust as needed):
    f_shape in [SHAPE_LO, SHAPE_HI]  --  fraction of ellipses
    f_size  in [SIZE_LO,  SIZE_HI ]  --  fraction of small particles
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Realistic window bounds  (edit these)
# ---------------------------------------------------------------------------
SHAPE_LO, SHAPE_HI = 0.0, 0.5   # f_shape
SIZE_LO,  SIZE_HI  = 0.2, 0.7   # f_size

CSV  = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "sweep2d_energy_damp_results.csv")
OUT  = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "realistic_window.png")

# ---------------------------------------------------------------------------
# Load data and pivot
# ---------------------------------------------------------------------------
df = pd.read_csv(CSV)

pivot = df.pivot(index="f_size", columns="f_shape", values="mean_phi")
X_vals = pivot.columns.values.astype(float)
Y_vals = pivot.index.values.astype(float)
Z      = pivot.values
X, Y   = np.meshgrid(X_vals, Y_vals)

dx = float(X_vals[1] - X_vals[0]) if len(X_vals) > 1 else 0.1
dy = float(Y_vals[1] - Y_vals[0]) if len(Y_vals) > 1 else 0.1

# ---------------------------------------------------------------------------
# Optima
# ---------------------------------------------------------------------------
global_row  = df.loc[df["mean_phi"].idxmax()]

in_window   = df[
    df["f_shape"].between(SHAPE_LO, SHAPE_HI) &
    df["f_size" ].between(SIZE_LO,  SIZE_HI )
]
window_row  = in_window.loc[in_window["mean_phi"].idxmax()]

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.family": "serif", "font.size": 11,
                      "axes.labelsize": 12, "figure.dpi": 150})

fig, ax = plt.subplots(figsize=(8, 6))

pcm = ax.pcolormesh(X, Y, Z, shading="nearest", cmap="plasma",
                    vmin=Z.min(), vmax=Z.max())
cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
cbar.set_label(r"Mean packing fraction $\langle\phi\rangle$")
cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

# Realistic window rectangle
rect = mpatches.FancyBboxPatch(
    (SHAPE_LO - dx / 2, SIZE_LO - dy / 2),
    (SHAPE_HI - SHAPE_LO) + dx,
    (SIZE_HI  - SIZE_LO ) + dy,
    boxstyle="square,pad=0",
    linewidth=2.0,
    edgecolor="lime",
    facecolor="lime",
    alpha=0.12,
    zorder=3,
)
ax.add_patch(rect)
rect_border = mpatches.FancyBboxPatch(
    (SHAPE_LO - dx / 2, SIZE_LO - dy / 2),
    (SHAPE_HI - SHAPE_LO) + dx,
    (SIZE_HI  - SIZE_LO ) + dy,
    boxstyle="square,pad=0",
    linewidth=2.0,
    edgecolor="lime",
    facecolor="none",
    zorder=4,
)
ax.add_patch(rect_border)

# Global optimum (star)
star, = ax.plot(
    global_row["f_shape"], global_row["f_size"],
    marker="*", markersize=18, color="white",
    markeredgecolor="black", markeredgewidth=0.8,
    zorder=6,
    label=(rf"Global $\phi_\max={global_row['mean_phi']:.4f}\pm{global_row['sem_phi']:.4f}$"
           "\n"
           rf"$(f_s^*,f_z^*)=({global_row['f_shape']:.2f},{global_row['f_size']:.2f})$"),
)

# Within-window optimum (diamond)
diamond, = ax.plot(
    window_row["f_shape"], window_row["f_size"],
    marker="D", markersize=10, color="lime",
    markeredgecolor="black", markeredgewidth=0.8,
    zorder=6,
    label=(rf"Window $\phi_\max={window_row['mean_phi']:.4f}\pm{window_row['sem_phi']:.4f}$"
           "\n"
           rf"$(f_s^*,f_z^*)=({window_row['f_shape']:.2f},{window_row['f_size']:.2f})$"),
)

# Window boundary proxy for legend
window_proxy = mpatches.Patch(
    facecolor="lime", alpha=0.4, edgecolor="lime", linewidth=1.5,
    label=(rf"Realistic window  "
           rf"$f_\mathrm{{shape}}\in[{SHAPE_LO},{SHAPE_HI}]$,"
           "\n"
           rf"$f_\mathrm{{size}}\in[{SIZE_LO},{SIZE_HI}]$"),
)

ax.legend(handles=[star, diamond, window_proxy],
          loc="upper right", fontsize=8.5, framealpha=0.82, edgecolor="#aaa")

ax.set_xlabel(r"$f_{\mathrm{shape}}$  (fraction of ellipses)")
ax.set_ylabel(r"$f_{\mathrm{size}}$  (fraction of small particles)")
ax.set_title(r"$\langle\phi\rangle$ heatmap with realistic mixture window")
ax.set_xticks(X_vals)
ax.set_yticks(Y_vals)
ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

fig.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved -> {OUT}")
plt.show()
