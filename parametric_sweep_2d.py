"""
======================
2-D Parametric Sweep Framework for DEM Granular Packing Simulations.

Performs a grid search over:
    f_shape  : fraction of ellipses         in [0, 1]
    f_size   : fraction of small particles  in [0, 1]

to find the optimal mixture of particle shapes and sizes that maximises
the packing fraction phi.

Architecture
------------
[Physics Engine]   : granular_packing_poc  (imported unchanged)
[SweepController]  : manages 2-D grid + M-fold statistical averaging (this file)
[Data / Plotting]  : pandas DataFrame + matplotlib 2-D heatmap (this file)

Particle Type Taxonomy
----------------------
  Type 1 -- Large Circle  : a = b = R_large
  Type 2 -- Large Ellipse : a = R_large * sqrt(aspect),  b = R_large / sqrt(aspect)
  Type 3 -- Small Circle  : a = b = R_small
  Type 4 -- Small Ellipse : a = R_small * sqrt(aspect),  b = R_small / sqrt(aspect)

Constant-area constraint: for every ellipse,  a * b = r^2  (identical to the
original engine's convention, so all comparisons are area-normalised).

Outputs
-------
    sweep2d_results.csv   -- tidy DataFrame (one row per grid point)
    sweep2d_heatmap.png   -- 2-D heatmap with global-maximum star marker
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, replace
from typing import List

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import granular_packing_poc as _gp
from granular_packing_poc import SimParams, packing_fraction


# 1. SweepConfig -- all tunable parameters for the 2-D sweep grid.

@dataclass
class SweepConfig:
    """
    All tunable parameters for the 2-D sweep grid.

    Attributes
    ----------
    n_f_shape : int
        Number of evenly-spaced grid points along the f_shape axis in [0, 1].
    n_f_size : int
        Number of evenly-spaced grid points along the f_size axis in [0, 1].
    n_runs : int
        Number of independent seeds (M) to average per grid point.
    size_ratio : float
        R_small / R_large. Controls the degree of size polydispersity.
        0.0 -> infinitesimally small particles;  1.0 -> monodisperse.
    base_seed : int
        Seed for the master RNG that generates all per-run seeds.
    csv_name : str
        Filename for the output CSV (written to the same directory as this file).
    png_name : str
        Filename for the output heatmap PNG.
    """
    n_f_shape:  int   = 6
    n_f_size:   int   = 6
    n_runs:     int   = 5
    size_ratio: float = 0.5       # R_small = 0.5 * R_large by default
    base_seed:  int   = 42
    csv_name:   str   = "sweep2d_results.csv"
    png_name:   str   = "sweep2d_heatmap.png"


# 2. Custom particle initialiser for 4-type mixtures (shape x size)

def _make_2d_mixture_init(
    f_shape:    float,
    f_size:     float,
    size_ratio: float,
    seed:       int,
):
    """
    Factory that returns a drop-in replacement for ``gp.initialize_particles``
    capable of generating a 4-type (shape x size) mixture.

    The returned callable has the *exact same* signature as the original:
        (params: SimParams, is_ellipse: bool) -> (pos, vel, theta, omega, a, b)

    The ``is_ellipse`` argument is intentionally ignored; type assignment is
    driven solely by independent Bernoulli draws on f_shape and f_size.

    Particle type assignment (independent draws per particle):
        is_small   ~ Bernoulli(f_size)    -> True : small,   False : large
        is_ellipse ~ Bernoulli(f_shape)   -> True : ellipse, False : circle

    Semi-axes with constant-area constraint  (a * b = r^2  for all types):
        Circle  : a = b = r
        Ellipse : a = r * sqrt(aspect),  b = r / sqrt(aspect)
    """
    def _init(params: SimParams, _is_ellipse: bool):
        rng     = np.random.default_rng(seed)
        n       = params.n_particles
        R_large = params.particle_radius
        R_small = R_large * size_ratio
        scale   = math.sqrt(params.aspect_ratio)   # sqrt(alpha)

        # Independent Bernoulli draws -- fully vectorised.
        is_small   = rng.random(n) < f_size    # True -> small particle
        is_ellipse = rng.random(n) < f_shape   # True -> ellipse

        # Base radius for each particle.
        r = np.where(is_small, R_small, R_large)

        # Semi-axes (constant-area constraint: a * b = r^2 always holds).
        #   Circle  : a = b = r         -> a*b = r^2  (trivially)
        #   Ellipse : a = r*scale,  b = r/scale  -> a*b = r^2  (verified)
        a = np.where(is_ellipse, r * scale, r)   # major semi-axis
        b = np.where(is_ellipse, r / scale, r)   # minor semi-axis

        theta   = rng.uniform(0.0, 2.0 * math.pi, size=n)
        omega   = np.zeros(n)
        r_bound = np.maximum(a, b)   # bounding-circle radius for placement

        total_area = math.pi * np.sum(a * b)
        r_start    = 3.0 * math.sqrt(total_area / math.pi)

        pos = np.zeros((n, 2))
        vel = np.zeros((n, 2))

        # Sequential non-overlapping placement (O(N^2) per call).
        # NOTE -- Spatial Hash Grid optimisation: for large N this loop is the
        # dominant bottleneck. A hash grid partitions the placement domain into
        # cells of width 2 * max(r_bound). Each new candidate then only needs
        # to query the 3x3 surrounding cells rather than all i < current,
        # reducing average complexity from O(N^2) to O(N).
        for i in range(n):
            candidate = np.zeros(2)
            for _ in range(4_000):
                u      = rng.random()
                angle  = rng.uniform(0.0, 2.0 * math.pi)
                radius = (r_start - r_bound[i]) * math.sqrt(u)
                candidate = np.array([
                    radius * math.cos(angle),
                    radius * math.sin(angle),
                ])
                if i == 0:
                    pos[i] = candidate
                    break
                d     = pos[:i] - candidate
                dist2 = np.einsum("ij,ij->i", d, d)   # vectorised distance^2
                if np.all(dist2 > (r_bound[:i] + r_bound[i]) ** 2):
                    pos[i] = candidate
                    break
            else:
                pos[i] = candidate   # last-resort fallback: accept wherever it landed

        return pos, vel, theta, omega, a, b

    return _init


# 3. Single run -- monkey-patch the particle initialiser and invoke the original engine

def _run_single(
    base_params: SimParams,
    f_shape:     float,
    f_size:      float,
    size_ratio:  float,
    seed:        int,
) -> float:
    """
    Run one DEM simulation for a single (f_shape, f_size) coordinate.

    The original physics engine is invoked completely unchanged; only the
    particle initialiser is monkey-patched for the duration of this call and
    unconditionally restored afterwards (even on exception).

    Returns
    -------
    float
        Packing fraction phi at the end of the simulation.
    """
    run_params = replace(
        base_params,
        seed=seed,
        show_progress=False,
        record_history=False,
    )

    orig = _gp.initialize_particles
    _gp.initialize_particles = _make_2d_mixture_init(f_shape, f_size, size_ratio, seed)
    try:
        _, _, a, b, shell_a, shell_b, _ = _gp.simulate(run_params, is_ellipse=False)
    finally:
        _gp.initialize_particles = orig   # always restore, even on exception

    return packing_fraction(a, b, shell_a, shell_b)


# 4. SweepController -- manages the 2-D grid and M-fold averaging at each point

class SweepController:
    """
    Manages a 2-D grid search over (f_shape, f_size) in [0,1]^2.

    For each grid point the controller runs ``cfg.n_runs`` independent
    simulations (each with a unique, reproducible seed derived from the
    master RNG) and records the mean packing fraction <phi> and its
    standard error of the mean (SEM).

    Parameters
    ----------
    base_params : SimParams
        Baseline physics parameters shared across all runs.
        ``n_particles``, ``aspect_ratio``, ``particle_radius``, and all
        force constants are taken from here.
    cfg : SweepConfig
        Grid resolution, number of repetitions per point, and I/O options.
    """

    def __init__(self, base_params: SimParams, cfg: SweepConfig) -> None:
        self.base_params  = base_params
        self.cfg          = cfg
        self.f_shape_grid = np.linspace(0.0, 1.0, cfg.n_f_shape)
        self.f_size_grid  = np.linspace(0.0, 1.0, cfg.n_f_size)

        # Pre-draw all seeds deterministically from a single master RNG.
        # Shape: (n_grid_points, n_runs)
        n_grid      = cfg.n_f_shape * cfg.n_f_size
        master_rng  = np.random.default_rng(cfg.base_seed)
        self._seeds = master_rng.integers(0, 2**31, size=(n_grid, cfg.n_runs))

    # -------------------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        """
        Execute the full 2-D parametric sweep in parallel.

        All (grid_point x run) tasks are dispatched to a process pool so that
        CPU-bound DEM simulations run concurrently.  Each worker process gets
        its own import of the physics engine, making monkey-patching of
        ``gp.initialize_particles`` race-condition-free.

        Returns
        -------
        pd.DataFrame
            Columns: ``f_shape``, ``f_size``, ``mean_phi``, ``sem_phi``.
            One row per grid point; row order follows f_shape-major iteration.
        """
        M       = self.cfg.n_runs
        n_pts   = self.cfg.n_f_shape * self.cfg.n_f_size
        n_total = n_pts * M

        try:
            from tqdm import tqdm
            pbar = tqdm(total=n_total, desc="2-D sweep", unit="sim")
        except ImportError:
            pbar = None
            print("tip: pip install tqdm  for a live progress bar\n")

        # Build flat task list: (grid_idx, run_idx, f_shape, f_size, seed)
        tasks: List[tuple] = []
        grid_idx = 0
        for f_shape in self.f_shape_grid:
            for f_size in self.f_size_grid:
                for run_idx in range(M):
                    seed = int(self._seeds[grid_idx, run_idx])
                    tasks.append((grid_idx, run_idx, float(f_shape), float(f_size), seed))
                grid_idx += 1

        # Pre-allocate: results[grid_idx][run_idx] = phi
        results: List[List[float]] = [[0.0] * M for _ in range(n_pts)]

        with ProcessPoolExecutor() as executor:
            future_map = {
                executor.submit(
                    _run_single,
                    self.base_params,
                    f_shape, f_size,
                    self.cfg.size_ratio,
                    seed,
                ): (g_idx, r_idx)
                for g_idx, r_idx, f_shape, f_size, seed in tasks
            }
            for future in as_completed(future_map):
                g_idx, r_idx = future_map[future]
                results[g_idx][r_idx] = future.result()
                if pbar is not None:
                    pbar.update(1)

        if pbar is not None:
            pbar.close()

        records: List[dict] = []
        grid_idx = 0
        for f_shape in self.f_shape_grid:
            for f_size in self.f_size_grid:
                phi_arr  = np.asarray(results[grid_idx])
                mean_phi = float(phi_arr.mean())
                sem_phi  = (
                    float(phi_arr.std(ddof=1) / math.sqrt(M))
                    if M > 1 else 0.0
                )
                records.append({
                    "f_shape":  float(f_shape),
                    "f_size":   float(f_size),
                    "mean_phi": mean_phi,
                    "sem_phi":  sem_phi,
                })
                grid_idx += 1

        return pd.DataFrame(records)

    # -------------------------------------------------------------------------
    def save_csv(self, df: pd.DataFrame) -> str:
        """Write *df* to ``cfg.csv_name`` (in the script directory) and return the path."""
        path = os.path.join(_HERE, self.cfg.csv_name)
        df.to_csv(path, index=False)
        print(f"Data   saved  ->  {path}")
        return path


# 5. Visualisation -- 2-D Heatmap + Contour

def plot_2d_heatmap(
    df:          pd.DataFrame,
    cfg:         SweepConfig,
    base_params: SimParams,
) -> plt.Figure:
    """
    Render a publication-quality 2-D heatmap + contour overlay of the
    packing-fraction landscape and save it to ``cfg.png_name``.

    Axes
    ----
    X -- f_shape   (fraction of ellipses)
    Y -- f_size    (fraction of small particles)
    Z -- <phi>     (mean packing fraction, colour-coded by 'plasma' colormap)

    A white star marks the global maximum; its (f_shape*, f_size*) coordinates
    and phi_max +/- SEM value are displayed in the legend.

    Parameters
    ----------
    df          : output of SweepController.run()
    cfg         : SweepConfig used for the sweep
    base_params : SimParams used for the sweep (for title annotation)

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt.rcParams.update({
        "font.family":      "serif",
        "font.size":        12,
        "axes.labelsize":   13,
        "axes.titlesize":   13,
        "xtick.labelsize":  11,
        "ytick.labelsize":  11,
        "figure.dpi":       150,
    })

    # Pivot the tidy DataFrame to a regular (n_f_size x n_f_shape) grid.
    pivot  = df.pivot(index="f_size", columns="f_shape", values="mean_phi")
    X_vals = pivot.columns.values.astype(float)   # shape: (n_f_shape,)
    Y_vals = pivot.index.values.astype(float)      # shape: (n_f_size,)
    Z      = pivot.values                          # shape: (n_f_size, n_f_shape)
    X, Y   = np.meshgrid(X_vals, Y_vals)

    # Gaussian-smoothed surface for contour lines (raw Z kept for pcolormesh).
    try:
        from scipy.ndimage import gaussian_filter
        Z_smooth = gaussian_filter(Z, sigma=0.8)
    except ImportError:
        Z_smooth = Z   # fallback: no smoothing

    # Locate the global maximum.
    opt_idx    = int(df["mean_phi"].idxmax())
    opt_row    = df.iloc[opt_idx]
    fs_star    = float(opt_row["f_shape"])
    fz_star    = float(opt_row["f_size"])
    phi_max    = float(opt_row["mean_phi"])
    sem_at_max = float(opt_row["sem_phi"])

    # ---- Figure ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))

    # Filled pcolormesh heatmap.
    pcm = ax.pcolormesh(
        X, Y, Z,
        shading="nearest",
        cmap="plasma",
        vmin=float(Z.min()),
        vmax=float(Z.max()),
    )

    # Contour iso-phi lines overlay (skip gracefully if landscape is flat).
    z_min, z_max = float(Z.min()), float(Z.max())
    if z_max > z_min + 1.0e-6:
        levels = np.linspace(z_min, z_max, 9)[1:-1]   # 7 interior iso-lines
        try:
            ct = ax.contour(
                X, Y, Z_smooth,
                levels=levels,
                colors="white",
                linewidths=0.8,
                alpha=0.55,
            )
            ax.clabel(ct, inline=True, fontsize=8, fmt="%.4f")
        except Exception:
            pass   # degenerate landscape: silently skip contours

    # Colour bar.
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label(r"Mean Packing Fraction $\langle\phi\rangle$", fontsize=12)
    cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))

    # Global maximum marker + legend entry.
    ax.plot(
        fs_star, fz_star,
        marker="*", markersize=20,
        color="white", markeredgecolor="black", markeredgewidth=0.9,
        zorder=5,
        label=(
            rf"$\phi_{{\max}} = {phi_max:.4f} \pm {sem_at_max:.4f}$"
            "\n"
            rf"$(f_{{shape}}^*,\,f_{{size}}^*)"
            rf" = ({fs_star:.2f},\,{fz_star:.2f})$"
        ),
    )

    ax.legend(
        loc="upper right",
        fontsize=9,
        framealpha=0.78,
        edgecolor="#cccccc",
    )

    # Axis labels and title.
    ax.set_xlabel(r"$f_{\mathrm{shape}}$  (fraction of ellipses)", fontsize=13)
    ax.set_ylabel(r"$f_{\mathrm{size}}$  (fraction of small particles)", fontsize=13)
    mono_note = (
        "\n(monodisperse: $f_{\\mathrm{size}}$ is degenerate — noise floor only)"
        if cfg.size_ratio >= 0.99 else ""
    )
    ax.set_title(
        rf"2-D Packing Fraction Landscape  "
        rf"($N={base_params.n_particles},\;"
        rf"\alpha={base_params.aspect_ratio:.1f},\;"
        rf"r_s/r_l={cfg.size_ratio:.2f}$)"
        + mono_note,
        fontsize=13,
    )

    # Ticks aligned with grid values.
    ax.set_xticks(X_vals)
    ax.set_yticks(Y_vals)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    fig.tight_layout()

    out_path = os.path.join(_HERE, cfg.png_name)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved  ->  {out_path}")
    return fig


# 6. Driver Code - execute the sweep and visualise the results

def main() -> None:
    # ---- Physics parameters --------------------------------------------------
    # Identical force constants to parametric_sweep.py for fair comparison.
    # A circular container is used so the boundary imposes no orientational bias.
    base_params = SimParams(
        n_particles     = 80,
        aspect_ratio    = 1.6,       # sqrt(1.6) ~ 1.265  ->  a/b ~ 1.60
        particle_radius = 0.5,       # R_large = 0.5  =>  R_small = 0.25 (size_ratio=0.5)
        shell_shape     = "circle",
        dt              = 1.0e-3,
        shrink_steps    = 6_000,
        relax_steps     = 4_000,
        show_progress   = False,
        record_history  = False,
        target_phi      = 0.92,
        k_n             = 2.0e3,
        gamma_n         = 20.0,
        gamma_t         = 10.0,
        k_wall          = 2.0e4,
        gamma_wall      = 40.0,
        global_drag     = 1.0,
    )

    # ---- Sweep configuration -------------------------------------------------
    sweep_cfg = SweepConfig(
        n_f_shape  = 11,    # f_shape in 11 evenly-spaced points in [0, 1]
        n_f_size   = 11,    # f_size  in 11 evenly-spaced points in [0, 1]
        n_runs     = 25,    # M = 25 independent seeds per grid point
        size_ratio = 0.5,   # R_small = 0.5 * R_large
        base_seed  = 42,
    )

    n_total = sweep_cfg.n_f_shape * sweep_cfg.n_f_size * sweep_cfg.n_runs
    print(
        f"2-D Parametric Sweep\n"
        f"  Grid      : {sweep_cfg.n_f_shape} x {sweep_cfg.n_f_size}"
        f" = {sweep_cfg.n_f_shape * sweep_cfg.n_f_size} grid points\n"
        f"  Runs/pt   : {sweep_cfg.n_runs}  (M-fold average)\n"
        f"  Total     : {n_total} simulations\n"
        f"  N         : {base_params.n_particles} particles  (constant)\n"
        f"  Aspect    : {base_params.aspect_ratio}"
        f"  |  R_small/R_large = {sweep_cfg.size_ratio}\n"
        f"  Shell     : {base_params.shell_shape}\n"
    )

    controller = SweepController(base_params, sweep_cfg)
    df = controller.run()

    # ---- Summary table -------------------------------------------------------
    print("\n=== 2-D Sweep Results ===")
    with pd.option_context("display.float_format", "{:.5f}".format):
        print(df.to_string(index=False))

    opt = df.loc[df["mean_phi"].idxmax()]
    print(
        f"\nGlobal Optimum\n"
        f"  f_shape*  = {opt['f_shape']:.2f}   (fraction of ellipses)\n"
        f"  f_size*   = {opt['f_size']:.2f}   (fraction of small particles)\n"
        f"  phi_max   = {opt['mean_phi']:.5f}  +/-  {opt['sem_phi']:.5f}\n"
    )

    # ---- Save and visualise --------------------------------------------------
    controller.save_csv(df)
    plot_2d_heatmap(df, sweep_cfg, base_params)
    plt.show()


if __name__ == "__main__":
    main()
