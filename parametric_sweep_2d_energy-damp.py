"""
parametric_sweep_2d_energy.py
==============================
Extension of the 2-D Parametric Sweep Framework with an Elastic Energy
Contour Overlay.

For every (f_shape, f_size) grid point the sweep computes and averages two
observables over M independent runs:

    <phi>  -- mean packing fraction         (rendered as 'plasma' pcolormesh)
    <E>    -- mean total elastic energy at the jammed state
              (rendered as white iso-E contour lines overlaid on the heatmap)

Energy definition (jammed-state contacts only)
----------------------------------------------
    E_total = sum_{contacts}  0.5 * k_n * delta_ij^2

where  delta_ij = s_i + s_j - d_ij > 0  is the inter-particle overlap,
s_i / s_j are the support radii of particles i and j along the contact
normal (same approximation as the physics engine), and d_ij is the
centre-to-centre separation.  The energy is evaluated **once**, on the
final jammed state returned by gp.simulate -- not during the shrink phase.

Architecture
------------
[Physics Engine]     : granular_packing_poc  (imported unchanged)
[Energy Calculator]  : _compute_elastic_energy()  -- post-processes final state
[SweepController]    : 2-D grid  +  M-fold averaging of both phi and E
[Data / Plotting]    : pandas DataFrame  +  dual-layer matplotlib figure

DataFrame schema
----------------
    f_shape, f_size, mean_phi, sem_phi, mean_energy, sem_energy

Outputs
-------
    sweep2d_energy_damp_results.csv   -- tidy DataFrame (one row per grid point)
    sweep2d_energy_damp_heatmap.png   -- phi heatmap  +  E contour overlay
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, replace
from typing import List, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import granular_packing_poc as _gp
from granular_packing_poc import SimParams, packing_fraction, support_radius_from_trig


# =============================================================================
# 1.  Sweep Configuration
# =============================================================================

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
    size_ratio: float = 0.5
    base_seed:  int   = 42
    csv_name:   str   = "sweep2d_energy_damp_results.csv"
    png_name:   str   = "sweep2d_energy_damp_heatmap.png"


# =============================================================================
# 2.  Elastic Energy Calculator
# =============================================================================

def _compute_elastic_energy(
    pos:   np.ndarray,
    theta: np.ndarray,
    a:     np.ndarray,
    b:     np.ndarray,
    k_n:   float,
) -> float:
    """
    Compute the total elastic potential energy stored in all active contact
    springs at the final (jammed) state of the simulation.

        E_total = sum_{contacts}  0.5 * k_n * delta_ij^2

    where delta_ij = s_i + s_j - d_ij > 0 is the inter-particle overlap,
    s_i / s_j are the support radii along the contact normal (using the same
    scaled-coordinate approximation as the physics engine), and d_ij is the
    centre-to-centre distance.

    The calculation is fully vectorised over all N*(N-1)/2 pairs; inactive
    pairs (delta_ij <= 0) contribute zero energy.

    Parameters
    ----------
    pos, theta, a, b : final-state arrays returned by gp.simulate.
    k_n              : normal spring constant (SimParams.k_n).

    Returns
    -------
    float
        Total elastic energy in units of [k_n * length^2].
    """
    n = pos.shape[0]
    if n < 2:
        return 0.0

    i_idx, j_idx = np.triu_indices(n, k=1)

    c = np.cos(theta)
    s = np.sin(theta)

    # Centre-to-centre vectors and unit normals.
    dx   = pos[j_idx] - pos[i_idx]
    dist = np.linalg.norm(dx, axis=1) + 1.0e-12
    n_ij = dx / dist[:, None]

    # Support radii using the same approximation as the physics engine.
    s_i = support_radius_from_trig(a[i_idx], b[i_idx], c[i_idx], s[i_idx],  n_ij)
    s_j = support_radius_from_trig(a[j_idx], b[j_idx], c[j_idx], s[j_idx], -n_ij)

    overlap = s_i + s_j - dist          # positive -> contact
    active  = overlap > 0.0

    # E = sum_contacts  0.5 * k_n * delta^2  (vectorised over all active pairs)
    return float(0.5 * k_n * np.sum(overlap[active] ** 2))


# =============================================================================
# 3.  2-D Mixture Initialiser
# =============================================================================

def _make_2d_mixture_init(
    f_shape:    float,
    f_size:     float,
    size_ratio: float,
    seed:       int,
):
    """
    Factory returning a drop-in replacement for gp.initialize_particles that
    generates a 4-type (shape x size) mixture.

    Particle type assignment (independent Bernoulli draws per particle):
        is_small   ~ Bernoulli(f_size)    -> True : small,   False : large
        is_ellipse ~ Bernoulli(f_shape)   -> True : ellipse, False : circle

    Constant-area constraint (a * b = r^2 for all types):
        Circle  : a = b = r
        Ellipse : a = r * sqrt(aspect),  b = r / sqrt(aspect)
    """
    def _init(params: SimParams, _is_ellipse: bool):
        rng     = np.random.default_rng(seed)
        n       = params.n_particles
        R_large = params.particle_radius
        R_small = R_large * size_ratio
        scale   = math.sqrt(params.aspect_ratio)

        is_small   = rng.random(n) < f_size    # True -> small
        is_ellipse = rng.random(n) < f_shape   # True -> ellipse

        r = np.where(is_small, R_small, R_large)
        a = np.where(is_ellipse, r * scale, r)
        b = np.where(is_ellipse, r / scale, r)

        theta   = rng.uniform(0.0, 2.0 * math.pi, size=n)
        omega   = np.zeros(n)
        r_bound = np.maximum(a, b)

        total_area = math.pi * np.sum(a * b)
        r_start    = 3.0 * math.sqrt(total_area / math.pi)

        pos = np.zeros((n, 2))
        vel = np.zeros((n, 2))

        # Sequential non-overlapping placement (O(N^2)).
        # NOTE -- Spatial Hash Grid: for large N, partition the placement domain
        # into cells of width 2 * max(r_bound) and only query the 3x3 surrounding
        # cells per candidate, reducing cost from O(N^2) to O(N) on average.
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
                dist2 = np.einsum("ij,ij->i", d, d)
                if np.all(dist2 > (r_bound[:i] + r_bound[i]) ** 2):
                    pos[i] = candidate
                    break
            else:
                pos[i] = candidate

        return pos, vel, theta, omega, a, b

    return _init


# =============================================================================
# 4.  Single-Run Wrapper  ->  returns (phi, elastic_energy)
# =============================================================================

def _run_single(
    base_params: SimParams,
    f_shape:     float,
    f_size:      float,
    size_ratio:  float,
    seed:        int,
) -> Tuple[float, float]:
    """
    Run one DEM simulation for a single (f_shape, f_size) grid coordinate.

    The physics engine is invoked unchanged; the initialiser is monkey-patched
    only for the duration of this call and unconditionally restored afterwards.

    The elastic energy is evaluated once on the **final jammed state** (the
    pos / theta / a / b arrays returned after the full shrink + relax sequence).

    Returns
    -------
    (phi, energy) : tuple[float, float]
        phi    -- packing fraction of the final state.
        energy -- total elastic energy E_total of the final state.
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
        pos, theta, a, b, shell_a, shell_b, _ = _gp.simulate(run_params, is_ellipse=False)
    finally:
        _gp.initialize_particles = orig   # always restore, even on exception

    phi    = packing_fraction(a, b, shell_a, shell_b)
    energy = _compute_elastic_energy(pos, theta, a, b, run_params.k_n)
    return phi, energy


# =============================================================================
# 5.  SweepController
# =============================================================================

class SweepController:
    """
    Manages a 2-D grid search over (f_shape, f_size) in [0, 1]^2.

    For each grid point the controller runs cfg.n_runs independent simulations
    and records the mean and SEM of both the packing fraction phi and the total
    elastic energy E of the jammed state.

    Parameters
    ----------
    base_params : SimParams
        Baseline physics parameters shared across all runs.
    cfg : SweepConfig
        Grid resolution, number of runs per point, and I/O options.
    """

    def __init__(self, base_params: SimParams, cfg: SweepConfig) -> None:
        self.base_params  = base_params
        self.cfg          = cfg
        self.f_shape_grid = np.linspace(0.0, 1.0, cfg.n_f_shape)
        self.f_size_grid  = np.linspace(0.0, 1.0, cfg.n_f_size)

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
            Columns: f_shape, f_size, mean_phi, sem_phi, mean_energy, sem_energy.
            One row per (f_shape, f_size) grid point.
        """
        M       = self.cfg.n_runs
        n_pts   = self.cfg.n_f_shape * self.cfg.n_f_size
        n_total = n_pts * M

        try:
            from tqdm import tqdm
            pbar = tqdm(total=n_total, desc="2-D energy sweep", unit="sim")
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

        # Pre-allocate: results[grid_idx][run_idx] = (phi, energy)
        results: List[List[Tuple[float, float]]] = [[(0.0, 0.0)] * M for _ in range(n_pts)]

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
                phi_arr = np.asarray([r[0] for r in results[grid_idx]])
                e_arr   = np.asarray([r[1] for r in results[grid_idx]])

                sem_phi    = float(phi_arr.std(ddof=1) / math.sqrt(M)) if M > 1 else 0.0
                sem_energy = float(e_arr.std(ddof=1)   / math.sqrt(M)) if M > 1 else 0.0

                records.append({
                    "f_shape":     float(f_shape),
                    "f_size":      float(f_size),
                    "mean_phi":    float(phi_arr.mean()),
                    "sem_phi":     sem_phi,
                    "mean_energy": float(e_arr.mean()),
                    "sem_energy":  sem_energy,
                })
                grid_idx += 1

        return pd.DataFrame(records)

    # -------------------------------------------------------------------------
    def save_csv(self, df: pd.DataFrame) -> str:
        """Write *df* to cfg.csv_name (in the script directory) and return the path."""
        path = os.path.join(_HERE, self.cfg.csv_name)
        df.to_csv(path, index=False)
        print(f"Data   saved  ->  {path}")
        return path


# =============================================================================
# 6.  Visualisation  --  phi heatmap  +  elastic energy contour overlay
# =============================================================================

def plot_2d_heatmap(
    df:          pd.DataFrame,
    cfg:         SweepConfig,
    base_params: SimParams,
) -> plt.Figure:
    """
    Render a dual-layer figure:

        Base layer   -- 'plasma' pcolormesh of mean packing fraction <phi>.
        Contour layer-- White iso-E contour lines of mean elastic energy <E>,
                        labelled with their numerical values.

    The white star marks the global phi maximum; its coordinates and value are
    shown in the legend alongside a proxy for the energy contour lines.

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
        "axes.titlesize":   12,
        "xtick.labelsize":  11,
        "ytick.labelsize":  11,
        "figure.dpi":       150,
    })

    # Pivot both observables to regular (n_f_size x n_f_shape) grids.
    pivot_phi = df.pivot(index="f_size", columns="f_shape", values="mean_phi")
    pivot_E   = df.pivot(index="f_size", columns="f_shape", values="mean_energy")

    X_vals = pivot_phi.columns.values.astype(float)
    Y_vals = pivot_phi.index.values.astype(float)
    Z_phi  = pivot_phi.values                       # shape: (n_f_size, n_f_shape)
    Z_E    = pivot_E.values
    X, Y   = np.meshgrid(X_vals, Y_vals)

    # Normalise energy by N * k_n * R_large^2 -> dimensionless stored-energy density.
    R_large  = base_params.particle_radius
    E_scale  = base_params.n_particles * base_params.k_n * R_large ** 2
    Z_E_norm = Z_E / E_scale

    # Gaussian-smooth the normalised energy surface for cleaner contour lines.
    try:
        from scipy.ndimage import gaussian_filter
        Z_E_smooth = gaussian_filter(Z_E_norm, sigma=0.8)
    except ImportError:
        Z_E_smooth = Z_E_norm   # fallback: no smoothing

    # Gaussian-smooth phi surface for contour lines (raw Z_phi kept for pcolormesh).
    try:
        from scipy.ndimage import gaussian_filter  # noqa: F811 (may already be imported)
        Z_phi_smooth = gaussian_filter(Z_phi, sigma=0.8)
    except ImportError:
        Z_phi_smooth = Z_phi

    # Locate the global phi maximum.
    opt_idx    = int(df["mean_phi"].idxmax())
    opt_row    = df.iloc[opt_idx]
    fs_star    = float(opt_row["f_shape"])
    fz_star    = float(opt_row["f_size"])
    phi_max    = float(opt_row["mean_phi"])
    sem_at_max = float(opt_row["sem_phi"])

    # ---- Figure ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))

    # Base layer: packing fraction heatmap.
    pcm = ax.pcolormesh(
        X, Y, Z_phi,
        shading="nearest",
        cmap="plasma",
        vmin=float(Z_phi.min()),
        vmax=float(Z_phi.max()),
    )

    # Contour layer: elastic energy iso-lines.
    e_min, e_max = float(Z_E_smooth.min()), float(Z_E_smooth.max())
    if e_max > e_min + 1.0e-9:
        e_levels = np.linspace(e_min, e_max, 9)[1:-1]   # 7 interior levels
        try:
            ct = ax.contour(
                X, Y, Z_E_smooth,
                levels=e_levels,
                colors="white",
                linewidths=1.2,
                alpha=0.80,
            )
            # Label contours with normalised energy values.
            ax.clabel(
                ct,
                inline=True,
                fontsize=7,
                fmt=lambda v: f"{v:.3g}",
                inline_spacing=4,
            )
        except Exception:
            pass   # flat energy landscape -- silently skip contours

    # Colour bar for phi.
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label(r"Mean Packing Fraction $\langle\phi\rangle$", fontsize=12)
    cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))

    # Global phi maximum marker.
    star, = ax.plot(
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

    # Proxy handle for the energy contour lines.
    energy_proxy = Line2D(
        [0], [0],
        color="white", linewidth=1.5,
        label=r"Iso-$\hat{E}$ contours  ($\hat{E} = E\,/\,(N k_n R^2)$)",
    )

    ax.legend(
        handles=[star, energy_proxy],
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
        rf"$\langle\phi\rangle$ [colour]  and  "
        rf"$\langle\hat{{E}}_{{\mathrm{{elastic}}}}\rangle$ [contours]"
        "\n"
        rf"($N={base_params.n_particles},\;"
        rf"\alpha={base_params.aspect_ratio:.1f},\;"
        rf"r_s/r_l={cfg.size_ratio:.2f}$)"
        + mono_note,
        fontsize=12,
    )

    # Ticks aligned to grid values.
    ax.set_xticks(X_vals)
    ax.set_yticks(Y_vals)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    fig.tight_layout()

    out_path = os.path.join(_HERE, cfg.png_name)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved  ->  {out_path}")
    return fig


# =============================================================================
# 7.  Driver
# =============================================================================

def main() -> None:
    # ---- Physics parameters --------------------------------------------------
    base_params = SimParams(
        n_particles     = 80,
        aspect_ratio    = 1.6,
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
        n_f_shape  = 11,
        n_f_size   = 11,
        n_runs     = 25,
        size_ratio = 0.5,
        base_seed  = 42,
    )

    n_total = sweep_cfg.n_f_shape * sweep_cfg.n_f_size * sweep_cfg.n_runs
    print(
        f"2-D Parametric Sweep (phi + elastic energy)\n"
        f"  Grid      : {sweep_cfg.n_f_shape} x {sweep_cfg.n_f_size}"
        f" = {sweep_cfg.n_f_shape * sweep_cfg.n_f_size} grid points\n"
        f"  Runs/pt   : {sweep_cfg.n_runs}  (M-fold average)\n"
        f"  Total     : {n_total} simulations\n"
        f"  N         : {base_params.n_particles} particles  (constant)\n"
        f"  Aspect    : {base_params.aspect_ratio}"
        f"  |  R_small/R_large = {sweep_cfg.size_ratio}\n"
        f"  k_n       : {base_params.k_n}  (used for E_elastic)\n"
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
        f"\nGlobal Optimum (max phi)\n"
        f"  f_shape*     = {opt['f_shape']:.2f}   (fraction of ellipses)\n"
        f"  f_size*      = {opt['f_size']:.2f}   (fraction of small particles)\n"
        f"  phi_max      = {opt['mean_phi']:.5f}  +/-  {opt['sem_phi']:.5f}\n"
        f"  E at phi_max = {opt['mean_energy']:.4f}  +/-  {opt['sem_energy']:.4f}\n"
    )

    # ---- Save and visualise --------------------------------------------------
    controller.save_csv(df)
    plot_2d_heatmap(df, sweep_cfg, base_params)
    plt.show()


if __name__ == "__main__":
    main()
