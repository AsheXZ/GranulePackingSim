# Granular Packing Optimisation in Confined Geometries

A 2-D Discrete Element Method (DEM) simulation framework for studying how
particle shape, particle size, and container geometry jointly determine the
maximum packing fraction achievable in a compressed granular system. The
primary application context is pharmaceutical tablet/capsule filling, but the
methods are general.

---

## Table of Contents

1. [Background](#1-background)
2. [Key Results](#2-key-results)
3. [Repository Structure](#3-repository-structure)
4. [Physics Model](#4-physics-model)
   - [Shrink Protocol](#shrink-protocol)
   - [Contact Model](#contact-model)
   - [Ellipse Geometry](#ellipse-geometry)
   - [Damping Scaling](#damping-scaling)
5. [Installation](#5-installation)
6. [Running the Code](#6-running-the-code)
   - [Proof-of-Concept (4 Base Configs)](#proof-of-concept-4-base-configs)
   - [Report Figures](#report-figures)
   - [1-D Parametric Sweep](#1-d-parametric-sweep)
   - [2-D Parametric Sweep (phi only)](#2-d-parametric-sweep-phi-only)
   - [2-D Sweep + Elastic Energy](#2-d-sweep--elastic-energy)
   - [2-D Sweep + Energy + Corrected Damping](#2-d-sweep--energy--corrected-damping)
   - [Scale Invariance Test](#scale-invariance-test)
   - [Realistic Operating Window](#realistic-operating-window)
   - [Sanity Checks](#sanity-checks)
7. [Simulation Parameters](#7-simulation-parameters)
8. [Output Files](#8-output-files)
9. [Figures](#9-figures)
10. [Development History](#10-development-history)
11. [Known Limitations](#11-known-limitations)
12. [References](#12-references)

---

## 1. Background

Packing density — the fraction of a container's volume occupied by particles —
is a critical quantity in powder processing, pharmaceutical manufacturing, and
materials science. Two strategies are known to push density beyond the
monodisperse random-close-packing limit (~0.64 in 2-D for discs):

- **Shape polydispersity**: mixing circles with ellipses allows ellipses to
  rotate into gaps, reducing excluded volume.
- **Size polydispersity**: mixing large and small particles allows small ones
  to nestle into the voids left by large ones.

What is less understood — especially in confined geometries — is *how these two
strategies interact*, and *whether the container shape itself changes the
answer*. This project addresses both questions with a systematic simulation
study.

---

## 2. Key Results

### Four monodisperse base configurations (circle shell, aspect ratio 1.2)

| # | Shell   | Granules | φ (jammed) | Interpretation |
|---|---------|----------|-----------|----------------|
| (a) | Circle  | Circles  | **0.558** | Reference; close to 2-D RCP |
| (b) | Circle  | Ellipses | **0.643** | Shape freedom helps, but circular wall imposes competing tangential alignment |
| (c) | Ellipse | Circles  | **0.750** | Anisotropic pressure field of ellipse shell guides isotropic particles |
| (d) | Ellipse | Ellipses | **0.803** | Cooperative alignment — container and granule symmetries reinforce each other |

> **Key insight (b) vs (c):** circles in an ellipse shell outpack ellipses in a
> circle shell. Ellipses near a circular wall are forced into tangential
> alignment, which competes with their interior arrangement. Circles have no
> preferred orientation and passively benefit from the ellipse container's
> anisotropic pressure field.

### 2-D sweep (f_shape × f_size, corrected damping)

| Observable | Best grid point | Value |
|---|---|---|
| Mean packing fraction φ | (f_shape=0.0, f_size=0.7) | **~0.844** |
| Strategy | Large circles + many small circles | Size polydispersity dominates |

The global optimum lies in the **low shape fraction, moderate-to-high size
fraction** region — size mixing matters more than shape mixing at these
parameter values.

---

## 3. Repository Structure

```
simple_model/
│
├── granular_packing_poc.py          # Core DEM engine (import this)
│
├── report_figures.py                # Generates all report figures (Fig 1–3)
├── parametric_sweep.py              # Phase 2: 1-D sweep over f_shape
├── parametric_sweep_2d.py           # Phase 3: 2-D sweep (phi only)
├── parametric_sweep_2d_energy.py    # Phase 4: 2-D sweep + elastic energy
├── parametric_sweep_2d_energy-damp.py  # Phase 5: 2-D sweep + energy
│                                       #           + mass-scaled damping (best)
├── _scale_test.py                   # Scale invariance validation
├── plot_realistic_window.py         # Overlay realistic operating window
├── sanity_check.py                  # Early-stop & reproducibility diagnostics
├── simple_granule.ipynb             # Interactive notebook exploration
│
├── requirements.txt                 # Python dependencies
│
├── sweep2d_energy_results.csv       # Output: Phase 4 sweep data
├── sweep2d_energy_damp_results.csv  # Output: Phase 5 sweep data (canonical)
│
├── report/                          # All deliverables (figures + report)
│   ├── research_report.txt          # Full narrative research report
│   ├── fig1a_snapshot.png           # Snapshot: circle/circle  (φ=0.558)
│   ├── fig1b_snapshot.png           # Snapshot: circle/ellipse (φ=0.643)
│   ├── fig1c_snapshot.png           # Snapshot: ellipse/circle (φ=0.750)
│   ├── fig1d_snapshot.png           # Snapshot: ellipse/ellipse (φ=0.803)
│   ├── fig1_snapshots_all.png       # Combined 1×4 panel
│   ├── fig2_overlay.png             # 2×2 dynamics overlay (all 4 configs)
│   ├── fig2_phi.png                 # φ(t) sub-panel
│   ├── fig2_ke.png                  # KE(t) sub-panel
│   ├── fig2_overlap.png             # Mean overlap(t) sub-panel
│   ├── fig2_contacts.png            # Contact count(t) sub-panel
│   ├── fig3_workflow.png            # Full pipeline workflow diagram
│   ├── sweep2d_energy_damp_heatmap.png   # Best heatmap (corrected damping)
│   ├── sweep2d_energy_heatmap-best.png   # Heatmap (original damping)
│   └── realistic_window.png         # Heatmap + feasible region overlay
│
├── v1/                              # Archive: early sweep CSVs
└── sweep-results/                   # Archive: early sweep scripts
```

---

## 4. Physics Model

### Shrink Protocol

Particles are compressed into a jammed state using the following sequence:

1. **Initialise** — place N = 80 particles randomly inside an oversized
   container with no overlaps.
2. **Shrink phase** — reduce the container's semi-axes by a fixed rate each
   timestep until either:
   - the container reaches the target size corresponding to `target_phi`, or
   - the **early-stop criterion** fires: the mean particle overlap exceeds
     `overlap_stop_frac × mean(√(a·b))` for `overlap_stop_window` consecutive
     steps, after at least `min_shrink_steps` steps have elapsed.
3. **Relax phase** — hold the container fixed for `relax_steps` additional
   timesteps to drain residual kinetic energy.

The shrink target is derived from area conservation:

```
s_min = sqrt(total_particle_area / (target_phi × shell_area₀))
shrink_rate = (1 − s_min) / shrink_steps
```

### Contact Model

The interaction between a pair of overlapping particles (or a particle and the
wall) uses a **Hertzian spring–dashpot** model:

```
F_n = k_n · δ · n̂  −  γ_n · (v_rel · n̂) · n̂       (normal)
F_t = −γ_t · v_rel_tan                               (tangential, viscous)
```

where δ is the overlap depth, n̂ is the contact normal, and v_rel is the
relative velocity. Forces are integrated with the **Euler–Cromer** (symplectic
Euler) scheme, which conserves a modified energy and avoids the energy drift
of standard explicit Euler.

### Ellipse Geometry

Each particle is a 2-D ellipse with semi-axes:

```
a = r · √α,    b = r / √α
```

where r is the equivalent circle radius and α = 1.6 is the aspect ratio. This
**constant-area constraint** (a·b = r²) ensures all φ values are
area-normalised and directly comparable across circle and ellipse packings.

Contact detection between ellipses uses the **support radius approximation**:
the support radius of an ellipse along unit direction d̂ is the distance from
the ellipse centre to its surface in direction d̂. Two ellipses overlap when:

```
r_support(i, d̂) + r_support(j, −d̂) > ‖xᵢ − xⱼ‖
```

This is exact for circles and axis-aligned contact, and an upper bound
otherwise — conservative, cheap, and accurate for aspect ratios ≤ 2.

### Damping Scaling

The canonical sweep (`parametric_sweep_2d_energy-damp.py`) uses
**mass-scaled damping**: for each contact between particles i and j,

```
m_red = (mᵢ · mⱼ) / (mᵢ + mⱼ)
γ_n_contact = 2 · ξ_n · √(k_n · m_red)
```

This ensures every contact pair damps at the same fraction of its natural
oscillation frequency, regardless of size mismatch — equivalent to fixing the
coefficient of restitution uniformly. Without this correction, small particles
are overdamped relative to large ones, artificially suppressing their mobility
and biasing packing statistics toward the large-particle limit.

---

## 5. Installation

Python 3.10+ is required.

```bash
git clone <repo-url>
cd simple_model
pip install -r requirements.txt
```

**Dependencies:**

| Package | Minimum version |
|---------|----------------|
| numpy | 1.26.4 |
| matplotlib | 3.10.3 |
| pandas | 2.3.0 |
| scipy | 1.14.0 |
| tqdm | 4.67.3 |

---

## 6. Running the Code

All scripts are standalone and import `granular_packing_poc` as their physics
engine. Run from the repository root.

### Proof-of-Concept (4 Base Configs)

```bash
python granular_packing_poc.py
```

Runs a single demo simulation and prints the jammed packing fraction for
circle and ellipse granules in a circle shell. No files are written.

---

### Report Figures

```bash
python report_figures.py
```

Generates **all** report figures in sequence, then moves them to `report/`.
Runs 4 simulations (one per base configuration). Expected runtime: ~30–60 s.

**Outputs** (all moved to `report/`):
- `fig1a_snapshot.png` … `fig1d_snapshot.png` — individual snapshot panels
- `fig1_snapshots_all.png` — combined 1×4 panel
- `fig2_overlay.png`, `fig2_phi.png`, `fig2_ke.png`, `fig2_overlap.png`,
  `fig2_contacts.png` — dynamics history figures
- `fig3_workflow.png` — pipeline diagram

---

### 1-D Parametric Sweep

```bash
python parametric_sweep.py
```

Sweeps `f_shape` (fraction of ellipse granules) from 0 to 1 in 21 steps,
with M = 5 seeds per point. Uses a circle shell.

**Outputs:** `sweep_results.csv`, `sweep_results.png`

---

### 2-D Parametric Sweep (phi only)

```bash
python parametric_sweep_2d.py
```

Sweeps a 6×6 grid over `(f_shape, f_size)` ∈ [0,1]², M = 5 seeds per point.
Expected runtime: ~5–10 min (parallelised with `ProcessPoolExecutor`).

**Outputs:** `sweep2d_results.csv`, `sweep2d_heatmap.png`

---

### 2-D Sweep + Elastic Energy

```bash
python parametric_sweep_2d_energy.py
```

Same as above but also records total elastic potential energy at the jammed
state. Produces a dual-layer heatmap (φ as colour, E as contours).

**Outputs:** `sweep2d_energy_results.csv`, `sweep2d_energy_heatmap.png`

---

### 2-D Sweep + Energy + Corrected Damping  *(canonical / recommended)*

```bash
python parametric_sweep_2d_energy-damp.py
```

The most complete and physically correct sweep. Adds mass-scaled damping
(see [Damping Scaling](#damping-scaling)) on top of the energy sweep.

**Outputs:** `sweep2d_energy_damp_results.csv`, `sweep2d_energy_damp_heatmap.png`

---

### Scale Invariance Test

```bash
python _scale_test.py
```

Validates that large-particle and small-particle simulations produce the same
mean φ (to within statistical noise). Runs M = 10 seeds for each of four
monodisperse systems. Expected runtime: ~2–3 min.

---

### Realistic Operating Window

```bash
python plot_realistic_window.py
```

Overlays a shaded rectangle representing manufacturing-feasible parameter
values (`f_shape` ∈ [0, 0.5], `f_size` ∈ [0.2, 0.7]) on the best heatmap,
and marks the global optimum (★) and within-window optimum (◆).

**Output:** `realistic_window.png`

---

### Sanity Checks

```bash
python sanity_check.py
```

Runs four diagnostic tests on the current `report_figures.py` base parameters:

| Test | What it checks |
|------|---------------|
| A | Whether each config hits the `target_phi` ceiling or early-stops |
| B | Reproducibility across M = 5 seeds at `target_phi = 0.96` |
| C | Per-config step count audit (does early-stop fire?) |
| D | Scale invariance (large vs. small, circles vs. ellipses) |
| E | Confirms restored original early-stop params give distinct φ values |

---

## 7. Simulation Parameters

All parameters are set via the `SimParams` dataclass in `granular_packing_poc.py`.
The values used for all report figures are:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `n_particles` | 80 | Total particle count |
| `particle_radius` | 0.5 | Equivalent circle radius (large particles) |
| `aspect_ratio` | 1.6 | Ellipse aspect ratio α; semi-axes a=r√α, b=r/√α |
| `shell_aspect_ratio` | 1.2 | Ellipse shell eccentricity (1.0 = circle) |
| `dt` | 1×10⁻³ | Timestep |
| `shrink_steps` | 6 000 | Max steps in shrink phase |
| `relax_steps` | 4 000 | Steps in relax phase |
| `target_phi` | 0.82 | Container shrinks to this φ ceiling |
| `overlap_stop_frac` | 0.05 | Early-stop threshold as fraction of mean particle radius |
| `overlap_stop_window` | 100 | Consecutive steps above threshold needed to stop |
| `min_shrink_steps` | 600 | Shrink steps before early-stop is eligible |
| `k_n` | 2 000 | Normal spring stiffness |
| `gamma_n` | 20.0 | Normal damping coefficient |
| `gamma_t` | 10.0 | Tangential damping coefficient |
| `k_wall` | 20 000 | Wall spring stiffness |
| `gamma_wall` | 40.0 | Wall damping coefficient |
| `global_drag` | 1.0 | Uniform drag on all particles |
| `seed` | 7 | RNG seed for base-case figures |

**Contact spring oscillation period** (for tuning `overlap_stop_window`):

```
T_osc = 2π × √(m_red / k_n) / dt  ≈  126 steps
```

The `overlap_stop_window` should be shorter than T_osc/2 ≈ 63 steps to
reliably catch sustained jammed-state overlaps without oscillation masking.

**Size ratio** (for bidisperse sweeps): R_small / R_large = 0.5 (area ratio 1:4).

---

## 8. Output Files

| File | Generated by | Description |
|------|-------------|-------------|
| `sweep2d_energy_damp_results.csv` | `parametric_sweep_2d_energy-damp.py` | Canonical 2-D sweep results. Columns: `f_shape, f_size, mean_phi, sem_phi, mean_energy, sem_energy` |
| `sweep2d_energy_results.csv` | `parametric_sweep_2d_energy.py` | Same schema, original (non-mass-scaled) damping |
| `v1/sweep_results*.csv` | early sweeps | Archive; 1-D and 2-D runs from development |

---

## 9. Figures (Generated during Runtime only.)

### Figure 1 — Snapshot panels

Four side-by-side snapshots at the end of the relax phase. Each panel shows
the container boundary (black), circle granules (blue), and ellipse granules
(orange), with φ annotated.

| Panel | Config | φ |
|-------|--------|---|
| fig1a | Circle shell / Circle granules  | 0.558 |
| fig1b | Circle shell / Ellipse granules | 0.643 |
| fig1c | Ellipse shell / Circle granules | 0.750 |
| fig1d | Ellipse shell / Ellipse granules | 0.803 |

### Figure 2 — Dynamics histories

Overlay of all four configurations on shared axes, showing how each
observable evolves through the shrink and relax phases.

| Sub-panel | Observable |
|-----------|-----------|
| `fig2_phi.png` | Packing fraction φ(t) |
| `fig2_ke.png` | Kinetic energy KE(t), log scale |
| `fig2_overlap.png` | Mean active contact overlap |
| `fig2_contacts.png` | Active contact count |

`fig2_overlay.png` combines all four sub-panels into a 2×2 figure.

### Figure 3 — Workflow diagram

Colour-coded flowchart of the full simulation and measurement pipeline:
input parameters → initialisation → DEM loop → observables → averaging → output.

### Heatmaps

| File | Description |
|------|-------------|
| `sweep2d_energy_damp_heatmap.png` | φ (plasma colour) + normalised elastic energy E (white contours). Mass-scaled damping. **Canonical.** |
| `sweep2d_energy_heatmap-best.png` | Same layout, original flat damping |
| `realistic_window.png` | Heatmap with feasible manufacturing region shaded and both optima marked |

---

## 10. Development History

The project evolved through five phases:

| Phase | Script | New capability |
|-------|--------|---------------|
| 1 | `granular_packing_poc.py` | Single-config DEM engine; 4 base cases |
| 2 | `parametric_sweep.py` | 1-D sweep over f_shape |
| 3 | `parametric_sweep_2d.py` | 2-D grid sweep over (f_shape, f_size) |
| 4 | `parametric_sweep_2d_energy.py` | + elastic energy observable |
| 5 | `parametric_sweep_2d_energy-damp.py` | + mass-scaled damping correction |

**Notable mid-course correction:** An initial run of base config (d) —
ellipse shell / ellipse granules — with `shell_aspect_ratio = 1.4` produced
φ ≈ 0.13, which was identified as a simulation artefact. The very elongated
shell trapped particles in the narrow end-caps early in the shrink phase,
causing the early-stop criterion to fire spuriously at step ~700.

Reducing `shell_aspect_ratio` to **1.2** and restoring the original early-stop
parameters (`overlap_stop_frac = 0.05`, `overlap_stop_window = 100`) eliminated
the artefact. A suite of sanity checks (target-φ sweep, M = 5 reproducibility
test, scale invariance test) confirmed that φ = 0.803 is the correct jammed
density for this configuration.

---

## 11. Known Limitations

- **2-D only.** The model is a cross-section study; real capsule fills are 3-D.
- **Support-radius approximation.** The ellipse contact detection is an upper
  bound on overlap and becomes less accurate above aspect ratio ≈ 2.
- **Monodisperse aspect ratio.** All ellipses share α = 1.6; polydispersity
  in shape has not been studied.
- **Fixed shell aspect ratio.** Sweeps use a fixed ellipse shell (aspect 1.2);
  a 3-D sweep over (f_shape, f_size, shell_aspect_ratio) is a natural next step.
- **Small N.** N = 80 particles gives finite-size effects (~10% shortfall from
  the thermodynamic RCP limit). Larger systems would sharpen the results.
- **M = 5 seeds.** Statistical uncertainty on each grid point is moderate
  (SEM / φ ≈ 3–6%). Increasing to M = 20–50 would tighten error bars
  significantly.

---

## 12. References

| Citation | Relevance |
|----------|-----------|
| Cundall & Strack (1979). *Geotechnique* 29, 47–65. | Original DEM paper |
| Donev et al. (2004). *Science* 303, 990–993. | Ellipse packing enhancement |
| Donev, Torquato & Stillinger (2005). *J. Comput. Phys.* 202, 737–764. | Ellipse contact detection |
| Perram & Wertheim (1985). *J. Comput. Phys.* 58, 409–416. | Support radius / contact function |
| Bernal & Mason (1960). *Nature* 188, 910–911. | Random close packing reference |
| O'Hern et al. (2003). *Phys. Rev. E* 68, 011306. | Jamming transition |
| Allen & Tildesley (1987). *Computer Simulation of Liquids.* | Mass-scaled damping standard |
| Aste & Weaire (2000). *The Pursuit of Perfect Packing.* | Binary size ratio sweet spot |
| Richard et al. (2005). *Nature Materials* 4, 121–128. | Vibro-compaction analogy |
| van Hecke (2010). *J. Phys.: Condens. Matter* 22, 033101. | Jamming review |
| Zou & Yu (1996). *Powder Technology* 88, 71–79. | Shape polydispersity in packing |
| Torquato & Stillinger (2010). *Rev. Mod. Phys.* 82, 2633. | Jammed packing review |
| Zeitler & Gladden (2008). *Eur. J. Pharm. Biopharm.* 71, 2–22. | CT validation context |

---

*Report and figures generated with `report_figures.py`. For the full narrative
account of the research process, see [`report/research_report.txt`](report/research_report.txt).*
