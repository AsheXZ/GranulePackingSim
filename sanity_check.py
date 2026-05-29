"""
sanity_check.py
===============
Diagnoses the identical-phi problem across the four base configurations.

Tests run:
  A) Phi vs target_phi  -- for each config, sweep target_phi in [0.82, 0.88, 0.92, 0.96]
                           and print the achieved phi, confirming whether the sim
                           is early-stopping or just hitting the target ceiling.

  B) Reproducibility    -- run each config 5 times (different seeds) and print
                           mean ± std to confirm non-trivial spread.

  C) Early-stop audit   -- print how many shrink steps were actually taken
                           vs the maximum allowed, to see which runs hit the target.

  D) Scale invariance   -- large vs small monodisperse circle & ellipse.
"""
from __future__ import annotations
import math, os, sys
from dataclasses import replace
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import granular_packing_poc as gp
from granular_packing_poc import SimParams, packing_fraction

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _run(params: SimParams, is_ellipse: bool):
    pos, theta, a, b, sa, sb, hist = gp.simulate(params, is_ellipse=is_ellipse)
    phi = packing_fraction(a, b, sa, sb)
    # How many shrink steps actually ran?
    steps_taken = int(hist["step"][-1]) if hist is not None else -1
    return phi, steps_taken

CONFIGS = [
    dict(label="(a) Circ Shell / Circ Granules",  shell_shape="circle",  is_ellipse=False),
    dict(label="(b) Circ Shell / Ellip Granules", shell_shape="circle",  is_ellipse=True),
    dict(label="(c) Ellip Shell / Circ Granules", shell_shape="ellipse", is_ellipse=False),
    dict(label="(d) Ellip Shell / Ellip Granules",shell_shape="ellipse", is_ellipse=True),
]

BASE = SimParams(
    n_particles        = 80,
    aspect_ratio       = 1.6,
    particle_radius    = 0.5,
    shell_aspect_ratio = 1.2,
    dt                 = 1.0e-3,
    shrink_steps       = 6_000,
    relax_steps        = 4_000,
    show_progress      = False,
    record_history     = True,
    history_stride     = 20,
    overlap_stop_frac  = 0.12,
    overlap_stop_window= 200,
    min_shrink_steps   = 1_500,
    k_n                = 2.0e3,
    gamma_n            = 20.0,
    gamma_t            = 10.0,
    k_wall             = 2.0e4,
    gamma_wall         = 40.0,
    global_drag        = 1.0,
    seed               = 7,
)

SEP = "─" * 70

# =============================================================================
# TEST A – phi vs target_phi ceiling
# =============================================================================
print(f"\n{'═'*70}")
print("TEST A  ─  Achieved phi vs target_phi ceiling")
print(f"{'═'*70}")
print(f"{'Config':<38} {'target':>7} {'phi':>8} {'steps':>8}  {'status':>14}")
print(SEP)

for target in [0.82, 0.88, 0.92, 0.96]:
    for cfg in CONFIGS:
        p = replace(BASE, target_phi=target, seed=7)
        phi, steps = _run(p, cfg["is_ellipse"])
        # max possible steps at s_min, total = shrink + relax
        # if steps == shrink_steps + relax_steps the early-stop never fired
        max_steps = BASE.shrink_steps + BASE.relax_steps
        hit_ceil = abs(phi - target) < 0.005
        status = "HIT CEILING" if hit_ceil else "early-stop"
        print(f"  {cfg['label']:<36} {target:>7.2f} {phi:>8.4f} {steps:>8d}  {status:>14}")
    print()

# =============================================================================
# TEST B – Reproducibility (M=5 seeds, target_phi=0.96 so early-stop governs)
# =============================================================================
print(f"\n{'═'*70}")
print("TEST B  ─  Reproducibility  (target_phi=0.96, M=5 seeds)")
print(f"{'═'*70}")
print(f"{'Config':<38} {'mean phi':>9} {'std':>8} {'min':>8} {'max':>8}")
print(SEP)

SEEDS = [7, 13, 42, 99, 137]
for cfg in CONFIGS:
    phis = []
    for seed in SEEDS:
        p = replace(BASE, target_phi=0.96, seed=seed)
        phi, _ = _run(p, cfg["is_ellipse"])
        phis.append(phi)
    arr = np.array(phis)
    print(f"  {cfg['label']:<36} {arr.mean():>9.4f} {arr.std():>8.4f} {arr.min():>8.4f} {arr.max():>8.4f}")

# =============================================================================
# TEST C – Early-stop audit at target_phi=0.96
# =============================================================================
print(f"\n{'═'*70}")
print("TEST C  ─  Early-stop audit  (target_phi=0.96, seed=7)")
print(f"  max_shrink_steps = {BASE.shrink_steps},  relax_steps = {BASE.relax_steps}")
print(f"  total if no early-stop = {BASE.shrink_steps + BASE.relax_steps}")
print(f"{'═'*70}")
print(f"{'Config':<38} {'steps_taken':>12}  {'note':>28}")
print(SEP)

for cfg in CONFIGS:
    p = replace(BASE, target_phi=0.96, seed=7)
    phi, steps = _run(p, cfg["is_ellipse"])
    full_run = (steps == BASE.shrink_steps + BASE.relax_steps)
    note = "ran to completion (NO early-stop)" if full_run else f"early-stopped at step {steps}"
    print(f"  {cfg['label']:<36} {steps:>12}  {note}")

# =============================================================================
# TEST D – Scale invariance  (target_phi=0.96 so early-stop governs)
# =============================================================================
print(f"\n{'═'*70}")
print("TEST D  ─  Scale invariance  (target_phi=0.96, M=5 seeds)")
print(f"{'═'*70}")
print(f"  Expected: large ≈ small for circles and for ellipses independently.")
print(f"{'Scale':<20} {'mean phi':>9} {'std':>8}")
print(SEP)

sq = math.sqrt(1.6)

def _make_mono(r, scale, seed):
    def _init(params, _is_ellipse):
        rng     = np.random.default_rng(seed)
        n       = params.n_particles
        a       = np.full(n, r * scale)
        b       = np.full(n, r / scale)
        theta   = rng.uniform(0, 2*math.pi, n)
        omega   = np.zeros(n)
        r_bound = np.full(n, max(a[0], b[0]))
        total_area = math.pi * np.sum(a * b)
        r_start    = 3 * math.sqrt(total_area / math.pi)
        pos = np.zeros((n, 2))
        vel = np.zeros((n, 2))
        for i in range(n):
            candidate = np.zeros(2)
            for _ in range(4000):
                u      = rng.random()
                angle  = rng.uniform(0, 2*math.pi)
                radius = (r_start - r_bound[i]) * math.sqrt(u)
                candidate = np.array([radius*math.cos(angle), radius*math.sin(angle)])
                if i == 0:
                    pos[i] = candidate; break
                d     = pos[:i] - candidate
                dist2 = np.einsum('ij,ij->i', d, d)
                if np.all(dist2 > (r_bound[:i]+r_bound[i])**2):
                    pos[i] = candidate; break
            else:
                pos[i] = candidate
        return pos, vel, theta, omega, a, b
    return _init

scale_cases = [
    ("Large circle  (r=0.50)", 0.50, 1.0),
    ("Small circle  (r=0.25)", 0.25, 1.0),
    ("Large ellipse (r=0.50)", 0.50, sq),
    ("Small ellipse (r=0.25)", 0.25, sq),
]
for label, r, sc in scale_cases:
    phis = []
    for seed in SEEDS:
        p = replace(BASE, target_phi=0.96, seed=seed, shell_shape="circle")
        orig = gp.initialize_particles
        gp.initialize_particles = _make_mono(r, sc, seed)
        try:
            pos, theta, a, b, sa, sb, _ = gp.simulate(p, is_ellipse=False)
        finally:
            gp.initialize_particles = orig
        phis.append(packing_fraction(a, b, sa, sb))
    arr = np.array(phis)
    print(f"  {label:<20}  mean={arr.mean():.4f}  std={arr.std():.4f}")

print(f"\n{'═'*70}")
print("RECOMMENDATION:")
print("  Use target_phi >= 0.96 in report_figures.py so the early-stop")
print("  criterion determines each config's natural jammed phi,")
print("  rather than the target ceiling doing so.")
print(f"{'═'*70}\n")

# =============================================================================
# TEST E – Restore original early-stop params; only keep aspect_ratio=1.2 fix
# =============================================================================
print(f"\n{'═'*70}")
print("TEST E  ─  Original stop params (frac=0.05, window=100, min_steps=600)")
print("           + shell_aspect_ratio=1.2  (the one geometry fix we kept)")
print(f"{'═'*70}")
print(f"{'Config':<38} {'phi':>8} {'steps':>8}  {'status':>14}")
print(SEP)

BASE_ORIG = replace(
    BASE,
    overlap_stop_frac   = 0.05,
    overlap_stop_window = 100,
    min_shrink_steps    = 600,
    target_phi          = 0.82,
)

for cfg in CONFIGS:
    p = replace(BASE_ORIG, seed=7)
    phi, steps = _run(p, cfg["is_ellipse"])
    max_steps = BASE_ORIG.shrink_steps + BASE_ORIG.relax_steps
    hit_ceil = abs(phi - BASE_ORIG.target_phi) < 0.005
    status = "HIT CEILING" if hit_ceil else "early-stop"
    print(f"  {cfg['label']:<36} {phi:>8.4f} {steps:>8d}  {status:>14}")

print()
print("  If all 4 differ and none hit ceiling, original params are correct.")
print(f"{'═'*70}\n")

