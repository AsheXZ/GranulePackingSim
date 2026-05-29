from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.axes import Axes
import numpy as np


@dataclass
class SimParams:
    n_particles: int = 80
    aspect_ratio: float = 1.6
    particle_radius: float = 0.5
    shell_shape: str = "ellipse"  # "circle" or "ellipse"
    shell_a: float = 0.0
    shell_b: float = 0.0
    shell_aspect_ratio: float = 1.3
    dt: float = 1.0e-3
    shrink_steps: int = 6000
    relax_steps: int = 4000
    show_progress: bool = True
    record_history: bool = True
    history_stride: int = 20
    stop_on_overlap: bool = True
    # The below parameters control early stopping if the mean overlap exceeds a fraction of the particle radius for a sustained window of steps.
    overlap_stop_frac: float = 0.05
    overlap_stop_window: int = 100
    min_shrink_steps: int = 600
    target_phi: float = 0.82
    #
    k_n: float = 2.0e3
    gamma_n: float = 20.0
    gamma_t: float = 10.0
    k_wall: float = 2.0e4
    gamma_wall: float = 40.0
    global_drag: float = 1.0
    seed: int = 7


def rotation_matrix(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return cos and sin arrays for rotation, used for local transforms."""
    return np.cos(theta), np.sin(theta)


def support_radius(a: np.ndarray, b: np.ndarray, theta: np.ndarray, d: np.ndarray) -> np.ndarray:
    """
    Approximate radial support distance of an ellipse along direction d.
    Uses local-coordinate scaling: exact for axis-aligned, approximate for contact.
    """
    # d is (N, 2) unit vectors.
    c, s = rotation_matrix(theta)
    # Rotate d into local frame: R(-theta) * d
    d_local_x = c * d[:, 0] + s * d[:, 1]
    d_local_y = -s * d[:, 0] + c * d[:, 1]
    inv_r2 = (d_local_x / a) ** 2 + (d_local_y / b) ** 2
    return 1.0 / np.sqrt(inv_r2 + 1.0e-12)


def support_radius_from_trig(a: np.ndarray, b: np.ndarray, c: np.ndarray, s: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Support radius using precomputed cos/sin for speed in tight loops."""
    d_local_x = c * d[:, 0] + s * d[:, 1]
    d_local_y = -s * d[:, 0] + c * d[:, 1]
    inv_r2 = (d_local_x / a) ** 2 + (d_local_y / b) ** 2
    return 1.0 / np.sqrt(inv_r2 + 1.0e-12)


def shell_radius_along_direction(shell_a: float, shell_b: float, d: np.ndarray) -> np.ndarray:
    """Return shell radius along direction d for an ellipse with axes shell_a, shell_b."""
    inv_r2 = (d[:, 0] / shell_a) ** 2 + (d[:, 1] / shell_b) ** 2
    return 1.0 / np.sqrt(inv_r2 + 1.0e-12)


def initialize_particles(params: SimParams, is_ellipse: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(params.seed)

    n = params.n_particles
    r0 = params.particle_radius

    if is_ellipse:
        # Keep area constant: a * b = r0^2.
        scale = math.sqrt(params.aspect_ratio)
        a = np.full(n, r0 * scale)
        b = np.full(n, r0 / scale)
    else:
        a = np.full(n, r0)
        b = np.full(n, r0)

    theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
    omega = np.zeros(n)

    # Use bounding circles for initial placement.
    r_bound = np.maximum(a, b)

    total_area = math.pi * np.sum(a * b)
    r_start = 3.0 * math.sqrt(total_area / math.pi)

    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))

    for i in range(n):
        candidate = np.zeros(2)
        for _ in range(4000):
            # Sample inside a circle of radius r_start - r_bound[i]
            u = rng.random()
            angle = rng.uniform(0.0, 2.0 * math.pi)
            radius = (r_start - r_bound[i]) * math.sqrt(u)
            candidate = np.array([radius * math.cos(angle), radius * math.sin(angle)])

            if i == 0:
                pos[i] = candidate
                break

            d = pos[:i] - candidate
            dist2 = np.sum(d * d, axis=1)
            min_dist = r_bound[:i] + r_bound[i]
            if np.all(dist2 > (min_dist * min_dist)):
                pos[i] = candidate
                break
        else:
            pos[i] = candidate

    return pos, vel, theta, omega, a, b


def simulate(
    params: SimParams, is_ellipse: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, Optional[Dict[str, np.ndarray]]]:
    pos, vel, theta, omega, a, b = initialize_particles(params, is_ellipse)
    n = params.n_particles

    # Mass and inertia for a solid ellipse (surface density = 1).
    mass    = math.pi * a * b
    inertia = 0.25 * mass * (a * a + b * b)

    total_area = math.pi * np.sum(a * b)
    r_start = 3.0 * math.sqrt(total_area / math.pi)

    shell_shape = params.shell_shape.lower()
    if shell_shape not in {"circle", "ellipse"}:
        raise ValueError("shell_shape must be 'circle' or 'ellipse'")

    shell_ratio = max(params.shell_aspect_ratio, 1.0e-6)
    if shell_shape == "ellipse":
        if params.shell_a > 0.0 and params.shell_b > 0.0:
            shell_a0 = params.shell_a
            shell_b0 = params.shell_b
        elif params.shell_a > 0.0:
            shell_a0 = params.shell_a
            shell_b0 = params.shell_a / shell_ratio
        elif params.shell_b > 0.0:
            shell_b0 = params.shell_b
            shell_a0 = params.shell_b * shell_ratio
        else:
            shell_a0 = r_start * math.sqrt(shell_ratio)
            shell_b0 = r_start / math.sqrt(shell_ratio)
    else:
        shell_a0 = params.shell_a if params.shell_a > 0.0 else r_start
        shell_b0 = shell_a0

    # Ensure the initial shell is large enough for the initial placement.
    scale_to_start = max(1.0, r_start / max(shell_a0, shell_b0))
    shell_a0 *= scale_to_start
    shell_b0 *= scale_to_start

    shell_area0 = math.pi * shell_a0 * shell_b0
    s_min = math.sqrt(total_area / (params.target_phi * shell_area0))
    s_min = min(1.0, s_min)
    shrink_rate = (1.0 - s_min) / max(params.shrink_steps, 1)

    i_idx, j_idx = np.triu_indices(n, k=1)

    history_lists: Optional[Dict[str, List[float]]] = None
    if params.record_history:
        history_lists = {
            "step": [],
            "radius": [],
            "shell_a": [],
            "shell_b": [],
            "phi": [],
            "kinetic": [],
            "mean_overlap": [],
            "max_overlap": [],
            "contacts": [],
        }
    overlap_stop = params.overlap_stop_frac * float(np.mean(np.sqrt(a * b)))

    # Damping ratios from the large-particle reference mass so that the
    # restitution coefficient is uniform across all particle sizes.
    m_ref          = math.pi * params.particle_radius ** 2
    _xi_n          = params.gamma_n    / (2.0 * math.sqrt(params.k_n   * m_ref))
    _xi_t          = params.gamma_t    / (2.0 * math.sqrt(params.k_n   * m_ref))
    _xi_w          = params.gamma_wall / (2.0 * math.sqrt(params.k_wall * m_ref))
    gamma_wall_arr = 2.0 * _xi_w * np.sqrt(params.k_wall * mass)

    overlap_hits = 0
    step_count = 0
    shell_a = shell_a0
    shell_b = shell_b0

    forces = np.zeros_like(pos)
    torques = np.zeros(n)

    pbar = None
    if params.show_progress:
        try:
            from tqdm import tqdm

            label = "Ellipses" if is_ellipse else "Circles"
            pbar = tqdm(total=params.shrink_steps + params.relax_steps, desc=label, leave=False)
        except ImportError:
            pbar = None

    def step_dynamics(shell_a_step: float, shell_b_step: float) -> Tuple[float, float, int, float]:
        nonlocal pos, vel, theta, omega, forces, torques

        forces.fill(0.0)
        torques.fill(0.0)

        c_theta = np.cos(theta)
        s_theta = np.sin(theta)

        # Mass-proportional drag -> uniform deceleration rate for all particle sizes.
        forces  -= params.global_drag * mass[:, None] * vel
        torques -= params.global_drag * inertia       * omega

        # Pairwise interactions (vectorized for speed).
        dx = pos[j_idx] - pos[i_idx]
        dist = np.linalg.norm(dx, axis=1) + 1.0e-12
        n_ij = dx / dist[:, None]

        s_i = support_radius_from_trig(a[i_idx], b[i_idx], c_theta[i_idx], s_theta[i_idx], n_ij)
        s_j = support_radius_from_trig(a[j_idx], b[j_idx], c_theta[j_idx], s_theta[j_idx], -n_ij)

        overlap = s_i + s_j - dist
        contact = overlap > 0.0
        contact_count = int(np.count_nonzero(contact))

        if contact_count > 0:
            i_c = i_idx[contact]
            j_c = j_idx[contact]
            n_c = n_ij[contact]
            s_i_c = s_i[contact]
            s_j_c = s_j[contact]
            overlap_c = overlap[contact]

            v_rel     = vel[j_c] - vel[i_c]
            vn        = np.einsum("ij,ij->i", v_rel, n_c)
            m_red_c   = (mass[i_c] * mass[j_c]) / (mass[i_c] + mass[j_c])
            gamma_n_c = 2.0 * _xi_n * np.sqrt(params.k_n * m_red_c)
            f_n = (params.k_n * overlap_c - gamma_n_c * vn)[:, None] * n_c

            # Tangential damping to allow rotational relaxation.
            t_ij = np.column_stack((-n_c[:, 1], n_c[:, 0]))
            r_i = n_c * s_i_c[:, None]
            r_j = -n_c * s_j_c[:, None]

            v_ci = vel[i_c] + omega[i_c][:, None] * np.column_stack((-r_i[:, 1], r_i[:, 0]))
            v_cj = vel[j_c] + omega[j_c][:, None] * np.column_stack((-r_j[:, 1], r_j[:, 0]))
            v_t       = np.einsum("ij,ij->i", v_cj - v_ci, t_ij)
            gamma_t_c = 2.0 * _xi_t * np.sqrt(params.k_n * m_red_c)
            f_t = (-gamma_t_c * v_t)[:, None] * t_ij

            f_total = f_n + f_t

            np.add.at(forces, i_c, -f_total)
            np.add.at(forces, j_c, f_total)

            tau_i = -(r_i[:, 0] * f_total[:, 1] - r_i[:, 1] * f_total[:, 0])
            tau_j = r_j[:, 0] * f_total[:, 1] - r_j[:, 1] * f_total[:, 0]
            np.add.at(torques, i_c, tau_i)
            np.add.at(torques, j_c, tau_j)

            mean_overlap = float(np.mean(overlap_c))
            max_overlap = float(np.max(overlap_c))
        else:
            mean_overlap = 0.0
            max_overlap = 0.0

        # Boundary interactions (hard spring to emulate rigid shell).
        dist = np.linalg.norm(pos, axis=1) + 1.0e-12
        n_wall = pos / dist[:, None]
        s_wall = support_radius_from_trig(a, b, c_theta, s_theta, n_wall)
        if shell_shape == "circle":
            shell_r = np.full(dist.shape[0], shell_a_step)
        else:
            shell_r = shell_radius_along_direction(shell_a_step, shell_b_step, n_wall)

        overlap_wall = dist + s_wall - shell_r

        hit = overlap_wall > 0.0
        if np.any(hit):
            vn_wall = np.einsum("ij,ij->i", vel, n_wall)
            f_wall = (params.k_wall * overlap_wall - gamma_wall_arr * vn_wall)[:, None] * n_wall
            forces[hit] -= f_wall[hit]

        # Euler-Cromer integration.
        vel += (forces / mass[:, None]) * params.dt
        pos += vel * params.dt

        omega += (torques / inertia) * params.dt
        theta += omega * params.dt
        

        # Keep theta in a reasonable range.
        theta = np.mod(theta, 2.0 * math.pi)

        kinetic = float(0.5 * np.sum(mass * np.sum(vel * vel, axis=1)) + 0.5 * np.sum(inertia * omega * omega))

        return mean_overlap, max_overlap, contact_count, kinetic

    for step in range(params.shrink_steps):
        scale = max(s_min, 1.0 - shrink_rate * step)
        shell_a = shell_a0 * scale
        shell_b = shell_b0 * scale
        mean_overlap, max_overlap, contact_count, kinetic = step_dynamics(shell_a, shell_b)
        step_count += 1

        if history_lists is not None:
            if step_count % max(params.history_stride, 1) == 0 or step == params.shrink_steps - 1:
                history_lists["step"].append(float(step_count))
                history_lists["radius"].append(float(math.sqrt(shell_a * shell_b)))
                history_lists["shell_a"].append(float(shell_a))
                history_lists["shell_b"].append(float(shell_b))
                history_lists["phi"].append(float(total_area / (math.pi * shell_a * shell_b)))
                history_lists["kinetic"].append(float(kinetic))
                history_lists["mean_overlap"].append(float(mean_overlap))
                history_lists["max_overlap"].append(float(max_overlap))
                history_lists["contacts"].append(float(contact_count))

        if params.stop_on_overlap and step >= params.min_shrink_steps:
            if mean_overlap >= overlap_stop:
                overlap_hits += 1
                if overlap_hits >= params.overlap_stop_window:
                    break
            else:
                overlap_hits = 0

        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        expected_total = step_count + params.relax_steps
        if expected_total != pbar.total:
            pbar.total = expected_total
            pbar.refresh()

    for _ in range(params.relax_steps):
        mean_overlap, max_overlap, contact_count, kinetic = step_dynamics(shell_a, shell_b)
        step_count += 1

        if history_lists is not None:
            if step_count % max(params.history_stride, 1) == 0:
                history_lists["step"].append(float(step_count))
                history_lists["radius"].append(float(math.sqrt(shell_a * shell_b)))
                history_lists["shell_a"].append(float(shell_a))
                history_lists["shell_b"].append(float(shell_b))
                history_lists["phi"].append(float(total_area / (math.pi * shell_a * shell_b)))
                history_lists["kinetic"].append(float(kinetic))
                history_lists["mean_overlap"].append(float(mean_overlap))
                history_lists["max_overlap"].append(float(max_overlap))
                history_lists["contacts"].append(float(contact_count))

        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    history: Optional[Dict[str, np.ndarray]] = None
    if history_lists is not None:
        history = {key: np.asarray(values) for key, values in history_lists.items()}

    return pos, theta, a, b, shell_a, shell_b, history


def packing_fraction(a: np.ndarray, b: np.ndarray, shell_a: float, shell_b: float) -> float:
    total_area = math.pi * np.sum(a * b)
    shell_area = math.pi * shell_a * shell_b
    return float(total_area / shell_area)


def plot_snapshot(
    ax: Axes,
    pos: np.ndarray,
    theta: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    shell_a: float,
    shell_b: float,
    title: str,
) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)

    if abs(shell_a - shell_b) < 1.0e-12:
        shell = mpatches.Circle((0.0, 0.0), shell_a, fill=False, lw=1.5, edgecolor="black")
    else:
        shell = mpatches.Ellipse((0.0, 0.0), 2.0 * shell_a, 2.0 * shell_b, fill=False, lw=1.5, edgecolor="black")
    ax.add_patch(shell)

    for i in range(pos.shape[0]):
        if abs(a[i] - b[i]) < 1.0e-12:
            patch = mpatches.Circle((pos[i, 0], pos[i, 1]), a[i], color="#4c78a8", alpha=0.8)
        else:
            patch = mpatches.Ellipse(
                (pos[i, 0], pos[i, 1]),
                width=2.0 * a[i],
                height=2.0 * b[i],
                angle=math.degrees(theta[i]),
                color="#f58518",
                alpha=0.8,
            )
        ax.add_patch(patch)

    limit = max(shell_a, shell_b) * 1.05
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.axis("off")


def run_demo() -> None:
    params = SimParams()

    pos_c, theta_c, a_c, b_c, shell_a_c, shell_b_c, hist_c = simulate(params, is_ellipse=False)
    phi_c = packing_fraction(a_c, b_c, shell_a_c, shell_b_c)

    pos_e, theta_e, a_e, b_e, shell_a_e, shell_b_e, hist_e = simulate(params, is_ellipse=True)
    phi_e = packing_fraction(a_e, b_e, shell_a_e, shell_b_e)

    fig, axes = plt.subplots(3, 2, figsize=(12, 13))
    plot_snapshot(axes[0, 0], pos_c, theta_c, a_c, b_c, shell_a_c, shell_b_c, f"Circles: phi={phi_c:.3f}")
    plot_snapshot(axes[0, 1], pos_e, theta_e, a_e, b_e, shell_a_e, shell_b_e, f"Ellipses: phi={phi_e:.3f}")

    if hist_c is not None and hist_e is not None:
        ax_phi = axes[1, 0]
        ax_ke = axes[1, 1]
        ax_ov = axes[2, 0]
        ax_ct = axes[2, 1]

        ax_phi.plot(hist_c["step"], hist_c["phi"], color="#4c78a8", label="Circles")
        ax_phi.plot(hist_e["step"], hist_e["phi"], color="#f58518", label="Ellipses")
        ax_phi.set_xlabel("Step")
        ax_phi.set_ylabel("Packing fraction")
        ax_phi.legend(frameon=False)

        ax_ke.plot(hist_c["step"], hist_c["kinetic"] + 1.0e-12, color="#4c78a8", label="Circles")
        ax_ke.plot(hist_e["step"], hist_e["kinetic"] + 1.0e-12, color="#f58518", label="Ellipses")
        ax_ke.set_yscale("log")
        ax_ke.set_xlabel("Step")
        ax_ke.set_ylabel("Kinetic energy (log)")

        ax_ov.plot(hist_c["step"], hist_c["mean_overlap"], color="#4c78a8", label="Circles")
        ax_ov.plot(hist_e["step"], hist_e["mean_overlap"], color="#f58518", label="Ellipses")
        ax_ov.plot(hist_c["step"], hist_c["max_overlap"], color="#4c78a8", ls="--", alpha=0.7)
        ax_ov.plot(hist_e["step"], hist_e["max_overlap"], color="#f58518", ls="--", alpha=0.7)
        ax_ov.set_xlabel("Step")
        ax_ov.set_ylabel("Overlap")
        ax_ov.legend(frameon=False)

        ax_ct.plot(hist_c["step"], hist_c["contacts"], color="#4c78a8", label="Circles")
        ax_ct.plot(hist_e["step"], hist_e["contacts"], color="#f58518", label="Ellipses")
        ax_ct.set_xlabel("Step")
        ax_ct.set_ylabel("Contact count")
        ax_ct.legend(frameon=False)
    else:
        axes[1, 0].axis("off")
        axes[1, 1].axis("off")
        axes[2, 0].axis("off")
        axes[2, 1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_demo()
