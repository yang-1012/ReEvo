"""ReEvo evaluation entry point for hypersonic trajectory HO.

Usage: python eval.py <problem_size> <root_dir> <train|val>
"""

import math as _math
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np


# Direct script execution puts only this file's directory on sys.path.  Add the
# project root so the same package-qualified imports work for scripts, modules,
# ReEvo subprocesses, and static analyzers.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_path = str(PROJECT_ROOT)
if project_path not in sys.path:
    sys.path.insert(0, project_path)

# NumPy >= 2.0 removed np.math, while generated algorithms often use it.
if not hasattr(np, "math"):
    np.math = _math

from problems.hypersonic_ho.ho_solver import run_ho
from problems.hypersonic_ho.shared_model import (
    INITIAL_STATE,
    STRAIGHT_REFERENCE_THREAT,
    compute_cumulative_threat,
    compute_density,
    compute_drag,
    compute_heat_flux,
    compute_lift,
    compute_threat_history,
    config,
    normalized_threat_exposure,
    simulate,
)


try:
    generated = import_module("problems.hypersonic_ho.gpt")
except ModuleNotFoundError as exc:
    raise ImportError("Generated module problems/hypersonic_ho/gpt.py was not found") from exc

ho_update = getattr(generated, "ho_update_v2", None)
if ho_update is None:
    ho_update = getattr(generated, "ho_update", None)
if ho_update is None:
    raise ImportError(
        "No HO update function found in gpt.py. "
        "Expected 'ho_update_v2' or 'ho_update'."
    )


def save_trajectory(best_position, fitness, output_path):
    """Simulate and save the complete trajectory for an HO solution."""
    n_nodes = config.n_nodes
    alpha_nodes = best_position[:n_nodes]
    sigma_nodes = best_position[n_nodes : 2 * n_nodes]
    tf = best_position[-1]
    states, controls = simulate(alpha_nodes, sigma_nodes, tf, INITIAL_STATE)

    if config.normalized:
        r = states[:, 0] * config.r0
        velocity = states[:, 3] * config.vc
    else:
        r = states[:, 0]
        velocity = states[:, 3]

    altitude = r - config.r0
    lon = states[:, 1]
    lat = states[:, 2]
    gamma = states[:, 4]
    psi = states[:, 5]
    alpha_deg = controls[:, 0]
    sigma_deg = controls[:, 1]
    time = np.linspace(0, tf, len(altitude))

    density = np.asarray([compute_density(value) for value in altitude])
    heat_flux = np.asarray(
        [compute_heat_flux(density[i], velocity[i]) for i in range(len(velocity))]
    )
    dynamic_pressure = 0.5 * density * velocity**2
    lift = np.asarray(
        [compute_lift(alpha_deg[i], velocity[i], density[i]) for i in range(len(velocity))]
    )
    drag = np.asarray(
        [compute_drag(alpha_deg[i], velocity[i], density[i]) for i in range(len(velocity))]
    )
    load_factor = np.sqrt(lift**2 + drag**2) / (config.mass * config.g0)
    threat = compute_threat_history(lon, lat)
    threat_cumulative = compute_cumulative_threat(lon, lat, tf)
    threat_exposure = normalized_threat_exposure(lon, lat, tf)

    np.savez(
        output_path,
        t=time,
        h=altitude,
        V=velocity,
        lon=lon,
        lat=lat,
        gamma=gamma,
        psi=psi,
        alpha=alpha_deg,
        sigma=sigma_deg,
        q_dot=heat_flux,
        q=dynamic_pressure,
        load_factor=load_factor,
        rho=density,
        threat=threat,
        threat_cumulative=threat_cumulative,
        threat_reference=STRAIGHT_REFERENCE_THREAT,
        threat_exposure=threat_exposure,
        threat_centers_deg=np.asarray(config.threat_centers_deg),
        threat_sigmas_deg=np.asarray(config.threat_sigmas_deg),
        states=states,
        controls=controls,
        fitness=fitness,
        alpha_nodes=alpha_nodes,
        sigma_nodes=sigma_nodes,
        tf=tf,
    )
    print(f"[*] Best trajectory saved to {output_path} (fitness={fitness:.4f})")


def main():
    if len(sys.argv) < 4:
        print(f"Usage: {sys.argv[0]} <problem_size> <root_dir> <train|val>")
        sys.exit(1)

    mood = sys.argv[3]
    if mood not in {"train", "val"}:
        raise ValueError(f"Unknown mood: {mood}")

    print(
        f"[*] Running hypersonic HO evaluation "
        f"(mood={mood}, max_iter={config.pso_max_iter})"
    )
    print(f"[*] root_dir={sys.argv[2]}")

    if mood == "train":
        best_fitness, best_position = run_ho(config, ho_update, seed=42)
        n_nodes = config.n_nodes
        print(
            f"[*] Best position: alpha_last={best_position[n_nodes - 1]:.2f}, "
            f"sigma_last={best_position[2 * n_nodes - 1]:.2f}, "
            f"T_f={best_position[-1]:.0f}"
        )
        print("[*] best alpha control values:")
        print(np.array2string(best_position[:n_nodes], precision=4, max_line_width=120))
        print("[*] best sigma control values:")
        print(
            np.array2string(
                best_position[n_nodes : 2 * n_nodes], precision=4, max_line_width=120
            )
        )
        print("[*] best T_f value:")
        print(best_position[-1])

        trajectory_output = os.environ.get("REEVO_TRAJECTORY_OUTPUT")
        if trajectory_output:
            save_trajectory(best_position, best_fitness, trajectory_output)

        print("[*] Best fitness:")
        print(best_fitness)
        return

    fitnesses = []
    best_overall_fitness = float("inf")
    best_overall_position = None
    validation_seeds = range(42, 44)

    for run_number, seed in enumerate(validation_seeds, start=1):
        print(f"[*] Validation run {run_number}/2 ...")
        value, best_position = run_ho(config, ho_update, seed=seed)
        print(f"[*] Validation run {run_number}/2: fitness={value:.2f}")
        fitnesses.append(value)
        if value < best_overall_fitness:
            best_overall_fitness = value
            best_overall_position = best_position.copy()

    mean_fitness = float(np.mean(fitnesses))
    std_fitness = float(np.std(fitnesses))
    print(f"[*] Validation over 2 runs: mean={mean_fitness:.2f}, std={std_fitness:.2f}")
    print("[*] Mean fitness:")
    print(mean_fitness)

    save_trajectory(best_overall_position, best_overall_fitness, "best_trajectory.npz")


if __name__ == "__main__":
    main()
