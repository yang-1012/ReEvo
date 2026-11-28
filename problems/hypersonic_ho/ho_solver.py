"""Hippopotamus Optimization solver for hypersonic trajectory optimization.

The trajectory model, decision-vector layout, population initialization, and
fitness evaluation are shared with ``problems/hypersonic_pso``.  Only the
population update strategy is replaced by an LLM-generated HO update.
"""

import numpy as np

from problems.hypersonic_ho.shared_model import (
    LB,
    UB,
    evaluate_particle,
    init_population,
)


def evaluate_population(population):
    """Evaluate every hippopotamus in a population."""
    return np.asarray([evaluate_particle(position) for position in population])


def _validate_update(updated, population_shape):
    """Validate the contract of an LLM-generated HO update function."""
    if not isinstance(updated, (tuple, list)) or len(updated) != 2:
        raise ValueError("ho_update must return (new_pos, new_fitness)")

    new_pos = np.asarray(updated[0], dtype=float)
    new_fitness = np.asarray(updated[1], dtype=float)
    pop_size = population_shape[0]

    if new_pos.shape != population_shape:
        raise ValueError(
            f"ho_update returned positions with shape {new_pos.shape}; "
            f"expected {population_shape}"
        )
    if new_fitness.shape != (pop_size,):
        raise ValueError(
            f"ho_update returned fitness with shape {new_fitness.shape}; "
            f"expected {(pop_size,)}"
        )
    if not np.all(np.isfinite(new_pos)):
        raise ValueError("ho_update returned non-finite positions")
    if np.any(np.isnan(new_fitness)):
        raise ValueError("ho_update returned NaN fitness values")

    tolerance = 1e-10
    if np.any(new_pos < LB - tolerance) or np.any(new_pos > UB + tolerance):
        raise ValueError("ho_update returned positions outside the supplied bounds")

    return np.clip(new_pos, LB, UB), new_fitness


def run_ho(cfg, ho_update_fn, seed=42):
    """Run Hippopotamus Optimization on the shared trajectory model.

    ``cfg.pso_pop_size`` and ``cfg.pso_max_iter`` are deliberately reused so
    PSO and HO use the same population size and iteration budget.
    """
    pop_size = cfg.pso_pop_size
    max_iter = cfg.pso_max_iter

    np.random.seed(seed)
    pos = init_population(pop_size, seed)
    fitness = evaluate_population(pos)

    finite = np.isfinite(fitness)
    if not np.any(finite):
        return float("inf"), pos[0].copy()

    best_idx = int(np.argmin(fitness))
    best_fitness = float(fitness[best_idx])
    best_pos = pos[best_idx].copy()

    for iteration in range(max_iter):
        updated = ho_update_fn(
            pos,
            fitness,
            best_pos,
            best_fitness,
            LB,
            UB,
            iteration,
            max_iter,
            evaluate_particle,
        )
        pos, fitness = _validate_update(updated, pos.shape)

        iteration_best_idx = int(np.argmin(fitness))
        iteration_best = float(fitness[iteration_best_idx])
        if iteration_best < best_fitness:
            best_fitness = iteration_best
            best_pos = pos[iteration_best_idx].copy()

    return best_fitness, best_pos
