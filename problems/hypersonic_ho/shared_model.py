"""Compatibility adapter for the legacy hypersonic trajectory modules.

The original ``hypersonic_pso`` implementation uses script-style absolute
imports (for example, ``from config import config``).  Loading those modules
through this adapter keeps one shared module instance while allowing the HO
files to use package-qualified imports that static analyzers can resolve.
"""

from importlib import import_module
from pathlib import Path
import sys


SHARED_PROBLEM_DIR = Path(__file__).resolve().parents[1] / "hypersonic_pso"
shared_path = str(SHARED_PROBLEM_DIR)
if shared_path not in sys.path:
    sys.path.insert(1, shared_path)

_config = import_module("config")
_integrator = import_module("integrator")
_physics = import_module("physics")
_pso_solver = import_module("pso_solver")
_threats = import_module("threats")

config = _config.config
simulate = _integrator.simulate
compute_density = _physics.compute_density
compute_drag = _physics.compute_drag
compute_heat_flux = _physics.compute_heat_flux
compute_lift = _physics.compute_lift

LB = _pso_solver.LB
UB = _pso_solver.UB
INITIAL_STATE = _pso_solver.INITIAL_STATE
evaluate_particle = _pso_solver.evaluate_particle
init_population = _pso_solver.init_population

STRAIGHT_REFERENCE_THREAT = _threats.STRAIGHT_REFERENCE_THREAT
compute_cumulative_threat = _threats.compute_cumulative_threat
compute_threat_history = _threats.compute_threat_history
normalized_threat_exposure = _threats.normalized_threat_exposure
