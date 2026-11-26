"""
Physical computation functions for CAV-H hypersonic reentry.
Constants are imported from config at module level.
All functions are pure (no side effects, no global state).
"""
import numpy as np
from numba import njit

from config import config

# ---- 模块级常量绑定 ----
R_EARTH = config.r0
G0 = config.g0
RHO0 = config.rho0
H_SCALE = config.h_scale
S_REF = config.s_ref
MASS = config.mass
R_NOSE = config.r_nose
V_SOUND = config.v_sound


@njit(cache=True)
def compute_density(h: float) -> float:
    """指数大气模型 ρ(h) = ρ₀ · exp(-h / H)

    Args:
        h: 海拔高度 (m)
    Returns:
        大气密度 (kg/m³)
    """
    return RHO0 * np.exp(-h / H_SCALE)


@njit(cache=True)
def compute_coeffs(alpha_deg: float, V: float) -> tuple[float, float]:
    """CAV-H 升力/阻力系数经验公式

    Args:
        alpha_deg: 攻角 (°)
        V: 速度 (m/s)
    Returns:
        (Cl, Cd) 升力系数和阻力系数
    """
    alpha_rad = np.deg2rad(alpha_deg)
    Ma = V / V_SOUND
    Cl = 2.9451 * alpha_rad + 0.2949 * np.exp(-0.00033943 * Ma) - 0.2355
    Cd = 2.3795 * alpha_rad ** 2 + 0.3983 * np.exp(-0.0010794 * Ma) + 0.0234
    return Cl, Cd


@njit(cache=True)
def compute_lift(alpha_deg: float, V: float, rho: float) -> float:
    """升力 L = 0.5 · ρ · V² · S_ref · Cl

    Args:
        alpha_deg: 攻角 (°)
        V: 速度 (m/s)
        rho: 大气密度 (kg/m³)
    Returns:
        升力 (N)
    """
    Cl, _ = compute_coeffs(alpha_deg, V)
    return 0.5 * rho * V ** 2 * S_REF * Cl


@njit(cache=True)
def compute_drag(alpha_deg: float, V: float, rho: float) -> float:
    """阻力 D = 0.5 · ρ · V² · S_ref · Cd

    Args:
        alpha_deg: 攻角 (°)
        V: 速度 (m/s)
        rho: 大气密度 (kg/m³)
    Returns:
        阻力 (N)
    """
    _, Cd = compute_coeffs(alpha_deg, V)
    return 0.5 * rho * V ** 2 * S_REF * Cd


@njit(cache=True)
def compute_heat_flux(rho: float, V: float) -> float:
    """Sutton-Graves 驻点热流密度

    Args:
        rho: 大气密度 (kg/m³)
        V: 速度 (m/s)
    Returns:
        热流密度 (W/m²)
    """
    k = 1.7415e-4
    return k * np.sqrt(rho / R_NOSE) * V ** 2.85
