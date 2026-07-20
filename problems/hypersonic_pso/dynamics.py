"""
3-DOF rotating-Earth equations of motion for hypersonic reentry.
Provides both dimensional (SI) and dimensionless forms.
"""
import numpy as np

from config import config
from physics import (
    R_EARTH, G0, MASS, S_REF, V_SOUND,
    compute_density, compute_lift, compute_drag,
)

# ---- 模块级常量绑定 ----
OMEGA_E = config.omega_e       # 地球自转角速度
VC = config.vc                 # 特征速度
T0 = config.t0                 # 特征时间
OMEGA_BAR = config.omega_char  # 特征角速度
NORMALIZED = config.normalized  # 默认使用无量纲形式


def dynamic_dim(t, state, alpha_deg, sigma_deg):
    """有量纲 3-DOF 旋转地球运动方程 (SI 单位制)

    state = [r, lon, lat, V, gamma, psi]
        r:      地心距 (m)
        lon:    经度 (rad)
        lat:    纬度 (rad)
        V:      速度 (m/s)
        gamma:  航迹倾角 (rad)
        psi:    航向角 (rad)

    Args:
        t:         当前时间 (s)
        state:     6 维状态向量
        alpha_deg: 攻角 (°)
        sigma_deg: 倾侧角 (°)
    Returns:
        dstate/dt: 6 维状态导数
    """
    r, lon, lat, V, gamma, psi = state

    # 大气密度和气动力
    h = r - R_EARTH
    rho = compute_density(h)
    L = compute_lift(alpha_deg, V, rho)
    D = compute_drag(alpha_deg, V, rho)
    sigma = np.deg2rad(sigma_deg)

    # 重力加速度
    g = G0 * (R_EARTH / r) ** 2

    # 三角函数
    sin_g = np.sin(gamma)
    cos_g = np.cos(gamma)
    sin_p = np.sin(psi)
    cos_p = np.cos(psi)
    sin_phi = np.sin(lat)
    cos_phi = np.cos(lat)
    tan_phi = np.tan(lat)
    cos_s = np.cos(sigma)
    sin_s = np.sin(sigma)

    # dr/dt
    dr_dt = V * sin_g

    # dλ/dt
    dlon_dt = V * cos_g * sin_p / (r * cos_phi)

    # dφ/dt
    dphi_dt = V * cos_g * cos_p / r

    # dV/dt
    dV_dt = (
        -D / MASS
        - g * sin_g
        + OMEGA_E ** 2 * r * cos_phi * (sin_g * cos_phi - cos_g * sin_phi * cos_p)
    )

    # dγ/dt
    dgamma_dt = (
        L * cos_s / MASS
        + (V ** 2 / r - g) * cos_g
        + 2 * OMEGA_E * V * cos_phi * sin_p
        + OMEGA_E ** 2 * r * cos_phi * (cos_g * cos_phi + sin_g * sin_phi * cos_p)
    ) / V

    # dψ/dt
    dpsi_dt = (
        L * sin_s / (MASS * cos_g)
        + (V ** 2 / r) * cos_g * sin_p * tan_phi
        - 2 * OMEGA_E * V * (cos_phi * np.tan(gamma) * cos_p - sin_phi)
        + OMEGA_E ** 2 * r / cos_g * sin_phi * cos_phi * sin_p
    ) / V

    return np.array([dr_dt, dlon_dt, dphi_dt, dV_dt, dgamma_dt, dpsi_dt])


def dynamic_norm(tau, state, alpha_deg, sigma_deg):
    """无量纲 3-DOF 旋转地球运动方程

    归一化变量:
        r̄ = r / R0,  V̄ = V / Vc,  τ = t / T0,  Ω̄ = omega_e / omega_char
        D̄ = D / (m·G0),  L̄ = L / (m·G0)

    state = [r_bar, lon, lat, V_bar, gamma, psi]
        r_bar:  无量纲地心距 (r / R0)
        lon:    经度 (rad)
        lat:    纬度 (rad)
        V_bar:  无量纲速度 (V / Vc)
        gamma:  航迹倾角 (rad)
        psi:    航向角 (rad)

    Args:
        tau:        无量纲时间 (t / T0)
        state:      6 维归一化状态向量
        alpha_deg:  攻角 (°)
        sigma_deg:  倾侧角 (°)
    Returns:
        dstate/dtau: 无量纲状态导数
    """
    r_bar, lon, lat, V_bar, gamma, psi = state

    # 恢复有量纲量用于气动力计算
    r = r_bar * R_EARTH
    V = V_bar * VC
    h = r - R_EARTH
    rho = compute_density(h)
    L = compute_lift(alpha_deg, V, rho)
    D = compute_drag(alpha_deg, V, rho)
    sigma = np.deg2rad(sigma_deg)

    # 无量纲气动加速度
    D_bar = D / (MASS * G0)
    L_bar = L / (MASS * G0)

    # 无量纲地球自转角速度
    Omega_bar = OMEGA_E / OMEGA_BAR

    # 三角函数
    sin_g = np.sin(gamma)
    cos_g = np.cos(gamma)
    sin_p = np.sin(psi)
    cos_p = np.cos(psi)
    sin_phi = np.sin(lat)
    cos_phi = np.cos(lat)
    tan_phi = np.tan(lat)
    cos_s = np.cos(sigma)
    sin_s = np.sin(sigma)
    cos_g_safe = np.sign(cos_g) * max(abs(cos_g), 1e-12) if cos_g != 0 else 1e-12

    omega2_r_cosphi = Omega_bar ** 2 * r_bar * cos_phi

    # dr̄/dτ
    dr_dtau = V_bar * sin_g

    # dλ/dτ
    dlon_dtau = V_bar * cos_g * sin_p / (r_bar * cos_phi)

    # dφ/dτ
    dphi_dtau = V_bar * cos_g * cos_p / r_bar

    # dV̄/dτ
    dV_dtau = (
        -D_bar
        - sin_g / (r_bar ** 2)
        + omega2_r_cosphi * (sin_g * cos_phi - cos_g * sin_phi * cos_p)
    )

    # dγ/dτ
    dgamma_dtau = (
        L_bar * cos_s / V_bar
        + (V_bar / r_bar - 1.0 / (r_bar ** 2 * V_bar)) * cos_g
        + 2.0 * Omega_bar * cos_phi * sin_p
        + omega2_r_cosphi * (cos_g * cos_phi + sin_g * sin_phi * cos_p) / V_bar
    )

    # dψ/dτ
    dpsi_dtau = (
        L_bar * sin_s / (V_bar * cos_g_safe)
        + V_bar * cos_g * sin_p * tan_phi / r_bar
        - 2 * Omega_bar * (cos_phi * np.tan(gamma) * cos_p - sin_phi)
        + omega2_r_cosphi * sin_phi * sin_p / (cos_g_safe * V_bar)
    )

    return np.array([dr_dtau, dlon_dtau, dphi_dtau, dV_dtau, dgamma_dtau, dpsi_dtau])


def dynamic(t, state, alpha_deg, sigma_deg):
    """运动方程派发入口

    根据 config.normalized 自动选择有量纲或无量纲形式。

    Args:
        t:         时间 (s) 或有量纲时间 (τ)
        state:     6 维状态向量
        alpha_deg: 攻角 (°)
        sigma_deg: 倾侧角 (°)
    Returns:
        dstate/dt 或 dstate/dτ
    """
    if NORMALIZED:
        return dynamic_norm(t, state, alpha_deg, sigma_deg)
    else:
        return dynamic_dim(t, state, alpha_deg, sigma_deg)
