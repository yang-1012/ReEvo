"""
Multi-objective fitness function for hypersonic trajectory optimization.
Lower is better. Returns inf for invalid trajectories.
"""
import numpy as np
from numba import njit

from config import config
from physics import (
    R_EARTH, G0, MASS,
    compute_density, compute_lift, compute_drag, compute_heat_flux,
)
from threats import normalized_threat_exposure

# ---- 模块级常量绑定 ----
VC = config.vc
T0 = config.t0
NORMALIZED = config.normalized

# 目标点
TARGET_LON = np.deg2rad(config.target_lon_deg)
TARGET_LAT = np.deg2rad(config.target_lat_deg)
TARGET_ALT = config.target_alt
TARGET_V = config.target_v
TARGET_H = TARGET_ALT + R_EARTH  # 目标地心距

# 约束限值
Q_DOT_MAX = config.q_dot_max
Q_MAX = config.q_max
N_MAX = config.n_max

# 适应度权重
W_TERM_POS = config.w_term_pos
W_TERM_ALT = config.w_term_alt
W_TERM_VEL = config.w_term_vel
W_TERM_GAMMA = config.w_term_gamma
W_PATH = config.w_path
W_CTRL = config.w_ctrl
W_SMOOTH = config.w_smooth
W_TIME = config.w_time
W_THREAT = config.w_threat

# 约束归一化常数（与 prob.md 一致）
Q_DOT_NORM = 100000.0
Q_NORM = 10000.0


@njit(cache=True)
def _to_physical(states, controls):
    """将状态转换为有量纲物理量

    Args:
        states: (N_STEPS, 6) 状态轨迹
        controls: (N_STEPS, 2) 控制历史 [alpha, sigma]
    Returns:
        h, V, lon, lat, gamma, alpha_deg, sigma_deg, rho
    """
    if NORMALIZED:
        r = states[:, 0] * R_EARTH
        V = states[:, 3] * VC
    else:
        r = states[:, 0]
        V = states[:, 3]

    h = r - R_EARTH
    lon = states[:, 1]
    lat = states[:, 2]
    gamma = states[:, 4]
    alpha_deg = controls[:, 0]
    sigma_deg = controls[:, 1]

    return h, V, lon, lat, gamma, alpha_deg, sigma_deg


@njit(cache=True)
def compute_fitness(states, controls, tf, alpha_nodes=None, sigma_nodes=None):
    """计算综合适应度（越小越好）

    实现 prob.md 第 5 节的多目标加权代价函数。

    Args:
        states:       (N_STEPS, 6) 状态轨迹
        controls:     (N_STEPS, 2) 控制历史 [alpha, sigma]
        tf:           终端飞行时间 (s)
        alpha_nodes:  攻角控制节点 (N_NODES,)，为 None 时回退到原有插值计算
        sigma_nodes:  倾侧角控制节点 (N_NODES,)
    Returns:
        float: 综合适应度，无效轨迹返回 inf
    """
    # 检查有效性
    if np.any(np.isnan(states)) or np.any(np.isinf(states)):
        return float('inf')
    if np.any(np.isnan(controls)) or np.any(np.isinf(controls)):
        return float('inf')

    h, V, lon, lat, gamma, alpha_deg, sigma_deg = _to_physical(states, controls)

    # 检查触地
    if np.any(h < 0):
        return float('inf')

    # ==== 5.1 终端误差代价 F_term ====
    r_end = h[-1] + R_EARTH
    lon_end = lon[-1]
    lat_end = lat[-1]
    V_end = V[-1]

    dr_term = abs(r_end - TARGET_H)
    dlon_term = abs(lon_end - TARGET_LON)
    dlat_term = abs(lat_end - TARGET_LAT)
    dV_term = abs(V_end - TARGET_V)

    gamma_end = gamma[-1]

    term_cost = (
        dr_term / 1000.0 * W_TERM_ALT
        + dlon_term * W_TERM_POS
        + dlat_term * W_TERM_POS
        + dV_term / 100.0 * W_TERM_VEL
        + abs(gamma_end) * W_TERM_GAMMA
    )

    # ==== 5.2 路径约束代价 F_path ====
    rho = np.array([compute_density(hi) for hi in h])

    # 驻点热流
    q_dot = np.array([compute_heat_flux(rho[i], V[i]) for i in range(len(V))])
    # 动压
    q = 0.5 * rho * V ** 2

    # 过载 n = sqrt(L_bar² + D_bar²)，其中 L_bar = L/(mg), D_bar = D/(mg)
    L_val = np.array([compute_lift(alpha_deg[i], V[i], rho[i]) for i in range(len(V))])
    D_val = np.array([compute_drag(alpha_deg[i], V[i], rho[i]) for i in range(len(V))])
    load_factor = np.sqrt(L_val ** 2 + D_val ** 2) / (MASS * G0)

    path_cost = (
        np.max(q_dot) / Q_DOT_NORM * W_PATH
        + np.max(q) / Q_NORM * W_PATH
        + np.max(load_factor) * W_PATH
    )

    # ==== 5.3 控制平滑度代价 F_ctrl ====
    if alpha_nodes is not None and sigma_nodes is not None:
        # 节点间的跳变：直接惩罚相邻控制节点的差值
        dalpha_sum = 0.0
        dsigma_sum = 0.0
        for i in range(1, len(alpha_nodes)):
            dalpha_sum += abs(alpha_nodes[i] - alpha_nodes[i - 1])
        for i in range(1, len(sigma_nodes)):
            dsigma_sum += abs(sigma_nodes[i] - sigma_nodes[i - 1])
        n_intervals = len(alpha_nodes)  # 使用实际控制节点数作为归一化分母
        dalpha_avg = dalpha_sum / n_intervals
        dsigma_avg = dsigma_sum / n_intervals
    else:
        # 回退：插值步变化率（除以 tf）
        dalpha_sum = 0.0
        dsigma_sum = 0.0
        for i in range(1, len(alpha_deg)):
            dalpha_sum += abs(alpha_deg[i] - alpha_deg[i - 1])
        for i in range(1, len(sigma_deg)):
            dsigma_sum += abs(sigma_deg[i] - sigma_deg[i - 1])
        dalpha_avg = dalpha_sum / tf
        dsigma_avg = dsigma_sum / tf
    control_cost = (dalpha_avg + dsigma_avg) * W_CTRL

    # ==== 5.4 轨迹平滑度代价 F_smooth ====
    track = np.mean(np.abs(gamma))
    g_local = G0 * (R_EARTH / (h + R_EARTH)) ** 2
    cent_accel = V ** 2 / (h + R_EARTH)
    normal_load = np.abs(cent_accel - g_local) + L_val / MASS
    dtrack = np.mean(normal_load)
    smooth_cost = (track + dtrack) * W_SMOOTH

    # ==== 5.5 飞行时间代价 F_time ====
    time_cost = tf / 1000.0 * W_TIME

    # ==== 5.6 禁飞区威胁代价 F_threat ====
    # 对六个二维高斯威胁场求和后沿轨迹累计，并用直线参考轨迹归一化。
    threat_cost = normalized_threat_exposure(lon, lat, tf) * W_THREAT

    # ==== 5.7 总代价 ====
    total = term_cost + path_cost + control_cost + smooth_cost + time_cost + threat_cost
    return total
