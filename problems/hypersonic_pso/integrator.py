"""
RK4 trajectory integrator with control interpolation.
"""
import numpy as np
from numba import njit

from config import config
from dynamics import dynamic

# ---- 模块级常量绑定 ----
N_STEPS = config.n_steps     # 积分步数
NORMALIZED = config.normalized
T0 = config.t0               # 特征时间 (仅无量纲时使用)


@njit(cache=True)
def interp(t, t_nodes, alpha_nodes, sigma_nodes):
    """线性插值获取当前时刻的控制值

    Args:
        t:               当前时间
        t_nodes:         控制节点时间位置数组 (N_NODES,)
        alpha_nodes:     攻角控制节点 (°)
        sigma_nodes:     倾侧角控制节点 (°)
    Returns:
        (alpha, sigma): 当前时刻的攻角和倾侧角
    """
    alpha = np.interp(t, t_nodes, alpha_nodes)
    sigma = np.interp(t, t_nodes, sigma_nodes)
    return alpha, sigma


@njit(cache=True)
def rk4_step(state, alpha, sigma, dt):
    """四阶 Runge-Kutta 单步积分

    dt 的单位必须与 EOM 一致：
      - 有量纲: dt 为物理秒
      - 无量纲: dt 为 τ = t/T0
    """
    k1 = dynamic(0, state, alpha, sigma)
    k2 = dynamic(0, state + 0.5 * dt * k1, alpha, sigma)
    k3 = dynamic(0, state + 0.5 * dt * k2, alpha, sigma)
    k4 = dynamic(0, state + dt * k3, alpha, sigma)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


@njit(cache=True)
def simulate(alpha_nodes, sigma_nodes, tf, initial_state):
    """完整轨迹积分

    在 [0, tf] (物理秒) 区间积分 N_STEPS 步。
    自动根据 NORMALIZED 标志处理时间单位的转换。

    Args:
        alpha_nodes:     攻角控制节点 (°), 形状 (N_NODES,)
        sigma_nodes:     倾侧角控制节点 (°), 形状 (N_NODES,)
        tf:              终端飞行时间 (s)
        initial_state:   初始状态 (6,)
    Returns:
        states:   状态历史 (N_STEPS, 6)
        controls: 控制历史 (N_STEPS, 2) = [alpha, sigma]
    """
    # 从实际输入推导节点数，避免配置变化后 Numba 缓存旧的模块级常量
    n_nodes = len(alpha_nodes)
    if len(sigma_nodes) != n_nodes:
        raise ValueError("alpha_nodes and sigma_nodes must have the same length")

    if NORMALIZED:
        # 无量纲形式: 时间轴转换为 τ = t / T0
        tf_tau = tf / T0
        dt = tf_tau / (N_STEPS - 1)
        t_nodes = np.linspace(0, tf_tau, n_nodes)
        t_eval = np.linspace(0, tf_tau, N_STEPS)
    else:
        # 有量纲形式: 时间轴为物理秒
        dt = tf / (N_STEPS - 1)
        t_nodes = np.linspace(0, tf, n_nodes)
        t_eval = np.linspace(0, tf, N_STEPS)

    states = np.zeros((N_STEPS, 6))
    controls = np.zeros((N_STEPS, 2))
    state = initial_state.copy()

    for i in range(N_STEPS):
        t = t_eval[i]
        alpha, sigma = interp(t, t_nodes, alpha_nodes, sigma_nodes)
        controls[i] = [alpha, sigma]
        states[i] = state

        if i < N_STEPS - 1:
            state = rk4_step(state, alpha, sigma, dt)

    return states, controls
