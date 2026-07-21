"""
Configuration for hypersonic glide reentry trajectory optimization.
All tunable parameters are centralized in the Config dataclass.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Config:
    # ---- 地球常数 ----
    r0: float = 6.378e6             # 地球半径 (m)
    g0: float = 9.8065              # 海平面重力加速度 (m/s²)
    mu: float = field(init=False)   # 引力常数 = g0 * r0² (m³/s²)
    omega_e: float = 7.2921159e-5   # 地球自转角速度 (rad/s)

    # ---- 大气模型 ----
    rho0: float = 1.2258            # 海平面密度 (kg/m³)
    h_scale: float = 7254.26        # 密度标高 (m)

    # ---- 飞行器参数 ----
    s_ref: float = 0.4839           # 参考面积 (m²)
    mass: float = 907.2             # 质量 (kg)
    r_nose: float = 0.3             # 头部曲率半径 (m)
    v_sound: float = 295.188        # 声速 (m/s)

    # ---- 无量纲化参数 ----
    vc: float = field(init=False)       # 特征速度 = sqrt(g0*r0) ≈ 7908 m/s
    t0: float = field(init=False)       # 特征时间 = sqrt(r0/g0) ≈ 806.5 s
    omega_char: float = field(init=False)  # 特征角速度 = sqrt(g0/r0) ≈ 0.00124 rad/s

    def __post_init__(self):
        self.mu = self.g0 * self.r0 ** 2
        self.vc = np.sqrt(self.g0 * self.r0)
        self.t0 = np.sqrt(self.r0 / self.g0)
        self.omega_char = np.sqrt(self.g0 / self.r0)

    # ---- 积分参数 ----
    n_steps: int = 1000             # 积分步数
    n_nodes: int = 20               # 控制节点数
    normalized: bool = True         # True=无量纲, False=有量纲

    # ---- 控制边界 ----
    alpha_min: float = 5.0          # 攻角下界 (°)
    alpha_max: float = 25.0         # 攻角上界 (°)
    sigma_min: float = -80.0        # 倾侧角下界 (°)
    sigma_max: float = 80.0         # 倾侧角上界 (°)
    tf_min: float = 500.0           # 飞行时间下界 (s)
    tf_max: float = 1500.0          # 飞行时间上界 (s)

    # ---- PSO 参数 ----
    pso_pop_size: int = 20
    pso_max_iter: int = 50
    pso_w: float = 0.729
    pso_c1: float = 1.494
    pso_c2: float = 1.494
    pso_v_max_ratio: float = 0.2

    # ---- 初始状态 ----
    init_h: float = 100e3           # 初始高度 (m)
    init_lon_deg: float = 160.0     # 初始经度 (°)
    init_lat_deg: float = 25.0      # 初始纬度 (°)
    init_v: float = 7200.0          # 初速度 (m/s)
    init_gamma_deg: float = -2.0    # 初始航迹倾角 (°)
    init_psi_deg: float = 58.0      # 初始航向角 (°)

    # ---- 目标点 ----
    target_lon_deg: float = 232.0   # 目标经度 (°)
    target_lat_deg: float = 37.0    # 目标纬度 (°)
    target_alt: float = 20000.0     # 目标高度 (m)
    target_v: float = 1000.0        # 目标速度 (m/s)

    # ---- 路径约束限值 ----
    q_dot_max: float = 1.0e6        # 驻点热流限值 (W/m²)
    q_max: float = 500.0e3          # 动压限值 (Pa)
    n_max: float = 6.0              # 过载限值 (g)

    # ---- 适应度权重 ----
    w_term_pos: float = 100.0
    w_term_alt: float = 1.0
    w_term_vel: float = 1.0
    w_term_gamma: float = 20.0
    w_path: float = 0.2488
    w_ctrl: float = 0.762
    w_smooth: float = 0.762
    w_time: float = 1.0


# 模块级单例
config = Config()
