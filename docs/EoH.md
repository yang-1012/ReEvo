# Copyright (c) 2026 Fei Liu. MIT License.
# Project: https://github.com/FeiLiu36/EoH
# Citation: Fei Liu, Xialiang Tong, Mingxuan Yuan, Xi Lin, Fu Luo, Zhenkun Wang, Zhichao Lu,
#           Qingfu Zhang, Evolution of Heuristics: Towards Efficient Automatic Algorithm Design
#           Using Large Language Model, Forty-first International Conference on Machine Learning
#           (ICML), 2024.

import hashlib
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'eoh', 'src'))

from eoh import BaseProblem

# ── Shared physics (constants + dynamics) — no dependency on v1 ────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from shared.hyper_dynamics import HyperDynamics, Config

# Convenience aliases for readability in this module
MASS = Config.MASS
S_REF = Config.S_REF
R_EARTH = Config.R_EARTH
G0 = Config.G0
RHO0 = Config.RHO0
H_SCALE = Config.H_SCALE
OMEGA_E = Config.OMEGA_E
VSOUND = Config.VSOUND
FLIGHT_R = Config.FLIGHT_R
ALPHA_MIN, ALPHA_MAX = Config.ALPHA_MIN, Config.ALPHA_MAX
SIGMA_MIN, SIGMA_MAX = Config.SIGMA_MIN, Config.SIGMA_MAX

# ── numpy >= 2.0 removed np.math; provide fallback for LLM code ───────
# LLM-generated Levy-flight strategies often use np.math.gamma.
# This shim prevents "AttributeError: module 'numpy' has no attribute 'math'".
import math as _math
if not hasattr(np, 'math'):
    np.math = _math

# ======================================================================
# 传统 PSO + 直接打靶法 的适应度配置
# 参考: my_prob.md
# ======================================================================

# ── 约束限制 ──────────────────────────────────────────────────────────
HEAT_FLUX_MAX = Config.HEAT_FLUX_MAX      # 驻点热流 ≤ 1 MW/m²
DYN_PRESS_MAX = Config.DYN_PRESS_MAX      # 动压 ≤ 500 kPa
G_LOAD_MAX    = Config.G_LOAD_MAX        # 过载 ≤ 6 g

# ── 终端误差归一化系数与权重 ─────────────────────────────────────────
# finalFlag = [1,1,1,1,0,0]  只约束 r, λ, φ, V
# finalWeights = [1, 100, 100, 1, 0.4438, 0.4438]
# 形如 |Δx/归一化系数| × 权重
W_TERM_R   = Config.W_TERM_R      # Δr/1000
W_TERM_LON = Config.W_TERM_LON   # Δλ
W_TERM_LAT = Config.W_TERM_LAT    # Δφ
W_TERM_V   = Config.W_TERM_V      # ΔV/100

# ── 路径约束权重 (共用 0.2488) ───────────────────────────────────────
# 热流 dQ/100000, 动压 q/10000, 过载 n
W_PATH = Config.W_PATH

# ── 控制平滑与轨迹平滑权重 (共用 0.0762) ─────────────────────────────
W_CONTROL = Config.W_CONTROL     # dα_avg, dσ_avg
W_SMOOTH  = Config.W_SMOOTH     # track, dTrack

# ── 飞行时间权重
W_TIME = Config.W_TIME

class PSOTrajOptimization(BaseProblem):
    """EoH task: evolve the PSO velocity update rule for hypersonic glide trajectory optimisation.

    **参数化 (传统直接打靶法)**

    每个粒子编码 41 个优化变量:
      [α₁ … α₂₀, σ₁ … σ₂₀, T_f]
        α ∈ [5°, 25°], σ ∈ [-80°, 80°], T_f ∈ [500, 1200] s

    控制节点在归一化时间 τ = t/T_f 上等距分布，线性插值。
    轨迹积分使用 1000 步 RK4 (球形旋转地球 3-DOF 模型)。

    **适应度 (越小越好)**
      term_cost  = |Δr|/1000×1 + |Δλ|×100 + |Δφ|×100 + |ΔV|/100×1
      path_cost  = max(dQ)/100000×0.2488 + max(q)/10000×0.2488 + max(n)×0.2488
      ctrl_cost  = (avg|dα/dt| + avg|dσ/dt|)×0.0762
      smooth_cost= (mean|γ| + mean|normal_load_dev|)×0.0762
      total      = term + path + ctrl + smooth
    """

    # ── 直接打靶参数 ─────────────────────────────────────────────────
    N_NODES  = 20               # 每通道控制节点数 (与 LLM 模板、plot_trajectory 一致)
    N_STEPS  = 1000             # 积分步数 (对应 stateD=1000)
    DIM      = 2 * N_NODES + 1  # 41 = 20α + 20σ + T_f
    T_F_MIN  = 500.0            # 终端时间下界 (s)
    T_F_MAX  = 1500.0           # 终端时间上界 (s)

    # ── PSO 内层配置 (EoH 评估时使用) ────────────────────────────────
    PSO_POP_SIZE   = 20
    PSO_ITERATIONS = 50
    V_MAX_RATIO    = 0.2

    # ── LLM 模板 ──────────────────────────────────────────────────────
    template_program = f'''
import numpy as np
import math

def update_velocity(
    velocities: np.ndarray,
    positions: np.ndarray,
    pbest_positions: np.ndarray,
    pbest_fitness: np.ndarray,
    gbest_position: np.ndarray,
    gbest_fitness: float,
    w: float,
    c1: float,
    c2: float,
    bounds: np.ndarray,
    iteration: int,
    max_iterations: int,
) -> np.ndarray:
    """Design a PSO velocity update rule for a {DIM}-dimensional trajectory optimisation problem.

    Dimensions consist of {N_NODES} AoA nodes, {N_NODES} bank-angle nodes, and
    1 flight time — each with distinct bounds (see bounds param),
    so dimension-aware strategies may help.

    The standard PSO baseline is shown below.

    Args:
        velocities:      (pop_size, {DIM}) current velocities.
        positions:       (pop_size, {DIM}) current positions.
        pbest_positions: (pop_size, {DIM}) personal best positions.
        pbest_fitness:   (pop_size,) personal best fitness (lower=better).
        gbest_position:  ({DIM},) global best.
        gbest_fitness:   float, global best fitness.
        w:               inertia weight (0.729).
        c1:              cognitive coefficient (1.494).
        c2:              social coefficient (1.494).
        bounds:          ({DIM}, 2) each row [lower, upper].
        iteration:       current iteration (0-based).
        max_iterations:  total iterations.

    Returns:
        new_velocities: (pop_size, {DIM}) updated velocities.
    """
    pop_size, dim = velocities.shape
    r1 = np.random.rand(pop_size, dim)
    r2 = np.random.rand(pop_size, dim)
    cognitive = c1 * r1 * (pbest_positions - positions)
    social    = c2 * r2 * (gbest_position  - positions)
    return w * velocities + cognitive + social
'''
    task_description = (
        f"Design a novel PSO velocity update rule for a {DIM}-dimensional "
        f"trajectory optimisation problem ({N_NODES} AoA nodes + {N_NODES} bank-angle "
        f"nodes + 1 flight time, each with distinct bounds). "
        f"Fitness aggregates terminal error, path constraint violations, "
        f"control smoothness, and flight time (lower is better). "
        f"The standard PSO update v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x) "
        f"is a starting point – use iteration, fitness, and swarm diversity "
        f"to design more effective strategies."
    )

    # ── 构造器 ────────────────────────────────────────────────────────
    def __init__(self, timeout: int = 120, n_processes: int = 1, cache_dir: str = None):
        super().__init__(timeout=timeout, n_processes=n_processes)

        # 控制序列缓存目录（由 runEoH.py 传入），子进程内写文件供父进程读取
        self._cache_dir = cache_dir

        self.initial_state = np.array([
            R_EARTH + 100000.0,     # r = R_EARTH + 100 km
            np.deg2rad(160.0),      # lon  160.0°
            np.deg2rad(25.0),       # lat  25°
            7200.0,                 # v    7200 m/s
            np.deg2rad(-2.0),       # gamma  -2°
            np.deg2rad(58.0),       # psi   58°
        ])
        self.target = np.array([
            np.deg2rad(232.0),      # target lon 232°E
            np.deg2rad(37.0),       # target lat 37°N
            20000.0,                # target altitude 20 km
            1000.0,                 # target velocity 1000 m/s
        ])

        # 变量边界: 20α + 20σ + T_f
        bounds_list = [[ALPHA_MIN, ALPHA_MAX]] * self.N_NODES
        bounds_list += [[SIGMA_MIN, SIGMA_MAX]] * self.N_NODES
        bounds_list += [[self.T_F_MIN, self.T_F_MAX]]
        self.bounds = np.array(bounds_list, dtype=float)

        # 默认合理初始剖面
        self.default_pos = np.concatenate([
            np.linspace(15.0, 7.0, self.N_NODES),      # α 递减
            np.linspace(40.0, -30.0, self.N_NODES),     # σ 渐变
            [800.0],                                     # T_f 中间值
        ])

    # ==================================================================
    # 轨迹仿真与适应度计算 (直接打靶法)
    # ==================================================================

    def _trajectory_fitness(self, position: np.ndarray) -> float:
        """解码粒子 → 插值控制 → RK4 积分 → 适应度 (越小越好).

        返回 inf 表示无效轨迹.
        """
        alpha_nodes = position[:self.N_NODES]
        sigma_nodes = position[self.N_NODES:2*self.N_NODES]
        T_f = float(np.clip(position[-1], self.T_F_MIN, self.T_F_MAX))

        # 控制节点在真实时间轴上的位置 (0 ~ T_f)
        t_nodes = np.linspace(0.0, T_f, self.N_NODES)
        # 积分步长 (对应归一化时间 1/(N_STEPS-1) × T_f)
        dt = T_f / (self.N_STEPS - 1)

        state = self.initial_state.copy().astype(float)

        # 记录用于平滑度计算
        gamma_hist = []   # γ 序列
        load_hist  = []   # |(V²/r - g) + L/m| 序列
        alpha_hist = []   # 实际控制量序列
        sigma_hist = []

        # 路径约束峰值
        peak_heat = 0.0
        peak_q    = 0.0
        peak_n    = 0.0

        step = 0
        for step in range(self.N_STEPS - 1):
            t = step * dt

            # 线性插值当前时刻控制量
            alpha = float(np.interp(t, t_nodes, alpha_nodes))
            sigma = float(np.interp(t, t_nodes, sigma_nodes))
            alpha_hist.append(alpha)
            sigma_hist.append(sigma)

            h = state[0] - R_EARTH
            if h < 0.0:
                break
            rho = HyperDynamics.compute_atmosphere(h)

            # 气动力
            L, D = HyperDynamics.compute_aero(alpha, rho, state[3])

            # ── 路径约束 ───────────────────────────────────────────
            heat_flux = HyperDynamics.compute_heat_flux(rho, state[3])
            q = 0.5 * rho * state[3] ** 2
            L_bar = L / (MASS * G0)
            D_bar = D / (MASS * G0)
            n = np.sqrt(L_bar ** 2 + D_bar ** 2)
            peak_heat = max(peak_heat, heat_flux)
            peak_q    = max(peak_q, q)
            peak_n    = max(peak_n, n)

            # ── 轨迹平滑记录 ───────────────────────────────────────
            gamma_hist.append(state[4])
            g_local = G0 * (R_EARTH / state[0]) ** 2
            load_hist.append(abs(state[3] ** 2 / state[0] - g_local + L / MASS))

            # RK4 积分一步
            state = HyperDynamics.rk4_step(state, alpha, sigma, dt)

            # 到达目标高度 → 终止
            if state[0] - R_EARTH <= self.target[2]:
                break

        flight_time = (step + 1) * dt

        # ==============================================================
        # 1. 终端误差 (只约束 r, λ, φ, V)
        # ==============================================================
        r_end, lon_end, lat_end, v_end, _, _ = state
        h_end = r_end - R_EARTH

        term_cost = (
            abs(h_end - self.target[2]) / 1000 * W_TERM_R
            + abs(lon_end - self.target[0])        * W_TERM_LON
            + abs(lat_end - self.target[1])        * W_TERM_LAT
            + abs(v_end - self.target[3]) / 100 * W_TERM_V
        )

        # ==============================================================
        # 2. 路径约束 (取峰值, 归一化, 加权)
        # ==============================================================
        path_cost = (
            peak_heat / 100000.0 * W_PATH
            + peak_q / 10000.0   * W_PATH
            + peak_n             * W_PATH
        )

        # ==============================================================
        # 3. 控制平滑度 (平均变化率 dα_avg, dσ_avg)
        # ==============================================================
        dalpha_total = float(np.sum(np.abs(np.diff(alpha_hist)))) if len(alpha_hist) > 1 else 0.0
        dsigma_total = float(np.sum(np.abs(np.diff(sigma_hist)))) if len(sigma_hist) > 1 else 0.0

        if flight_time > 1e-6:
            dalpha_avg = dalpha_total / flight_time
            dsigma_avg = dsigma_total / flight_time
        else:
            dalpha_avg = dsigma_avg = 0.0

        control_cost = (dalpha_avg + dsigma_avg) * W_CONTROL

        # ==============================================================
        # 4. 轨迹平滑度 (mean|γ|, mean|normal_load|)
        # ==============================================================
        if len(gamma_hist) > 0:
            track  = float(np.mean(np.abs(gamma_hist)))
            dtrack = float(np.mean(load_hist))
        else:
            track = dtrack = 0.0

        smooth_cost = (track + dtrack) * W_SMOOTH

                # ==============================================================
        # 5. 终端飞行时间 (flight_time)
        # ==============================================================

        time_cost = flight_time / 1000 * W_TIME

        # ==============================================================
        # 总代价: 越小越好 (EoH 直接返回此值)
        # ==============================================================
        return float(term_cost + path_cost + control_cost + smooth_cost + time_cost) 

    # ==================================================================
    # PSO 内循环 (使用进化的速度更新规则)
    # ==================================================================

    def _run_pso(self, update_velocity_fn) -> tuple:
        """运行完整 PSO, 返回 (最优适应度, 最优控制序列)."""
        lo = self.bounds[:, 0]
        hi = self.bounds[:, 1]
        v_max = self.V_MAX_RATIO * (hi - lo)
        pop_size = self.PSO_POP_SIZE
        dim = self.DIM

        rng = np.random.RandomState(42)

        # ── 种群初始化 ───────────────────────────────────────────────
        positions = np.tile(self.default_pos, (pop_size, 1))
        positions[:, :self.N_NODES] += rng.randn(pop_size, self.N_NODES) * 3.0
        positions[:, self.N_NODES:2*self.N_NODES] += rng.randn(pop_size, self.N_NODES) * 15.0
        positions[:, -1] = rng.uniform(self.T_F_MIN, self.T_F_MAX, pop_size)
        positions = np.clip(positions, lo, hi)

        velocities = rng.uniform(-v_max, v_max, (pop_size, dim))

        # ── 初始评估 ─────────────────────────────────────────────────
        fitness = np.array([self._trajectory_fitness(p) for p in positions])
        fitness[~np.isfinite(fitness)] = 1e10

        pbest_positions = positions.copy()
        pbest_fitness = fitness.copy()
        gbest_idx = int(np.argmin(pbest_fitness))
        gbest_position = pbest_positions[gbest_idx].copy()
        gbest_fitness = float(pbest_fitness[gbest_idx])

        # ── PSO 主迭代 ───────────────────────────────────────────────
        for iteration in range(self.PSO_ITERATIONS):
            try:
                new_vel = update_velocity_fn(
                    velocities.copy(),
                    positions.copy(),
                    pbest_positions.copy(),
                    pbest_fitness.copy(),
                    gbest_position.copy(),
                    gbest_fitness,
                    0.729, 1.494, 1.494,
                    self.bounds,
                    iteration,
                    self.PSO_ITERATIONS,
                )
            except Exception:
                return float('inf'), self.default_pos.copy()

            new_vel = np.asarray(new_vel, dtype=float)
            if new_vel.shape != (pop_size, dim):
                return float('inf'), self.default_pos.copy()

            velocities = np.clip(new_vel, -v_max, v_max)
            positions = positions + velocities
            positions = np.clip(positions, lo, hi)

            # 评估新一代
            fitness = np.array([self._trajectory_fitness(p) for p in positions])
            fitness[~np.isfinite(fitness)] = 1e10

            # 更新个体最优
            improved = fitness < pbest_fitness
            pbest_positions[improved] = positions[improved].copy()
            pbest_fitness[improved] = fitness[improved]

            # 更新全局最优
            best_idx = int(np.argmin(pbest_fitness))
            if pbest_fitness[best_idx] < gbest_fitness:
                gbest_fitness = float(pbest_fitness[best_idx])
                gbest_position = pbest_positions[best_idx].copy()

        return gbest_fitness, gbest_position

    # ==================================================================
    # EoH 评估接口
    # ==================================================================

    def evaluate_program(self, program_str: str, callable_func) -> float | None:
        """运行 PSO + 进化的速度更新规则, 返回最优适应度."""
        try:
            best_fitness, best_control = self._run_pso(callable_func)
            # 将最优控制序列写入缓存文件（子进程内写，父进程读）
            # 注意: 使用 hashlib.md5 而非 hash()，因为 Python 的 hash() 在不同
            #       进程间结果不同（PYTHONHASHSEED 随机化）。
            if self._cache_dir and np.isfinite(best_fitness):
                code_hash = hashlib.md5(program_str.encode()).hexdigest()
                np.save(os.path.join(self._cache_dir, f"control_{code_hash}.npy"), best_control)
            return float(best_fitness) if np.isfinite(best_fitness) else None
        except Exception:
            return None
