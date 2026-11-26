"""
PSO solver for hypersonic trajectory optimization.
The core function `run_pso` calls an LLM-generated `pso_update_fn`
to evolve velocity update strategies.
"""
import numpy as np

from config import config
from integrator import simulate
from fitness import compute_fitness

# ---- 模块级常量绑定 ----
R_EARTH = config.r0
VC = config.vc
T0 = config.t0

# 维度
DIM_ALPHA = config.n_nodes
DIM_SIGMA = config.n_nodes
DIM_TF = 1
DIM = DIM_ALPHA + DIM_SIGMA + DIM_TF

# 控制边界
LB = np.array([config.alpha_min] * DIM_ALPHA
              + [config.sigma_min] * DIM_SIGMA
              + [config.tf_min])
UB = np.array([config.alpha_max] * DIM_ALPHA
              + [config.sigma_max] * DIM_SIGMA
              + [config.tf_max])

# 初始状态 (无量纲)
INITIAL_STATE = np.array([
    1.0 + config.init_h / R_EARTH,
    np.deg2rad(config.init_lon_deg),
    np.deg2rad(config.init_lat_deg),
    config.init_v / VC,
    np.deg2rad(config.init_gamma_deg),
    np.deg2rad(config.init_psi_deg),
])

# 默认初始剖面
DEFAULT_ALPHA = np.linspace(15.0, 7.0, DIM_ALPHA)
DEFAULT_SIGMA = np.linspace(40.0, -30.0, DIM_SIGMA)
DEFAULT_TF = 800.0


def init_population(pop_size, seed):
    """围绕默认剖面加噪声初始化种群

    Args:
        pop_size: 粒子数
        seed:     随机种子
    Returns:
        (pop_size, DIM) 种群位置矩阵
    """
    rng = np.random.RandomState(seed)
    pop = np.zeros((pop_size, DIM))

    for i in range(pop_size):
        alpha = DEFAULT_ALPHA + rng.randn(DIM_ALPHA) * 3.0
        sigma = DEFAULT_SIGMA + rng.randn(DIM_SIGMA) * 15.0
        tf_i = rng.uniform(config.tf_min, config.tf_max)
        pop[i] = np.concatenate([alpha, sigma, [tf_i]])

    return np.clip(pop, LB, UB)


def evaluate_particle(position):
    """评估单个粒子的适应度

    Args:
        position: (DIM,) 粒子位置
            position[:DIM_ALPHA]                       = 攻角节点
            position[DIM_ALPHA:DIM_ALPHA + DIM_SIGMA] = 倾侧角节点
            position[-1]                              = 终端时间 T_f
    Returns:
        float: 适应度值，无效返回 inf
    """
    alpha_nodes = position[:DIM_ALPHA]
    sigma_nodes = position[DIM_ALPHA:DIM_ALPHA + DIM_SIGMA]
    tf = position[DIM - 1]

    states, controls = simulate(alpha_nodes, sigma_nodes, tf, INITIAL_STATE)
    return compute_fitness(states, controls, tf, alpha_nodes, sigma_nodes)


def run_pso(cfg, pso_update_fn, seed=42):
    """运行 PSO 主循环

    Args:
        cfg:            Config 实例（用于读取 PSO 参数）
        pso_update_fn:  LLM 生成的函数，签名为
            (vel, pos, pbest_pos, pbest_val, gbest_pos, gbest_val,
             lb, ub, iter_num, max_iter) -> new_vel
        seed:           随机种子
    Returns:
        best_fitness:  全局最优适应度
        best_position: 全局最优位置 (DIM,)
    """
    pop_size = cfg.pso_pop_size
    max_iter = cfg.pso_max_iter

    np.random.seed(seed)

    # ---- 初始化 ----
    pos = init_population(pop_size, seed)
    v_max = cfg.pso_v_max_ratio * (UB - LB)
    vel = np.random.uniform(-v_max, v_max, (pop_size, DIM))
    pbest_pos = pos.copy()
    pbest_val = np.full(pop_size, float('inf'))
    gbest_pos = np.zeros(DIM)
    gbest_val = float('inf')

    # 评估所有粒子
    for i in range(pop_size):
        fitness = evaluate_particle(pos[i])
        if fitness < pbest_val[i]:
            pbest_val[i] = fitness
            pbest_pos[i] = pos[i].copy()
        if fitness < gbest_val:
            gbest_val = fitness
            gbest_pos = pos[i].copy()

    # ---- 主循环 ----
    for iteration in range(max_iter):

        if not np.isfinite(gbest_val):
            return float("inf"), pos[0].copy()

        # 调用 LLM 生成的更新函数
        new_vel = pso_update_fn(
            vel, pos, pbest_pos, pbest_val,
            gbest_pos, gbest_val, LB, UB,
            iteration, max_iter,
        )

        # 钳制速度
        vel = np.clip(new_vel, -v_max, v_max)

        # 更新位置并钳制到边界
        pos = pos + vel
        pos = np.clip(pos, LB, UB)

        # ---- 评估更新后的粒子并更新最优值 ----
        for i in range(pop_size):
            fitness = evaluate_particle(pos[i])
            if fitness < pbest_val[i]:
                pbest_val[i] = fitness
                pbest_pos[i] = pos[i].copy()
            if fitness < gbest_val:
                gbest_val = fitness
                gbest_pos = pos[i].copy()

    return gbest_val, gbest_pos
