"""
ReEvo evaluation script for hypersonic trajectory PSO.

Usage: python eval.py <max_iter> <root_dir> <train|val>

Called by ReEvo framework as a subprocess.
The LLM-generated pso_update function is imported from gpt.py.
"""
import os
import sys
import numpy as np

# NumPy ≥2.0 移除了 np.math，LLM 代码常用 np.math.gamma
import math as _math
if not hasattr(np, 'math'):
    np.math = _math

from config import config
from pso_solver import run_pso

# 导入 LLM 生成的 pso_update 函数
# 优先使用 _v2（LLM 进化后的版本），回退到无后缀版本（种子函数）
try:
    from gpt import pso_update_v2 as pso_update
except ImportError:
    try:
        from gpt import pso_update
    except ImportError:
        raise ImportError(
            "No pso_update function found in gpt.py. "
            "Expected 'pso_update_v2' or 'pso_update'."
        )


def save_trajectory(best_position, fitness, output_path):
    """Simulate and save the complete trajectory for a PSO solution."""
    from integrator import simulate
    from pso_solver import INITIAL_STATE
    from physics import compute_density, compute_heat_flux, compute_lift, compute_drag
    from threats import (
        STRAIGHT_REFERENCE_THREAT,
        compute_cumulative_threat,
        compute_threat_history,
        normalized_threat_exposure,
    )

    n_nodes = config.n_nodes
    alpha_nodes = best_position[:n_nodes]
    sigma_nodes = best_position[n_nodes:2 * n_nodes]
    tf = best_position[-1]
    states, controls = simulate(alpha_nodes, sigma_nodes, tf, INITIAL_STATE)

    # 转换为有量纲物理量
    if config.normalized:
        r = states[:, 0] * config.r0
        V_arr = states[:, 3] * config.vc
    else:
        r = states[:, 0]
        V_arr = states[:, 3]
    h = r - config.r0
    lon = states[:, 1]
    lat = states[:, 2]
    gamma = states[:, 4]
    psi = states[:, 5]

    alpha_deg = controls[:, 0]
    sigma_deg = controls[:, 1]
    t = np.linspace(0, tf, len(h))

    # 计算路径约束
    rho = np.array([compute_density(hi) for hi in h])
    q_dot = np.array([compute_heat_flux(rho[i], V_arr[i]) for i in range(len(V_arr))])
    q = 0.5 * rho * V_arr ** 2
    L_val = np.array([compute_lift(alpha_deg[i], V_arr[i], rho[i]) for i in range(len(V_arr))])
    D_val = np.array([compute_drag(alpha_deg[i], V_arr[i], rho[i]) for i in range(len(V_arr))])
    load_factor = np.sqrt(L_val ** 2 + D_val ** 2) / (config.mass * config.g0)
    threat = compute_threat_history(lon, lat)
    threat_cumulative = compute_cumulative_threat(lon, lat, tf)
    threat_exposure = normalized_threat_exposure(lon, lat, tf)

    np.savez(output_path,
             t=t, h=h, V=V_arr, lon=lon, lat=lat, gamma=gamma, psi=psi,
             alpha=alpha_deg, sigma=sigma_deg,
             q_dot=q_dot, q=q, load_factor=load_factor, rho=rho,
             threat=threat, threat_cumulative=threat_cumulative,
             threat_reference=STRAIGHT_REFERENCE_THREAT,
             threat_exposure=threat_exposure,
             threat_centers_deg=np.asarray(config.threat_centers_deg),
             threat_sigmas_deg=np.asarray(config.threat_sigmas_deg),
             states=states, controls=controls,
             fitness=fitness,
             alpha_nodes=alpha_nodes, sigma_nodes=sigma_nodes, tf=tf)
    print(f"[*] Best trajectory saved to {output_path} (fitness={fitness:.4f})")


def main():
    if len(sys.argv) < 4:
        print(f"Usage: {sys.argv[0]} <max_iter> <root_dir> <train|val>")
        sys.exit(1)

    problem_size = int(sys.argv[1])   # 由 cfg 的 problem_size 传入 (=50)
    root_dir = sys.argv[2]            # 项目根目录
    mood = sys.argv[3]                # 'train' 或 'val'

    assert mood in ['train', 'val'], f"Unknown mood: {mood}"

    print(f"[*] Running hypersonic PSO evaluation (mood={mood}, max_iter={problem_size})")
    print(f"[*] root_dir={root_dir}")

    if mood == 'train':
        # 训练模式: 单次确定性运行
        best_fitness, best_position = run_pso(
            cfg=config,
            pso_update_fn=pso_update,
            seed=42,
        )
        n_nodes = config.n_nodes
        print(f"[*] Best position: alpha_last={best_position[n_nodes - 1]:.2f}, "
              f"sigma_last={best_position[2 * n_nodes - 1]:.2f}, "
              f"T_f={best_position[-1]:.0f}")
        print("[*] best alpha control values:")
        print(np.array2string(best_position[:n_nodes], precision=4, suppress_small=True, max_line_width=120, floatmode='fixed'))
        print("[*] best sigma control values:")
        print(np.array2string(best_position[n_nodes:2 * n_nodes], precision=4, suppress_small=True, max_line_width=120, floatmode='fixed'))
        print("[*] best T_f value:")
        print(best_position[-1])

        # 仅种子个体设置该环境变量，避免其他训练个体覆盖轨迹文件。
        trajectory_output = os.environ.get("REEVO_TRAJECTORY_OUTPUT")
        if trajectory_output:
            save_trajectory(best_position, best_fitness, trajectory_output)

        print("[*] Best fitness:")
        print(best_fitness)   # ← ReEvo 解析此行作为 meta-objective

    else:  # mood == 'val'
        # 验证模式: 多次运行取平均，并捕获最优轨迹
        fitnesses = []
        best_overall_fitness = float('inf')
        best_overall_position = None

        for seed in range(42, 44):
            print(f"[*] Validation run {seed-41}/10 ...")
            val, best_pos = run_pso(
                cfg=config,
                pso_update_fn=pso_update,
                seed=seed,
            )
            print(f"[*] Validation run {seed-41}/10: fitness={val:.2f}")
            fitnesses.append(val)
            if val < best_overall_fitness:
                best_overall_fitness = val
                best_overall_position = best_pos.copy()

        mean_fitness = np.mean(fitnesses)
        std_fitness = np.std(fitnesses)
        print(f"[*] Validation over 10 runs: mean={mean_fitness:.2f}, std={std_fitness:.2f}")
        print("[*] Mean fitness:")
        print(mean_fitness)

        # ==== 用最优解生成并保存完整轨迹 ====
        save_trajectory(best_overall_position, best_overall_fitness, "best_trajectory.npz")


if __name__ == "__main__":
    main()
