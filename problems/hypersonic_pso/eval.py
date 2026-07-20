"""
ReEvo evaluation script for hypersonic trajectory PSO.

Usage: python eval.py <max_iter> <root_dir> <train|val>

Called by ReEvo framework as a subprocess.
The LLM-generated pso_update function is imported from gpt.py.
"""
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
        print(f"[*] Best position: alpha_last={best_position[19]:.2f}, "
              f"sigma_last={best_position[39]:.2f}, "
              f"T_f={best_position[40]:.0f}")
        print("[*] best alpha control values:")
        print(np.array2string(best_position[0:20], precision=4, suppress_small=True, max_line_width=120, floatmode='fixed'))
        print("[*] best sigma control values:")
        print(np.array2string(best_position[20:40], precision=4, suppress_small=True, max_line_width=120, floatmode='fixed'))
        print("[*] best T_f value:")
        print(best_position[40])
        print("[*] Best fitness:")
        print(best_fitness)   # ← ReEvo 解析此行作为 meta-objective

    else:  # mood == 'val'
        # 验证模式: 多次运行取平均
        fitnesses = []
        for seed in range(42, 44):
            print(f"[*] Validation run {seed-41}/10 ...")
            val, _ = run_pso(
                cfg=config,
                pso_update_fn=pso_update,
                seed=seed,
            )
            print(f"[*] Validation run {seed-41}/10: fitness={val:.2f}")
            fitnesses.append(val)

        mean_fitness = np.mean(fitnesses)
        std_fitness = np.std(fitnesses)
        print(f"[*] Validation over 10 runs: mean={mean_fitness:.2f}, std={std_fitness:.2f}")
        print("[*] Mean fitness:")
        print(mean_fitness)


if __name__ == "__main__":
    main()
