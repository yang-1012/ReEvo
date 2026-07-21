# ReEvo 框架 + 高超声速轨迹优化

## 项目概述

基于 [ReEvo](https://github.com/ai4co/reevo) (NeurIPS 2024) 框架，使用 LLM 自动设计启发式算法来解决连续最优控制问题。当前研究载体为**高超声速滑翔再入轨迹优化**，当前选用的底层启发式算法为 **PSO (Particle Swarm Optimization)**，后续会更换为其他启发式算法（GA、DE 等）作为科研对比。

**核心思想**：LLM 生成启发式更新规则代码（如 `pso_update_v2`），ReEvo 通过进化搜索 + 短/长期反思机制不断改进该代码，使得底层优化器能找到更好的轨迹。

## 问题背景

高超声速滑翔飞行器（CAV-H 类）以约 100 km 高度、7 km/s 速度进入大气层，需滑翔约 4000 km 到达目标点。这是一个**连续时间最优控制问题**，通过**直接打靶法**参数化为有限维优化问题。

### 优化变量（41 维）

| 变量 | 维度 | 范围 | 说明 |
|------|------|------|------|
| 攻角节点 α₁…α₂₀ | 20 | [5°, 25°] | 调节升阻比，控制能量衰减 |
| 倾侧角节点 σ₁…σ₂₀ | 20 | [−80°, 80°] | 改变升力方向，控制水平机动 |
| 终端飞行时间 T_f | 1 | [500, 1500] s | |
| **总计** | **41** | | |

控制量沿时间等距取 20 个节点，中间时刻通过线性插值获得，然后 RK4 积分 1000 步生成完整轨迹。

### 初始状态 → 目标状态

```
初始: h₀ = 100 km, λ₀ = 160° E, φ₀ = 25° N, V₀ = 7200 m/s, γ₀ = −2°, ψ₀ = 58°
目标: h_f = 20 km, λ_f = 232° E, φ_f = 37° N, V_f = 1000 m/s
```

### 动力学

3-DOF 旋转地球运动方程，有量纲与无量纲两种形式（`config.normalized=True` 为无量纲）。包含重力、升力、阻力、离心力、科里奥利力。程序自动切换。

### 约束限值

| 约束 | 限值 | 说明 |
|------|------|------|
| 驻点热流 `q_dot_max` | ≤ 1.0 MW/m² | 热防护承受能力 |
| 动压 `q_max` | ≤ 500 kPa | 结构强度 |
| 过载 `n_max` | ≤ 6.0 g | 有效载荷承受能力 |

### 适应度函数（越小越好）

```
F_total = F_term(终端误差) + F_path(路径约束) + F_ctrl(控制平滑) + F_smooth(轨迹平滑) + F_time(飞行时间)
```

经纬度误差权重最高（各 100），路径约束权重 0.2488，平滑度权重 0.0762。
**注意：路径约束为软约束**——约束超标不会直接返回 inf，而是通过适应度引导。可能导致热流超标。

### 物理常数

| 参数 | 值 | 单位 |
|------|-----|------|
| 地球半径 R_EARTH | 6,378,000 | m |
| 海平面重力 G₀ | 9.8065 | m/s² |
| 自转角速度 ωₑ | 7.29×10⁻⁵ | rad/s |
| 密度标高 H | 7254.26 | m |
| 特征速度 Vc | ≈7,908 | m/s |
| 特征时间 T₀ | ≈806.5 | s |

## 运行方式

### 基本运行
```bash
python main.py algorithm=reevo problem=hypersonic_pso
```

### 常用配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_fe` | 8 | 最大评估次数 |
| `pop_size` | 2 | 每轮种群 |
| `init_pop_size` | 4 | 初始种群 |
| `mutation_rate` | 0.5 | 变异率 |
| `timeout` | 300 | 评估超时(秒) |
| `algorithm` | reevo | 可选 reevo/ael/eoh |

```bash
# 短测试
python main.py max_fe=2 pop_size=1 init_pop_size=1
# 换模型
python main.py llm_client=deepseek llm_client.api_key="<key>"
```

完整配置见 `cfg/config.yaml`，问题配置见 `cfg/problem/hypersonic_pso.yaml`。

## 项目结构

```
reevo/
├── main.py                     # 入口（Hydra），末尾自动更新 outputs/latest 软链接
├── reevo.py                    # ReEvo 核心算法（进化循环 + LLM 调用）
├── cfg/
│   ├── config.yaml             # 主配置（algorithm, max_fe, pop_size 等）
│   ├── problem/hypersonic_pso.yaml
│   └── llm_client/             # LLM 配置（deepseek/openai/zhipu 等）
├── problems/hypersonic_pso/    # 高超声速问题代码
│   ├── config.py               # Config 类（所有常量和参数）
│   ├── dynamics.py             # 3-DOF 运动方程（有量纲 + 无量纲）
│   ├── integrator.py           # RK4 积分器 + 控制插值
│   ├── fitness.py              # 适应度函数（5 项加权求和）
│   ├── physics.py              # 气动力/热计算
│   ├── pso_solver.py           # PSO 求解器（调用 LLM 生成的更新函数）
│   └── eval.py                 # 评估入口（train 模式给 ReEvo 用，val 模式生成轨迹数据）
├── prompts/hypersonic_pso/     # LLM prompt 模板
│   ├── func_desc.txt           # 问题描述（LLM 上下文）
│   ├── func_signature.txt      # 函数签名模板 {version}
│   ├── seed_func.txt           # 种子函数
│   └── external_knowledge.txt  # 可选外部知识
├── scripts/
│   ├── plot_hypersonic_results.py   # 收敛/验证/种群分布可视化
│   └── plot_trajectory.py          # 最优轨迹可视化
├── outputs/
│   └── hypersonic_pso-pso/<timestamp>/   # Hydra 自动生成，含日志+轨迹数据
├── outputs/latest -> ...               # 最新运行目录软链接
└── visualizations/<timestamp>/         # 可视化输出（与运行时间戳一致）
```

## 关键技术要点

### LLM 生成函数

当前 ReEvo 让 LLM 生成 PSO 速度更新函数：
```python
def pso_update_v2(vel, pos, pbest_pos, pbest_val, gbest_pos, gbest_val, lb, ub, iter_num, max_iter):
    # LLM 创意设计速度更新规则
    return new_vel  # shape (pop_size, 41)
```

**后续会探索其他启发式算法**（GA 的交叉/变异算子、DE 的差分变异等），只需提供新的 `func_signature.txt`、`seed_func.txt`、`func_desc.txt`，并修改 `config.py` 和 `eval.py` 中的求解器调用即可。

### 评估流程

1. ReEvo 调用 LLM → 生成 `pso_update_v2`
2. 写入 `problems/hypersonic_pso/gpt.py`
3. 子进程 `python eval.py <problem_size> <root_dir> train`
4. PSO 用 `gpt.py` 中的函数跑完 50 代
5. 输出最优 fitness（stdout 倒数第二行）供 ReEvo 解析

### PSO 配置（`config.py`）

| 参数 | 值 |
|------|-----|
| pop_size | 20 粒子 |
| max_iter | 50 代 |
| w/c1/c2 | 0.729 / 1.494 / 1.494 |
| v_max_ratio | 0.2 |
| 默认初始剖面 | α: 15°→7° 线性, σ: 40°→-30° 线性 |

### outputs/latest 机制

`main.py` 末尾自动创建 `outputs/latest` 软链接指向本次运行目录。可视化脚本默认从 `outputs/latest` 读取数据，无需手动指定路径。

### 轨迹数据保存（`best_trajectory.npz`）

验证阶段用最优控制节点重新 `simulate()`，保存为 `best_trajectory.npz`，包含：
`t, h, V, lon, lat, gamma, psi, alpha, sigma, q_dot, q, load_factor, rho, fitness`

## 可视化

```bash
# 收敛曲线
python scripts/plot_hypersonic_results.py
# 轨迹可视化
python scripts/plot_trajectory.py
```

生成图表见 `visualizations/<timestamp>/`，包含 dashboard（综合看板）、convergence（收敛曲线）、validation（验证结果）、trajectory_*（轨迹图）。

## 常用调试

| 现象 | 可能原因 | 解决 |
|------|----------|------|
| 热流超标 | 路径约束是软约束，权重不够 | 调大 `config.w_path` 或改为硬约束 |
| 终端误差大 | PSO 未收敛 | 调大 `pso_max_iter` 或 `pso_pop_size` |
| 控制量线性（无优化效果） | PSO 探索不足 / LLM 生成的更新函数不够好 | 检查 fitness 是否下降，增加 max_fe |
| LLM API 错误 | Key 未设置 / 模型不可用 | 检查 `cfg/llm_client/` 配置 |
| 评估超时 | 积分发散或计算过慢 | 增加 `timeout` 参数 |

## 环境

- Python ≥ 3.11
- 依赖管理使用 `uv`：`uv sync` / `uv add <pkg>` / `uv run python <script>`
- matplotlib 已加入核心依赖
- API 调用 OpenAI/Zhipu/DeepSeek/... 可通过 `llm_client` 参数切换
