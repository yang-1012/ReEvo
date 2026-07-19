# Hypersonic PSO + ReEvo 集成计划

## 目标

将高超声速滑翔再入轨迹优化问题集成到 ReEvo 框架中。ReEvo 以演化方式搜索算法代码空间——LLM 从标准 PSO 更新公式出发，通过变异/交叉生成新的速度更新函数，轨迹问题的 RK4 适应度作为 meta-objective 驱动选择压力，最终同时得到更优的 PSO 算法和更优的轨迹解。

## 整体架构

```
ReEvo 外层演化                     PSO 内层求解
━━━━━━━━━━━━━━━                    ━━━━━━━━━━━━━━
个体 = pso_update 代码             每个 PSO 粒子 → RK4 积分
 ↓ 写入 gpt.py                      ↓
 ↓ python eval.py ...              compute_fitness()
 ↓ 解析 stdout[-2] 行              ↓
 ↓ = meta-objective                ↓
 ↓ (越小越好)                      适应度值返回给 ReEvo
 ↓                                 驱动演化选择
变异/交叉/反思 → 下一代
```

## 文件结构

新增 **10 个文件**，不修改任何现有文件：

```
cfg/
  problem/hypersonic_pso.yaml            # 问题配置（ReEvo 框架层）

prompts/hypersonic_pso/
  func_desc.txt                           # 给 LLM 的函数描述
  func_signature.txt                      # 函数签名模板（含 {version}）
  seed_func.txt                           # 种子：标准 PSO 公式

problems/hypersonic_pso/
  config.py                               # ⭐ Config 类（所有可调参数集中管理）
  physics.py                              # 物理常数（不可变常量）
  dynamics.py                             # 3-DOF 运动方程
  integrator.py                           # RK4 + 控制插值
  fitness.py                              # 多目标加权适应度
  pso_solver.py                           # PSO 主循环
  eval.py                                 # ReEvo 评估入口
```

## 工程规范

### Config 类（核心设计）

所有可调参数集中在 `config.py` 的 `Config` dataclass 中，各模块通过依赖注入使用：

```python
@dataclass
class Config:
    # ---- 地球常数 ----
    r0: float = 6.378e6          # 地球半径 (m)
    g0: float = 9.8065           # 海平面重力加速度 (m/s²)
    mu: float = field(init=False)  # 引力常数 = g0 * r0² (m³/s²)
    omega_e: float = 7.2921159e-5  # 地球自转角速度 (rad/s)

    # ---- 大气模型 ----
    rho0: float = 1.2258         # 海平面密度 (kg/m³)
    h_scale: float = 7254.26     # 密度标高 (m)

    # ---- 飞行器参数 ----
    s_ref: float = 0.4839        # 参考面积 (m²)
    mass: float = 907.2          # 质量 (kg)
    r_nose: float = 0.1          # 头部曲率半径 (m)
    v_sound: float = 295.188     # 声速 (m/s)

    # ---- 无量纲化参数 ----
    vc: float = field(init=False)  # 特征速度 = sqrt(g0*r0) ≈ 7908 m/s
    t0: float = field(init=False)  # 特征时间 = sqrt(r0/g0) ≈ 806.5 s
    omega_char: float = field(init=False)  # 特征角速度 = sqrt(g0/r0) ≈ 0.00124 rad/s

    def __post_init__(self):
        self.mu = self.g0 * self.r0 ** 2
        self.vc = np.sqrt(self.g0 * self.r0)
        self.t0 = np.sqrt(self.r0 / self.g0)
        self.omega_char = np.sqrt(self.g0 / self.r0)

    # ---- 积分参数 ----
    n_steps: int = 1000           # 积分步数
    n_nodes: int = 20             # 控制节点数
    normalized: bool = True       # True=无量纲, False=有量纲

    # ---- 控制边界 ----
    alpha_min: float = 5.0
    alpha_max: float = 25.0
    sigma_min: float = -80.0
    sigma_max: float = 80.0
    tf_min: float = 500.0
    tf_max: float = 1500.0

    # ---- PSO 参数 ----
    pso_pop_size: int = 20
    pso_max_iter: int = 50
    pso_w: float = 0.729
    pso_c1: float = 1.494
    pso_c2: float = 1.494
    pso_v_max_ratio: float = 0.2

    # ---- 初始状态 ----
    init_h: float = 100e3         # 初始高度 (m)
    init_lon_deg: float = 160.0
    init_lat_deg: float = 25.0
    init_v: float = 7200.0        # 初速度 (m/s)
    init_gamma_deg: float = -2.0
    init_psi_deg: float = 58.0

    # ---- 目标点 ----
    target_lon_deg: float = 232.0
    target_lat_deg: float = 37.0
    target_alt: float = 20000.0
    target_v: float = 1000.0

    # ---- 路径约束限值 ----
    q_dot_max: float = 1.0e6     # W/m²
    q_max: float = 500.0e3       # Pa
    n_max: float = 6.0           # g

    # ---- 适应度权重 ----
    w_term_pos: float = 100.0
    w_term_alt: float = 1.0
    w_term_vel: float = 1.0
    w_path: float = 0.2488
    w_ctrl: float = 0.0762
    w_smooth: float = 0.0762
    w_time: float = 1.0


# 模块级单例，供各模块导入并使用
config = Config()
```

### 模块间依赖关系

```
eval.py
  └─ pso_solver.py
       └─ pso_update (from gpt.py)    ← LLM 生成的代码
       └─ config.py                   ← Config dataclass + config 单例
       └─ fitness.py
            └─ integrator.py
                 └─ dynamics.py
                      └─ physics.py
```

- 所有常数在 `Config` 类中统一管理，通过 `config` 单例供各模块导入
- `physics.py` / `dynamics.py` / `integrator.py` / `fitness.py` 在模块级绑定 `config` 中的值到局部名称，函数签名不需要传递 `cfg` 参数
- `pso_solver.run_pso(cfg, pso_update_fn)` 接收 Config 实例（便于切换不同配置测试）

## 各文件职责

### 1. config.py — 参数集中管理

`@dataclass` 定义全部可调参数，提供 `from_dict()` 和 `validate()` 方法。

### 2. physics.py — 物理计算函数

模块级绑定 Config 常数 + 纯函数：

```python
from config import config

# 模块级绑定（避免 cfg 穿透函数签名）
R_EARTH = config.r0
G0 = config.g0
RHO0 = config.rho0
H_SCALE = config.h_scale
S_REF = config.s_ref
MASS = config.mass
R_NOSE = config.r_nose
V_SOUND = config.v_sound
```

```python
def compute_density(h): ...
def compute_coeffs(alpha_deg, V) -> (Cl, Cd): ...
def compute_lift(alpha_deg, V, rho) -> float: ...
def compute_drag(alpha_deg, V, rho) -> float: ...
def compute_heat_flux(rho, V) -> float: ...
```

### 3. dynamics.py — 运动方程

同时实现有量纲和无量纲两种形式，通过 `config.normalized` 切换，默认使用无量纲。常数和参数通过模块级 `from config import config` 绑定到局部名称。

```python
def dynamic_dim(t, state, alpha, sigma) -> np.ndarray   # 有量纲形式
def dynamic_norm(tau, state, alpha, sigma) -> np.ndarray  # 无量纲形式
def dynamic(t, state, alpha, sigma) -> np.ndarray        # 派发入口
```

### 4. integrator.py — 轨迹积分

`n_steps` 和 `n_nodes` 在模块级从 `config` 导入。

```python
def interp(t, t_nodes, alpha_nodes, sigma_nodes) -> tuple[float, float]
def rk4_step(state, alpha, sigma, dt) -> np.ndarray
def simulate(alpha_nodes, sigma_nodes, tf, initial_state) -> tuple[np.ndarray, np.ndarray]
```

### 5. fitness.py — 适应度函数

目标条件、权重、约束限值在模块级从 `config` 导入。

```python
def compute_fitness(states, controls, tf) -> float
```

实现文档第 5 节的加权多目标代价。无效轨迹返回 `inf`。

### 6. pso_solver.py — PSO 主循环

```python
def run_pso(cfg, pso_update_fn) -> float
```

- `pop_size`, `max_iter`, `w`, `c1`, `c2` 从 `cfg` 读取
- 初始化解群：默认剖面加噪声（线性 alpha 15°→7°, sigma 40°→-30°, T_f=800s），由 `pso_solver.py` 内部的 `init_population()` 函数封装，后续可替换为随机初始化等策略
- 每代：评估全粒子 → `pso_update_fn(vel, pos, pbest, gbest, iter, max_iter, lb, ub)` → `np.clip` 钳制速度/位置
- 确定性种子 `seed=42`

**种子函数签名**（LLM 可任意修改函数体，签名固定）：

```python
def pso_update_v{version}(
    vel: np.ndarray,        # (pop_size, 41)
    pos: np.ndarray,        # (pop_size, 41)
    pbest_pos: np.ndarray,  # (pop_size, 41)
    pbest_val: np.ndarray,  # (pop_size,)
    gbest_pos: np.ndarray,  # (41,)
    gbest_val: float,
    lb: np.ndarray,         # (41,)
    ub: np.ndarray,         # (41,)
    iter_num: int,
    max_iter: int,
) -> np.ndarray:            # -> (pop_size, 41) 新速度
```

### 7. eval.py — ReEvo 评估入口

```python
try:
    from gpt import pso_update_v2 as pso_update
except ImportError:
    from gpt import pso_update
```

运行 PSO，输出：

```
[*] Best fitness:
12.3456    ← 倒数第二行，ReEvo 解析此行
```

训练模式：确定性单次运行。验证模式：10 次独立运行取平均。

### 8. 提示文件

- `func_signature.txt`：`def pso_update_v{version}(vel, pos, pbest_pos, pbest_val, gbest_pos, gbest_val, lb, ub, iter_num, max_iter):`
- `func_desc.txt`：描述输入输出、问题背景（41维、异质边界）
- `seed_func.txt`：标准 PSO 速度更新（Clerc 收缩因子），函数名使用 `_v1` 后缀

### 9. 配置文件 cfg/problem/hypersonic_pso.yaml

```yaml
problem_name: hypersonic_pso
problem_type: pso
obj_type: min
problem_size: 50
func_name: pso_update
description: "Optimizing hypersonic glide reentry trajectories for a CAV-H class vehicle using PSO..."
```

## 实现顺序

| 步骤 | 文件 | 验证方式 |
|------|------|----------|
| 1 | config.py | 实例化确认默认值正确 |
| 2 | physics.py | 手算验证密度/气动系数/热流 |
| 3 | dynamics.py | 无气动力积分检查能量守恒 |
| 4 | integrator.py | 恒定控制积分对比预期终点 |
| 5 | fitness.py | 用已知轨迹手算验证权重和公式 |
| 6 | pso_solver.py | 种子函数硬编码运行，观察适应度下降曲线 |
| 7 | eval.py | `python eval.py 50 . train` 确认输出格式 |
| 8 | 提示文件 + cfg | 完成配置 |
| 9 | 端到端 | `pop_size=2 max_fe=4 timeout=120` |
