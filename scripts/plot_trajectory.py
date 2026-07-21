#!/usr/bin/env python3
"""
hypersonic_pso 最优轨迹可视化工具

读取 best_trajectory.npz 生成轨迹图表。

Usage:
    # 默认从 outputs/latest 读取
    python scripts/plot_trajectory.py

    # 指定输出目录
    python scripts/plot_trajectory.py -d outputs/hypersonic_pso-pso/2026-07-20_14-20-52/

    # 只生成特定图表
    python scripts/plot_trajectory.py --type profile
    python scripts/plot_trajectory.py --type dashboard
    python scripts/plot_trajectory.py --type all        # 默认
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def load_trajectory(data_dir: Path) -> dict:
    """Load best_trajectory.npz from the output directory."""
    npz_path = data_dir / "best_trajectory.npz"
    if not npz_path.exists():
        print(f"Error: best_trajectory.npz not found in {data_dir}")
        print("Run optimization with validation first (python main.py ...).")
        sys.exit(1)

    data = np.load(npz_path)
    print(f"Loaded trajectory: fitness={data['fitness']:.4f}, "
          f"tf={float(data['tf']):.1f}s, "
          f"n_steps={len(data['t'])}")
    return {key: data[key] for key in data.files}


def try_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        return True
    except ImportError:
        return False


def plot_profile(data: dict, output_dir: Path):
    """轨迹剖面子图：高度、速度、飞行路径角分别保存为独立图片"""
    import matplotlib.pyplot as plt

    t = data["t"]
    h = data["h"] / 1000.0     # m → km
    V = data["V"]               # m/s
    gamma = np.rad2deg(data["gamma"])
    fitness = data["fitness"]

    # Altitude vs Time
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, h, "b-", linewidth=1.5)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Altitude (km)", fontsize=12)
    ax.set_title(f"Altitude vs Time (fitness={fitness:.4f})", fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = output_dir / "trajectory_altitude.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

    # Velocity vs Time
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, V, "r-", linewidth=1.5)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Velocity (m/s)", fontsize=12)
    ax.set_title(f"Velocity vs Time (fitness={fitness:.4f})", fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = output_dir / "trajectory_velocity.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

    # Flight Path Angle vs Time
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, gamma, "g-", linewidth=1.5)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Flight Path Angle (°)", fontsize=12)
    ax.set_title(f"Flight Path Angle vs Time (fitness={fitness:.4f})", fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = output_dir / "trajectory_flightpath.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_controls(data: dict, output_path: Path):
    """控制量曲线：攻角、倾侧角 vs 时间"""
    import matplotlib.pyplot as plt

    t = data["t"]
    alpha = data["alpha"]
    sigma = data["sigma"]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Angle of attack
    ax = axes[0]
    ax.plot(t, alpha, "b-", linewidth=1.5)
    ax.set_ylabel("Angle of Attack α (°)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_title("Angle of Attack vs Time", fontsize=13)

    # Bank angle
    ax = axes[1]
    ax.plot(t, sigma, "r-", linewidth=1.5)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Bank Angle σ (°)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_title("Bank Angle vs Time", fontsize=13)

    fig.suptitle(f"Control Profiles — Best Solution (fitness={data['fitness']:.4f})",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_constraints(data: dict, output_path: Path):
    """路径约束曲线：热流、动压、过载 vs 时间"""
    import matplotlib.pyplot as plt

    t = data["t"]
    q_dot = data["q_dot"] / 1000        # W/m² → kW/m²
    q = data["q"] / 1000                # Pa → kPa
    n = data["load_factor"]             # g

    # 约束限值（来自 config.py）
    Q_DOT_MAX = 1.0e6 / 1000            # 1000 kW/m²
    Q_MAX = 500.0e3 / 1000              # 500 kPa
    N_MAX = 6.0                         # 6.0 g

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    # Heat flux
    ax = axes[0]
    ax.plot(t, q_dot, "r-", linewidth=1.5, label="Heat Flux")
    ax.axhline(y=Q_DOT_MAX, color="gray", linestyle="--", alpha=0.7, label=f"Limit ({Q_DOT_MAX:.0f} kW/m²)")
    ax.set_ylabel("Heat Flux (kW/m²)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title("Heat Flux vs Time", fontsize=13)

    # Dynamic pressure
    ax = axes[1]
    ax.plot(t, q, "b-", linewidth=1.5, label="Dynamic Pressure")
    ax.axhline(y=Q_MAX, color="gray", linestyle="--", alpha=0.7, label=f"Limit ({Q_MAX:.0f} kPa)")
    ax.set_ylabel("Dynamic Pressure (kPa)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title("Dynamic Pressure vs Time", fontsize=13)

    # Load factor
    ax = axes[2]
    ax.plot(t, n, "g-", linewidth=1.5, label="Load Factor")
    ax.axhline(y=N_MAX, color="gray", linestyle="--", alpha=0.7, label=f"Limit ({N_MAX:.1f} g)")
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Load Factor (g)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title("Load Factor vs Time", fontsize=13)

    fig.suptitle(f"Path Constraints — Best Solution (fitness={data['fitness']:.4f})",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_groundtrack(data: dict, output_path: Path):
    """地面轨迹：经度 × 纬度，颜色=高度"""
    import matplotlib.pyplot as plt

    lon = np.rad2deg(data["lon"])
    lat = np.rad2deg(data["lat"])
    h = data["h"] / 1000.0      # m → km

    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(lon, lat, c=h, cmap="viridis", s=8, alpha=0.8)
    cbar = plt.colorbar(scatter, ax=ax, label="Altitude (km)", shrink=0.8)

    # Mark start and end
    ax.scatter(lon[0], lat[0], c="green", s=120, marker="o", edgecolors="white", linewidth=1.5,
               zorder=5, label="Start")
    ax.scatter(lon[-1], lat[-1], c="red", s=120, marker="s", edgecolors="white", linewidth=1.5,
               zorder=5, label="Terminal")

    ax.set_xlabel("Longitude (°)", fontsize=12)
    ax.set_ylabel("Latitude (°)", fontsize=12)
    ax.set_title(f"Ground Track — Best Solution (fitness={data['fitness']:.4f})", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("auto")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_dashboard(data: dict, output_path: Path):
    """综合轨迹看板：2×3 布局"""
    import matplotlib.pyplot as plt

    t = data["t"]
    h = data["h"] / 1000.0
    V = data["V"]
    gamma = np.rad2deg(data["gamma"])
    alpha = data["alpha"]
    sigma = data["sigma"]
    lon_deg = np.rad2deg(data["lon"])
    lat_deg = np.rad2deg(data["lat"])
    q_dot = data["q_dot"] / 1000       # W/m² → kW/m²
    q = data["q"] / 1000                # Pa → kPa
    n = data["load_factor"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Trajectory Dashboard — Best Solution (fitness={data['fitness']:.4f})",
                 fontsize=16, fontweight="bold")

    # 1. Altitude vs Time
    ax = axes[0, 0]
    ax.plot(t, h, "b-", linewidth=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Altitude (km)")
    ax.set_title("Altitude")
    ax.grid(True, alpha=0.3)

    # 2. Velocity vs Time
    ax = axes[0, 1]
    ax.plot(t, V, "r-", linewidth=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (m/s)")
    ax.set_title("Velocity")
    ax.grid(True, alpha=0.3)

    # 3. Altitude vs Velocity (reentry corridor)
    ax = axes[0, 2]
    ax.plot(V / 1000.0, h, "g-", linewidth=1.5)
    ax.set_xlabel("Velocity (km/s)")
    ax.set_ylabel("Altitude (km)")
    ax.set_title("Reentry Corridor")
    ax.grid(True, alpha=0.3)

    # 4. Controls (α, σ)
    ax = axes[1, 0]
    ax.plot(t, alpha, "b-", linewidth=1.5, label="α")
    ax.plot(t, sigma, "r-", linewidth=1.5, label="σ")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (°)")
    ax.set_title("Control Profiles")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 5. Flight Path Angle
    ax = axes[1, 1]
    ax.plot(t, gamma, "purple", linewidth=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("γ (°)")
    ax.set_title("Flight Path Angle")
    ax.grid(True, alpha=0.3)

    # 6. Constraints (heat flux, dynamic pressure, load factor)
    ax = axes[1, 2]
    ax.plot(t, q_dot, "r-", linewidth=1.5, label="Heat Flux (kW/m²)")
    ax.plot(t, q, "b-", linewidth=1.5, label="Dyn Press (kPa)")
    ax.plot(t, n, "g-", linewidth=1.5, label="Load (g)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Constraint Value")
    ax.set_title("Path Constraints")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="hypersonic_pso 最优轨迹可视化工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-d", "--output-dir", type=str, default=None,
                        help="Run output directory (default: outputs/latest)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output directory for plots (default: visualizations/<timestamp>/)")
    parser.add_argument("--type", type=str, default="all",
                        choices=["all", "profile", "controls", "constraints", "groundtrack", "dashboard"],
                        help="Type of plot to generate (default: all)")
    args = parser.parse_args()

    if not try_import_matplotlib():
        print("Error: matplotlib is required but not installed.")
        print("Install it with: pip install matplotlib")
        sys.exit(1)

    # Determine output directory
    if args.output_dir:
        data_dir = Path(args.output_dir)
        if not data_dir.is_dir():
            print(f"Error: output directory not found: {data_dir}")
            sys.exit(1)
    else:
        latest = Path("outputs/latest")
        if not latest.exists():
            print("Error: outputs/latest does not exist.")
            print("Run optimization first, or specify --output-dir.")
            sys.exit(1)
        data_dir = latest.resolve()
        print(f"Using latest run: {data_dir}")

    # Load trajectory data
    data = load_trajectory(data_dir)

    # Determine visualization output directory
    timestamp = data_dir.name
    if args.output:
        viz_dir = Path(args.output)
    else:
        viz_dir = Path("visualizations") / timestamp / "trajectory"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Generate plots
    plot_type = args.type
    if plot_type in ("all", "profile"):
        plot_profile(data, viz_dir)
        # 保留向下兼容的单文件引用方式
        if plot_type == "profile" and not (viz_dir / "trajectory_profile.png").exists():
            pass  # 不再生成合并图
    if plot_type in ("all", "controls"):
        plot_controls(data, viz_dir / "trajectory_controls.png")
    if plot_type in ("all", "constraints"):
        plot_constraints(data, viz_dir / "trajectory_constraints.png")
    if plot_type in ("all", "groundtrack"):
        plot_groundtrack(data, viz_dir / "trajectory_groundtrack.png")
    if plot_type in ("all", "dashboard"):
        plot_dashboard(data, viz_dir / "trajectory_dashboard.png")

    print("Done.")


if __name__ == "__main__":
    main()
