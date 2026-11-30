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
    python scripts/plot_trajectory.py --type compare
    python scripts/plot_trajectory.py --type all        # 默认
"""

import argparse
import sys

from pathlib import Path

import numpy as np


def _load_problem_config():
    """从任意工作目录加载优化问题使用的同一份配置。"""
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    config_module = __import__(
        "problems.hypersonic_pso.config", fromlist=["config"]
    )
    return config_module.config


problem_config = _load_problem_config()

THREAT_COLOR = "#795840"
THREAT_CONTOURS = ((0.30, "--", 0.70), (1.00, "-", 0.85))


def _compute_threat_grid(lon_lim, lat_lim, resolution=500):
    """按 draw_threat_field 使用的球面角距离高斯模型计算总威胁场。"""
    lon = np.deg2rad(np.linspace(*lon_lim, resolution))
    lat = np.deg2rad(np.linspace(*lat_lim, resolution))
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    threat = np.zeros_like(lon_grid)

    for (center_lon, center_lat), sigma in zip(
        problem_config.threat_centers_deg,
        problem_config.threat_sigmas_deg,
    ):
        center_lon, center_lat, sigma = np.deg2rad(
            [center_lon, center_lat, sigma]
        )
        cos_distance = (
            np.sin(center_lat) * np.sin(lat_grid)
            + np.cos(center_lat) * np.cos(lat_grid)
            * np.cos(lon_grid - center_lon)
        )
        angular_distance = np.arccos(np.clip(cos_distance, -1.0, 1.0))
        threat += np.exp(-0.5 * (angular_distance / sigma) ** 2)

    return np.rad2deg(lon_grid), np.rad2deg(lat_grid), threat


def _groundtrack_limits(*tracks):
    """给轨迹和所有禁飞区计算带留白的共同经纬度显示范围。"""
    centers = np.asarray(problem_config.threat_centers_deg, dtype=float)
    sigmas = np.asarray(problem_config.threat_sigmas_deg, dtype=float)
    lon_values = [centers[:, 0] - 2.0 * sigmas, centers[:, 0] + 2.0 * sigmas]
    lat_values = [centers[:, 1] - 2.0 * sigmas, centers[:, 1] + 2.0 * sigmas]
    for lon, lat in tracks:
        lon_values.append(np.asarray(lon))
        lat_values.append(np.asarray(lat))
    lon_values.append(np.asarray([
        problem_config.init_lon_deg, problem_config.target_lon_deg
    ]))
    lat_values.append(np.asarray([
        problem_config.init_lat_deg, problem_config.target_lat_deg
    ]))

    lon_min = min(float(np.min(values)) for values in lon_values)
    lon_max = max(float(np.max(values)) for values in lon_values)
    lat_min = min(float(np.min(values)) for values in lat_values)
    lat_max = max(float(np.max(values)) for values in lat_values)
    margin = 1.5
    return (
        (lon_min - margin, lon_max + margin),
        (lat_min - margin, lat_max + margin),
    )


def draw_threat_field(ax, lon_lim, lat_lim):
    """沿用 plot_single_trial.py 的威胁热力图和风险边界。"""
    import matplotlib.pyplot as plt

    lon_grid, lat_grid, threat = _compute_threat_grid(lon_lim, lat_lim)
    cmap = plt.colormaps["YlOrRd"].copy()
    cmap.set_under((1, 1, 1, 0))
    image = ax.imshow(
        threat,
        extent=[*lon_lim, *lat_lim],
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=0.05,
        vmax=max(1.0, float(threat.max())),
        alpha=0.78,
        interpolation="bilinear",
    )
    for level, linestyle, width in THREAT_CONTOURS:
        ax.contour(
            lon_grid,
            lat_grid,
            threat,
            levels=[level],
            colors=THREAT_COLOR,
            linewidths=width,
            linestyles=linestyle,
            alpha=0.80,
            zorder=3,
        )
    return image


def load_trajectory(data_dir: Path, filename: str = "best_trajectory.npz") -> dict:
    """Load a trajectory npz file from the output directory."""
    npz_path = data_dir / filename
    if not npz_path.exists():
        print(f"Error: {filename} not found in {data_dir}")
        print("Run optimization with validation first (python main.py ...).")
        sys.exit(1)

    data = np.load(npz_path)
    print(f"Loaded {filename}: fitness={data['fitness']:.4f}, "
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
    """地面轨迹：经度 × 纬度，背景为禁飞区累积威胁强度。"""
    import matplotlib.pyplot as plt

    lon = np.rad2deg(data["lon"])
    lat = np.rad2deg(data["lat"])

    fig, ax = plt.subplots(figsize=(10, 8))
    lon_lim, lat_lim = _groundtrack_limits((lon, lat))
    image = draw_threat_field(ax, lon_lim, lat_lim)
    ax.plot(lon, lat, color="tab:blue", linewidth=1.8,
            label="Trajectory", zorder=5)
    fig.colorbar(image, ax=ax, shrink=0.82, pad=0.015,
                 label="Cumulative Threat Intensity")

    # Mark start and end
    ax.scatter(lon[0], lat[0], s=42, marker="o", facecolor="white",
               edgecolor="black", linewidth=0.8, zorder=6, label="Start")
    ax.scatter(lon[-1], lat[-1], s=42, marker="s", color="tab:blue",
               edgecolor="white", linewidth=0.6, zorder=6, label="Terminal")
    ax.plot(problem_config.target_lon_deg, problem_config.target_lat_deg,
            marker="*", markersize=12, color="black", linewidth=0,
            zorder=7, label="Target")

    ax.set_xlabel("Longitude (°)", fontsize=12)
    ax.set_ylabel("Latitude (°)", fontsize=12)
    ax.set_title(f"Ground Track — Best Solution (fitness={data['fitness']:.4f})", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(*lon_lim)
    ax.set_ylim(*lat_lim)
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(lat_lim))))

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_dashboard(data: dict, output_path: Path, solution_label: str = "Best Solution"):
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

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"Trajectory Dashboard — {solution_label} (fitness={data['fitness']:.4f})",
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

    # 6. Ground track with no-fly-zone threat field
    ax = axes[1, 2]
    lon_lim, lat_lim = _groundtrack_limits((lon_deg, lat_deg))
    image = draw_threat_field(ax, lon_lim, lat_lim)
    ax.plot(lon_deg, lat_deg, color="tab:blue", linewidth=1.6,
            label="Trajectory", zorder=5)
    ax.scatter(lon_deg[0], lat_deg[0], s=28, marker="o", facecolor="white",
               edgecolor="black", linewidth=0.7, zorder=6, label="Start")
    ax.scatter(lon_deg[-1], lat_deg[-1], s=28, marker="s", color="tab:blue",
               edgecolor="white", linewidth=0.5, zorder=6, label="Terminal")
    ax.plot(problem_config.target_lon_deg, problem_config.target_lat_deg,
            marker="*", markersize=9, color="black", linewidth=0,
            zorder=7, label="Target")
    ax.set_xlim(*lon_lim)
    ax.set_ylim(*lat_lim)
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(lat_lim))))
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title("Ground Track")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.3)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.78, pad=0.02)
    colorbar.set_label("Threat Intensity", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def _comparison_labels(seed_data: dict, evolved_data: dict):
    """Build consistent legend labels for comparison plots."""
    seed_label = f"Seed (fitness={float(seed_data['fitness']):.4f})"
    evolved_label = f"Evolved (fitness={float(evolved_data['fitness']):.4f})"
    return seed_label, evolved_label


def plot_time_comparison(seed_data: dict, evolved_data: dict, key: str,
                         ylabel: str, title: str, output_path: Path,
                         transform=None, limit=None):
    """Plot one time-series quantity for seed and evolved trajectories."""
    import matplotlib.pyplot as plt

    transform = transform or (lambda values: values)
    seed_label, evolved_label = _comparison_labels(seed_data, evolved_data)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(seed_data["t"], transform(seed_data[key]), color="gray", linestyle="--",
            linewidth=1.6, label=seed_label)
    ax.plot(evolved_data["t"], transform(evolved_data[key]), color="tab:blue",
            linewidth=1.6, label=evolved_label)
    if limit is not None:
        limit_value, limit_label = limit
        ax.axhline(limit_value, color="tab:red", linestyle=":", linewidth=1.3,
                   label=limit_label)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_groundtrack_comparison(seed_data: dict, evolved_data: dict, output_path: Path):
    """Plot seed and evolved ground tracks with the no-fly-zone threat field."""
    import matplotlib.pyplot as plt

    seed_lon = np.rad2deg(seed_data["lon"])
    seed_lat = np.rad2deg(seed_data["lat"])
    evolved_lon = np.rad2deg(evolved_data["lon"])
    evolved_lat = np.rad2deg(evolved_data["lat"])
    seed_label, evolved_label = _comparison_labels(seed_data, evolved_data)

    fig, ax = plt.subplots(figsize=(10, 8))
    lon_lim, lat_lim = _groundtrack_limits(
        (seed_lon, seed_lat), (evolved_lon, evolved_lat)
    )
    image = draw_threat_field(ax, lon_lim, lat_lim)
    fig.colorbar(image, ax=ax, shrink=0.82, pad=0.015,
                 label="Cumulative Threat Intensity")
    ax.plot(seed_lon, seed_lat, color="gray", linestyle="--", linewidth=1.8,
            label=seed_label, zorder=5)
    ax.plot(evolved_lon, evolved_lat, color="tab:blue", linewidth=1.8,
            label=evolved_label, zorder=5)
    ax.scatter(seed_lon[0], seed_lat[0], color="green", s=90, marker="o",
               edgecolors="white", linewidth=1.2, zorder=6, label="Start")
    ax.scatter(seed_lon[-1], seed_lat[-1], color="gray", s=90, marker="s",
               edgecolors="white", linewidth=1.2, zorder=6, label="Seed terminal")
    ax.scatter(evolved_lon[-1], evolved_lat[-1], color="tab:blue", s=90, marker="s",
               edgecolors="white", linewidth=1.2, zorder=6, label="Evolved terminal")
    ax.plot(problem_config.target_lon_deg, problem_config.target_lat_deg,
            marker="*", markersize=12, color="black", linewidth=0,
            zorder=7, label="Target")
    ax.set_xlabel("Longitude (°)", fontsize=12)
    ax.set_ylabel("Latitude (°)", fontsize=12)
    ax.set_title("Ground Track Comparison", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(*lon_lim)
    ax.set_ylim(*lat_lim)
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(lat_lim))))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_comparison(seed_data: dict, evolved_data: dict, output_dir: Path):
    """Generate separate comparison figures for every displayed quantity."""
    comparisons = [
        ("h", "Altitude (km)", "Altitude Comparison", "comparison_altitude.png",
         lambda values: values / 1000.0, None),
        ("V", "Velocity (m/s)", "Velocity Comparison", "comparison_velocity.png",
         None, None),
        ("gamma", "Flight Path Angle (°)", "Flight Path Angle Comparison",
         "comparison_flightpath.png", np.rad2deg, None),
        ("alpha", "Angle of Attack α (°)", "Angle of Attack Comparison",
         "comparison_alpha.png", None, None),
        ("sigma", "Bank Angle σ (°)", "Bank Angle Comparison",
         "comparison_sigma.png", None, None),
        ("q_dot", "Heat Flux (kW/m²)", "Heat Flux Comparison",
         "comparison_heat_flux.png", lambda values: values / 1000.0,
         (1000.0, "Limit (1000 kW/m²)")),
        ("q", "Dynamic Pressure (kPa)", "Dynamic Pressure Comparison",
         "comparison_dynamic_pressure.png", lambda values: values / 1000.0,
         (500.0, "Limit (500 kPa)")),
        ("load_factor", "Load Factor (g)", "Load Factor Comparison",
         "comparison_load_factor.png", None, (6.0, "Limit (6.0 g)")),
    ]

    for key, ylabel, title, filename, transform, limit in comparisons:
        plot_time_comparison(
            seed_data, evolved_data, key, ylabel, title,
            output_dir / filename, transform=transform, limit=limit,
        )

    plot_groundtrack_comparison(
        seed_data, evolved_data, output_dir / "comparison_groundtrack.png"
    )

    # Dashboard 保持两条轨迹各自展示，便于并排查看完整结果。
    plot_dashboard(
        seed_data, output_dir / "trajectory_dashboard_seed.png", "Seed Solution"
    )
    plot_dashboard(
        evolved_data, output_dir / "trajectory_dashboard_evolved.png", "Evolved Best Solution"
    )


def main():
    parser = argparse.ArgumentParser(
        description="hypersonic_pso 最优轨迹可视化工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-d", "--output-dir", type=str, default=None,
                        help="Run output directory (default: outputs/latest)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output directory for plots (default: visualizations/<timestamp>/)")
    parser.add_argument("--type", type=str, default="compare",
                        choices=["all", "profile", "controls", "constraints", "groundtrack", "dashboard", "compare"],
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

    # Determine visualization output directory
    timestamp = data_dir.name
    if args.output:
        viz_dir = Path(args.output)
    else:
        viz_dir = Path("visualizations") / timestamp / "trajectory"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Generate plots
    plot_type = args.type
    if plot_type == "compare":
        seed_data = load_trajectory(data_dir, "seed_best_trajectory.npz")
        evolved_data = load_trajectory(data_dir, "best_trajectory.npz")
        plot_comparison(seed_data, evolved_data, viz_dir)
        print("Done.")
        return

    data = load_trajectory(data_dir)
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
