#!/usr/bin/env python3
"""
hypersonic_pso 优化结果可视化工具

从运行日志中解析优化数据，生成收敛曲线、验证结果、种群分布等图表。

Usage:
    # 默认从 outputs/latest 读取
    python scripts/plot_hypersonic_results.py

    # 指定输出目录
    python scripts/plot_hypersonic_results.py -d outputs/hypersonic_pso-pso/2026-07-20_14-20-52/

    # 只生成特定图表
    python scripts/plot_hypersonic_results.py --type convergence
    python scripts/plot_hypersonic_results.py --type validation
    python scripts/plot_hypersonic_results.py --type box
    python scripts/plot_hypersonic_results.py --type dashboard
    python scripts/plot_hypersonic_results.py --type all          # 默认
"""

import argparse
import os
import re
import sys
from pathlib import Path


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from text."""
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text)


def parse_log(log_path: Path) -> dict:
    """Parse the .log file and extract optimization data."""
    raw = log_path.read_text(encoding="utf-8")
    text = strip_ansi(raw)

    data = {
        "problem": "",
        "algorithm": "",
        "llm": "",
        "iterations": [],
        "validation_fitnesses": [],
        "validation_mean": None,
        "validation_std": None,
        "best_obj_overall": None,
    }

    # Extract metadata
    m_prob = re.search(r'Problem:\s*(\S+)', text)
    if m_prob:
        data["problem"] = m_prob.group(1)
    m_algo = re.search(r'Using Algorithm:\s*(\S+)', text)
    if m_algo:
        data["algorithm"] = m_algo.group(1)
    m_llm = re.search(r'Using LLM:\s*(\S+)', text)
    if m_llm:
        data["llm"] = m_llm.group(1)

    # Extract best objective overall
    m_best = re.search(r'Best obj:\s*([0-9.]+)', text)
    if m_best:
        data["best_obj_overall"] = float(m_best.group(1))

    # Extract per-iteration data
    # Collect (iteration, response_id, objective) triples
    obj_records = []  # [(iteration, objective), ...]
    for m in re.finditer(r'Iteration\s+(\d+),\s+response_id\s+\d+:\s+Objective value:\s*([0-9.]+)', text):
        it = int(m.group(1))
        obj = float(m.group(2))
        obj_records.append((it, obj))

    # Collect function evals per iteration
    fe_records = {}  # {iteration: function_evals}
    for m in re.finditer(r'Iteration\s+(\d+)\s+finished\.\.\.\s*\n.*?Function Evals:\s*(\d+)', text, re.DOTALL):
        it = int(m.group(1))
        fe = int(m.group(2))
        fe_records[it] = fe

    # Also try line-by-line FE extraction (backup)
    for m in re.finditer(r'Function Evals:\s*(\d+)', text):
        pass  # we use the iteration-specific regex above

    # Build iteration structure
    # Group objectives by iteration
    iter_objs = {}
    for it, obj in obj_records:
        if it not in iter_objs:
            iter_objs[it] = []
        iter_objs[it].append(obj)

    # Collect elitist and best per iteration from log
    iter_elitist = {}
    for m in re.finditer(r'Iteration\s+(\d+):\s+Elitist:\s*([0-9.]+)', text):
        it = int(m.group(1))
        elitist = float(m.group(2))
        iter_elitist[it] = elitist

    # Build iterations list sorted by iteration number
    for it in sorted(iter_objs.keys()):
        objs = iter_objs[it]
        entry = {
            "iteration": it,
            "function_evals": fe_records.get(it, 0),
            "objs": objs,
            "elitist": iter_elitist.get(it, None),
            "best_obj": min(objs) if objs else None,
            "avg_obj": sum(objs) / len(objs) if objs else None,
            "std_obj": (sum((o - sum(objs)/len(objs))**2 for o in objs) / len(objs)) ** 0.5 if len(objs) > 1 else 0.0,
        }
        data["iterations"].append(entry)

    # Extract validation results
    for m in re.finditer(r'Validation run\s+(\d+)/10:\s+fitness=([0-9.]+)', text):
        data["validation_fitnesses"].append(float(m.group(2)))

    m_val = re.search(r'Validation over 10 runs:\s*mean=([0-9.]+),\s*std=([0-9.]+)', text)
    if m_val:
        data["validation_mean"] = float(m_val.group(1))
        data["validation_std"] = float(m_val.group(2))

    return data


def try_import_matplotlib():
    """Try to import matplotlib, return False if not available."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        return True
    except ImportError:
        return False


def plot_convergence(data: dict, output_path: Path):
    """Plot convergence curve: best/elitist/avg vs iteration."""
    import matplotlib.pyplot as plt
    import numpy as np

    iterations = data["iterations"]
    if not iterations:
        print("  No iteration data to plot.")
        return

    its = [e["iteration"] for e in iterations]
    bests = [e["best_obj"] for e in iterations]
    avgs = [e["avg_obj"] for e in iterations]
    stds = [e["std_obj"] for e in iterations]
    elitists = [e["elitist"] for e in iterations]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot all individual points as scatter
    for e in iterations:
        objs = e["objs"]
        ax.scatter([e["iteration"]] * len(objs), objs, color="gray", alpha=0.3, s=20, zorder=2,
                   label="Individuals" if e["iteration"] == its[0] else "")

    # Plot avg ± std band
    its_arr = np.array(its)
    avgs_arr = np.array(avgs)
    stds_arr = np.array(stds)
    ax.fill_between(its_arr, avgs_arr - stds_arr, avgs_arr + stds_arr,
                    alpha=0.15, color="orange", label="Avg ± Std")

    # Plot avg line
    ax.plot(its, avgs, "o-", color="orange", markersize=6, linewidth=1.5, label="Average")

    # Plot elitist line
    ax.plot(its, elitists, "s-", color="red", markersize=7, linewidth=2, label="Elitist (Best So Far)")

    # Plot best per iteration
    ax.plot(its, bests, "^-", color="blue", markersize=6, linewidth=1.5, alpha=0.7, label="Best (This Iteration)")

    # Mark overall best
    if data["best_obj_overall"] is not None:
        ax.axhline(y=data["best_obj_overall"], color="green", linestyle="--", alpha=0.5,
                   label=f"Overall Best: {data['best_obj_overall']:.4f}")

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Objective Value", fontsize=12)
    ax.set_title(f"Convergence Curve — {data['problem'].upper()} ({data['algorithm'].upper()})", fontsize=14)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=its[0] - 0.5 if len(its) > 1 else its[0] - 1)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_convergence_fe(data: dict, output_path: Path):
    """Plot convergence curve vs function evaluations."""
    import matplotlib.pyplot as plt
    import numpy as np

    iterations = data["iterations"]
    if not iterations:
        print("  No iteration data to plot.")
        return

    fes = [e["function_evals"] for e in iterations]
    bests = [e["best_obj"] for e in iterations]
    avgs = [e["avg_obj"] for e in iterations]
    stds = [e["std_obj"] for e in iterations]
    elitists = [e["elitist"] for e in iterations]

    fig, ax = plt.subplots(figsize=(10, 6))

    fes_arr = np.array(fes)
    avgs_arr = np.array(avgs)
    stds_arr = np.array(stds)
    ax.fill_between(fes_arr, avgs_arr - stds_arr, avgs_arr + stds_arr,
                    alpha=0.15, color="orange", label="Avg ± Std")
    ax.plot(fes, avgs, "o-", color="orange", markersize=6, linewidth=1.5, label="Average")
    ax.plot(fes, elitists, "s-", color="red", markersize=7, linewidth=2, label="Elitist (Best So Far)")
    ax.plot(fes, bests, "^-", color="blue", markersize=6, linewidth=1.5, alpha=0.7, label="Best (This Iteration)")

    if data["best_obj_overall"] is not None:
        ax.axhline(y=data["best_obj_overall"], color="green", linestyle="--", alpha=0.5,
                   label=f"Overall Best: {data['best_obj_overall']:.4f}")

    ax.set_xlabel("Function Evaluations", fontsize=12)
    ax.set_ylabel("Objective Value", fontsize=12)
    ax.set_title(f"Convergence Curve (by FE) — {data['problem'].upper()} ({data['algorithm'].upper()})", fontsize=14)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_validation(data: dict, output_path: Path):
    """Plot validation results: bar chart of 10 runs with mean±std."""
    import matplotlib.pyplot as plt
    import numpy as np

    fitnesses = data["validation_fitnesses"]
    if not fitnesses:
        print("  No validation data to plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(1, len(fitnesses) + 1)
    colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(fitnesses)))
    bars = ax.bar(x, fitnesses, color=colors, edgecolor="navy", linewidth=0.8, width=0.6)

    # Data labels on bars
    for i, (bar, val) in enumerate(zip(bars, fitnesses)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9, rotation=0)

    # Mean ± std line
    if data["validation_mean"] is not None:
        mean_val = data["validation_mean"]
        std_val = data["validation_std"] if data["validation_std"] is not None else 0
        ax.axhline(y=mean_val, color="red", linestyle="--", linewidth=2,
                   label=f"Mean: {mean_val:.2f}")
        ax.fill_between([x[0] - 0.5, x[-1] + 0.5],
                        mean_val - std_val, mean_val + std_val,
                        alpha=0.15, color="red", label=f"± Std: {std_val:.2f}")

    ax.set_xlabel("Validation Run", fontsize=12)
    ax.set_ylabel("Fitness Value", fontsize=12)
    ax.set_title(f"Validation Results (10 Runs) — {data['problem'].upper()}", fontsize=14)
    ax.set_xticks(x)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_population_box(data: dict, output_path: Path):
    """Plot box plot of population distribution per iteration."""
    import matplotlib.pyplot as plt

    iterations = data["iterations"]
    if not iterations:
        print("  No iteration data to plot.")
        return

    # Filter iterations with at least 2 data points (box plot requirement)
    valid_its = [e for e in iterations if len(e["objs"]) >= 2]
    if not valid_its:
        # Fall back to scatter if too few points
        valid_its = iterations

    fig, ax = plt.subplots(figsize=(10, 6))

    its = [e["iteration"] for e in valid_its]
    objs_list = [e["objs"] for e in valid_its]
    elitists = [e["elitist"] for e in valid_its]

    if all(len(objs) >= 2 for objs in objs_list):
        # Box plot
        bp = ax.boxplot(objs_list, positions=its, widths=0.5, patch_artist=True, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="purple", markersize=6))
        for patch in bp["boxes"]:
            patch.set_facecolor("lightblue")
            patch.set_alpha(0.6)
    else:
        # Scatter plot fallback
        for e in valid_its:
            ax.scatter([e["iteration"]] * len(e["objs"]), e["objs"],
                       color="lightblue", alpha=0.6, s=30, zorder=2)

    # Overlay elitist
    ax.plot(its, elitists, "s-", color="red", markersize=8, linewidth=2, label="Elitist")

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Objective Value", fontsize=12)
    ax.set_title(f"Population Distribution — {data['problem'].upper()}", fontsize=14)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_dashboard(data: dict, output_path: Path):
    """Plot 2x2 combined dashboard."""
    import matplotlib.pyplot as plt
    import numpy as np

    iterations = data["iterations"]
    fitnesses = data["validation_fitnesses"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"Optimization Dashboard — {data['problem'].upper()} ({data['algorithm'].upper()})\n"
                 f"LLM: {data['llm']}  |  "
                 f"Best Overall: {data['best_obj_overall']:.4f}" if data['best_obj_overall'] else "",
                 fontsize=16, fontweight="bold")

    # --- Top Left: Convergence ---
    ax1 = axes[0, 0]
    if iterations:
        its = [e["iteration"] for e in iterations]
        bests = [e["best_obj"] for e in iterations]
        avgs = [e["avg_obj"] for e in iterations]
        stds = [e["std_obj"] for e in iterations]
        elitists = [e["elitist"] for e in iterations]

        for e in iterations:
            ax1.scatter([e["iteration"]] * len(e["objs"]), e["objs"],
                        color="gray", alpha=0.2, s=15)

        its_arr = np.array(its)
        avgs_arr = np.array(avgs)
        stds_arr = np.array(stds)
        if len(its) >= 2:
            ax1.fill_between(its_arr, avgs_arr - stds_arr, avgs_arr + stds_arr,
                             alpha=0.12, color="orange")
        ax1.plot(its, avgs, "o-", color="orange", markersize=5, linewidth=1.5, label="Avg")
        ax1.plot(its, elitists, "s-", color="red", markersize=6, linewidth=2, label="Elitist")
        ax1.plot(its, bests, "^-", color="blue", markersize=5, linewidth=1, alpha=0.7, label="Best")
        if data["best_obj_overall"] is not None:
            ax1.axhline(y=data["best_obj_overall"], color="green", linestyle="--", alpha=0.5)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Objective Value")
    ax1.set_title("Convergence")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # --- Top Right: Box Plot ---
    ax2 = axes[0, 1]
    if iterations:
        its = [e["iteration"] for e in iterations]
        objs_list = [e["objs"] for e in iterations]
        elitists = [e["elitist"] for e in iterations]

        if all(len(objs) >= 2 for objs in objs_list):
            bp = ax2.boxplot(objs_list, positions=its, widths=0.5, patch_artist=True, showmeans=True,
                             meanprops=dict(marker="D", markerfacecolor="purple", markersize=5))
            for patch in bp["boxes"]:
                patch.set_facecolor("lightblue")
                patch.set_alpha(0.6)
        else:
            for e in iterations:
                ax2.scatter([e["iteration"]] * len(e["objs"]), e["objs"],
                           color="lightblue", alpha=0.6, s=25)
        ax2.plot(its, elitists, "s-", color="red", markersize=6, linewidth=2, label="Elitist")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Objective Value")
    ax2.set_title("Population Distribution")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # --- Bottom Left: Validation ---
    ax3 = axes[1, 0]
    if fitnesses:
        x = np.arange(1, len(fitnesses) + 1)
        colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(fitnesses)))
        bars = ax3.bar(x, fitnesses, color=colors, edgecolor="navy", linewidth=0.6, width=0.6)
        for bar, val in zip(bars, fitnesses):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f"{val:.2f}", ha="center", va="bottom", fontsize=8)
        if data["validation_mean"] is not None:
            mean_val = data["validation_mean"]
            std_val = data["validation_std"] if data["validation_std"] is not None else 0
            ax3.axhline(y=mean_val, color="red", linestyle="--", linewidth=2)
            ax3.fill_between([x[0] - 0.5, x[-1] + 0.5],
                             mean_val - std_val, mean_val + std_val,
                             alpha=0.12, color="red")
        ax3.set_xticks(x)
    ax3.set_xlabel("Validation Run")
    ax3.set_ylabel("Fitness")
    ax3.set_title("Validation Results (10 Runs)")
    ax3.grid(True, alpha=0.3, axis="y")

    # --- Bottom Right: Summary ---
    ax4 = axes[1, 1]
    ax4.axis("off")
    summary_lines = [
        f"Problem:      {data['problem']}",
        f"Algorithm:    {data['algorithm'].upper()}",
        f"LLM:          {data['llm']}",
        f"Iterations:   {len(iterations) if iterations else 0}",
        "",
        f"Overall Best: {data['best_obj_overall']:.4f}" if data["best_obj_overall"] else "Overall Best: N/A",
    ]
    if iterations:
        first_best = iterations[0]["best_obj"]
        last_best = iterations[-1]["best_obj"]
        improvement = ((first_best - last_best) / first_best * 100) if first_best != 0 else 0
        summary_lines.extend([
            f"Initial Best: {first_best:.4f}",
            f"Final Best:   {last_best:.4f}",
            f"Improvement:  {improvement:.1f}%",
        ])
        summary_lines.append("")
        # Best code snippet (first 3 lines)
    if data["validation_mean"] is not None:
        summary_lines.extend([
            f"Validation:",
            f"  Mean: {data['validation_mean']:.4f}",
            f"  Std:  {data['validation_std']:.4f}" if data["validation_std"] else "",
        ])

    text = "\n".join(summary_lines)
    ax4.text(0.05, 0.95, text, transform=ax4.transAxes, fontsize=11, fontfamily="monospace",
             verticalalignment="top", bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="hypersonic_pso 优化结果可视化工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/plot_hypersonic_results.py
  python scripts/plot_hypersonic_results.py -d outputs/hypersonic_pso-pso/2026-07-20_14-20-52/
  python scripts/plot_hypersonic_results.py --type convergence
  python scripts/plot_hypersonic_results.py --type validation
        """,
    )
    parser.add_argument("-d", "--output-dir", type=str, default=None,
                        help="Run output directory (default: outputs/latest)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output directory for plots (default: visualizations/<timestamp>/)")
    parser.add_argument("--type", type=str, default="all",
                        choices=["all", "convergence", "convergence_fe", "validation", "box", "dashboard"],
                        help="Type of plot to generate (default: all)")
    args = parser.parse_args()

    # Check matplotlib
    if not try_import_matplotlib():
        print("Error: matplotlib is required but not installed.")
        print("Install it with: pip install matplotlib")
        sys.exit(1)

    # Determine run output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
        if not output_dir.is_dir():
            print(f"Error: output directory not found: {output_dir}")
            sys.exit(1)
    else:
        latest = Path("outputs/latest")
        if not latest.exists():
            print("Error: outputs/latest does not exist.")
            print("Run optimization first, or specify --output-dir.")
            sys.exit(1)
        output_dir = latest.resolve()
        print(f"Using latest run: {output_dir}")

    # Find log file
    log_path = find_log_file(output_dir)
    print(f"Parsing log: {log_path}")

    # Parse
    data = parse_log(log_path)
    print(f"  Problem: {data['problem']}")
    print(f"  Algorithm: {data['algorithm']}")
    print(f"  LLM: {data['llm']}")
    print(f"  Iterations parsed: {len(data['iterations'])}")
    for e in data["iterations"]:
        print(f"    Iteration {e['iteration']}: {len(e['objs'])} individuals, "
              f"best={e['best_obj']:.4f}, avg={e['avg_obj']:.4f}, elitist={e['elitist']}")
    print(f"  Validation runs: {len(data['validation_fitnesses'])}")
    if data["validation_mean"] is not None:
        print(f"  Validation mean±std: {data['validation_mean']:.4f} ± {data['validation_std']:.4f}")

    # Determine visualization output directory
    timestamp = output_dir.name
    if args.output:
        viz_dir = Path(args.output)
    else:
        viz_dir = Path("visualizations") / timestamp / "optimization"
    viz_dir.mkdir(parents=True, exist_ok=True)
    print(f"Visualization output: {viz_dir}/")

    # Generate plots
    plot_type = args.type
    if plot_type in ("all", "convergence"):
        plot_convergence(data, viz_dir / "convergence.png")
    if plot_type in ("all", "convergence_fe"):
        plot_convergence_fe(data, viz_dir / "convergence_fe.png")
    if plot_type in ("all", "validation"):
        plot_validation(data, viz_dir / "validation.png")
    if plot_type in ("all", "box"):
        plot_population_box(data, viz_dir / "population_box.png")
    if plot_type in ("all", "dashboard"):
        plot_dashboard(data, viz_dir / "dashboard.png")

    print("Done.")


def find_log_file(output_dir: Path) -> Path:
    """Find the .log file in the output directory."""
    log_files = list(output_dir.glob("*.log"))
    if not log_files:
        print(f"Error: no .log file found in {output_dir}")
        sys.exit(1)
    if len(log_files) > 1:
        # Pick the largest one (the main run log)
        log_files.sort(key=lambda p: p.stat().st_size, reverse=True)
    return log_files[0]


if __name__ == "__main__":
    main()
