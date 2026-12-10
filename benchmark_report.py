# SPDX-License-Identifier: GPL-3.0-only
# Licensed under the GNU General Public License v3.0. See LICENSE.

import argparse
import csv
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter, process_time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})

_dll_handles = [
    os.add_dll_directory(str(path))
    for path in (Path(r"C:\Qt\Tools\mingw1310_64\bin"),
                 Path(r"C:\Qt\Tools\mingw1310_64\x86_64-w64-mingw32\lib"))
    if path.is_dir()
]
import integration

METHODS = {
    "explicit": (integration.apparent_integration, True),
    "implicit": (integration.implicit_integration, False),
    "cascade": (integration.implicit_integration_cascade, True),
    "jacobi": (integration.implicit_integration_jacobi, True),
    "nonlinear": (integration.nonlinear_implicit_integration, False),
}
SCHEDULES = ("static", "dynamic", "guided")
SIZES = (1000, 2000, 5000, 10000, 20000, 50000, 100000)
# The cascade algorithm performs O(N log2(N)) work per time step. Its smaller
# step count keeps the million-node measurement bounded while all its compared
# configurations still use identical inputs.
METHOD_STEPS = {
    "explicit": 100,
    "implicit": 5,
    "cascade": 3,
    "jacobi": 5,
    "nonlinear": 1,
}
SCALING_SIZES = {
    "explicit": 100000,
    "cascade": 100000,
    "jacobi": 100000,
}
REPEATS = 2
MIN_CPU_SECONDS = 0.25
DEFAULT_OUTPUT = Path("benchmark_results")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Измерить производительность численных схем и построить графики"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="каталог для CSV и графиков (по умолчанию: benchmark_results)",
    )
    return parser.parse_args()


def measure(method, size, steps, threads, schedule):
    x = np.linspace(0.0, 1.0, size)
    positions = x.tolist()
    initial = (1.0 - x).tolist()
    tau = 0.9 * (1.0 / (size - 1)) ** 2 / 4.0
    function, parallel = METHODS[method]
    if method == "nonlinear":
        args = (positions, tau, steps, initial, 0.5, 0.5, 3, threads)
    elif parallel:
        args = (positions, tau, steps, initial, threads, schedule)
    else:
        args = (positions, tau, steps, initial, threads)
    wall_start = perf_counter()
    cpu_start = process_time()
    calls = 0
    while process_time() - cpu_start < MIN_CPU_SECONDS:
        result = function(*args)
        calls += 1
    wall_elapsed = (perf_counter() - wall_start) / calls
    cpu_elapsed = (process_time() - cpu_start) / calls
    if len(result) != size or not np.isfinite(result).all():
        raise ValueError(f"Invalid result: {method}, {size}, {threads}, {schedule}")
    return wall_elapsed, cpu_elapsed, calls


def main():
    args = parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, (_, parallel) in METHODS.items():
        steps = METHOD_STEPS[method]
        schedules = SCHEDULES if parallel else ("sequential",)
        for size in SIZES:
            active_schedules = schedules if not parallel or size <= SCALING_SIZES[method] else ("static",)
            for schedule in active_schedules:
                for threads in range(1, 9) if parallel and size == SCALING_SIZES[method] else (1,):
                    measure(method, size, steps, threads, schedule)
                    times = [measure(method, size, steps, threads, schedule) for _ in range(REPEATS)]
                    wall_times, cpu_times, sample_calls = zip(*times)
                    rows.append(dict(method=method, points=size, steps=steps,
                                     schedule=schedule, threads=threads,
                                     wall_seconds=statistics.median(wall_times),
                                     cpu_seconds=statistics.median(cpu_times),
                                     calls_per_sample=statistics.median(sample_calls),
                                     wall_samples=";".join(f"{t:.9f}" for t in wall_times),
                                     cpu_samples=";".join(f"{t:.9f}" for t in cpu_times)))
                print(method, size, schedule, flush=True)

    baselines = {(r["method"], r["points"]): r["wall_seconds"] for r in rows
                 if r["threads"] == 1 and r["schedule"] in ("static", "sequential")}
    for row in rows:
        row["cpu_seconds_per_cell"] = row["cpu_seconds"] / row["points"]
        row["speedup"] = baselines[row["method"], row["points"]] / row["wall_seconds"]
        row["efficiency"] = row["speedup"] / row["threads"]
    with (output / "measurements.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for method, (_, parallel) in METHODS.items():
        fig, axes = plt.subplots(1, 4 if parallel else 2,
                                 figsize=(21, 3.8) if parallel else (12, 3.8),
                                 constrained_layout=True, squeeze=False)
        axes = axes[0]
        method_rows = [r for r in rows if r["method"] == method]
        for schedule in (SCHEDULES if parallel else ("sequential",)):
            one = [r for r in method_rows if r["schedule"] == schedule and r["threads"] == 1]
            axes[0].plot([r["points"] for r in one], [r["wall_seconds"] for r in one], marker="o", label=schedule)
            axes[1].plot([r["points"] for r in one], [r["cpu_seconds_per_cell"] * 1e9 for r in one], marker="o", label=schedule)
            if parallel:
                scaling = [r for r in method_rows if r["schedule"] == schedule and r["points"] == SCALING_SIZES[method]]
                axes[2].plot([r["threads"] for r in scaling], [r["speedup"] for r in scaling], marker="o", label=schedule)
                axes[3].plot([r["threads"] for r in scaling], [r["efficiency"] for r in scaling], marker="o", label=schedule)
        axes[0].set(xlabel="Число узлов сетки", ylabel="Время выполнения, с", xscale="log", yscale="log")
        axes[1].set(xlabel="Число узлов сетки", ylabel="CPU нс / ячейку", xscale="log", yscale="log")
        if parallel:
            axes[2].set(xlabel="Число потоков", ylabel="Ускорение", xticks=range(1, 9))
            axes[3].set(xlabel="Число потоков", ylabel="Эффективность", xticks=range(1, 9))
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.legend()
        labels = {"explicit": "Явный метод (explicit)", "implicit": "Метод прогонки (implicit)",
                  "cascade": "Каскадный метод (cascade)", "jacobi": "Метод Якоби (implicit Jacobi)",
                  "nonlinear": "Нелинейный метод (nonlinear implicit)"}
        fig.suptitle(
            f"{labels[method]} — {METHOD_STEPS[method]} шагов"
            + (f", масштабирование: {SCALING_SIZES[method]} узлов" if parallel else ""),
            fontsize=10,
        )
        fig.savefig(output / f"{method}.png", dpi=150)
        plt.close(fig)
    (output / "environment.txt").write_text(
        f"{platform.platform()}\n{platform.processor()}\nPython {platform.python_version()}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
