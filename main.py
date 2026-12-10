import argparse
import os
from pathlib import Path
from time import perf_counter

# Python 3.8+ does not reliably search PATH for DLL dependencies of extensions.
_mingw_root = Path(r"C:\Qt\Tools\mingw1310_64")
_dll_directory_handles = [
    os.add_dll_directory(str(directory))
    for directory in (
        _mingw_root / "bin",
        _mingw_root / "x86_64-w64-mingw32" / "lib",
    )
    if directory.is_dir()
]

import integration
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

Beta = 0.5
sigma = 0.5

METHOD_LABELS = {
    "explicit": "Явная схема",
    "implicit": "Неявная схема",
    "cascade": "Неявная схема (каскадный метод)",
    "jacobi": "Неявная схема (метод Якоби)",
    "nonlinear": "Неявная нелинейная схема",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Анимация решения уравнения теплопроводности на C++"
    )
    parser.add_argument(
        "--method",
        choices=METHOD_LABELS,
        default="nonlinear",
        help="метод расчёта (по умолчанию: nonlinear)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="число потоков для C++-функций",
    )
    parser.add_argument(
        "--schedule",
        choices=("static", "dynamic", "guided"),
        default="static",
        help="расписание OpenMP для параллельных методов (по умолчанию: static)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=800 * 100 - 1,
        help="число устойчивых временных шагов",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=10000,
        help="число пространственных точек",
    )
    parser.add_argument(
        "--timing",
        "--time",
        action="store_true",
        help="измерять и выводить суммарное время вызовов C++-функции",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="выполнить все шаги без анимации для сравнения производительности",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должно быть положительным числом")
    if args.steps < 1:
        parser.error("--steps должно быть положительным числом")
    if args.points < 3:
        parser.error("--points должно быть не меньше 3")
    return args


args = parse_args()

# Число временных шагов и пространственных точек.
tn = args.steps + 1
xn = args.points
x = np.linspace(0.0, 1.0, xn)
x_values = x.tolist()
h_min = float(np.min(np.diff(x)))

# The explicit flux scheme is stable for tau <= h^2 / 4 when D <= 2.
max_explicit_tau = 0.9 * h_min**2 / 4.0
t = np.linspace(0.0, max_explicit_tau * args.steps, tn)

# Начальное распределение температуры.
T_0 = 1.0 - x

# Шаги по времени и координате.
tau = float(t[1] - t[0])
function_time = 0.0
function_calls = 0


def call_cpp(function, *function_args):
    global function_time, function_calls

    if not (args.timing or args.benchmark):
        return function(*function_args)

    start = perf_counter()
    try:
        return function(*function_args)
    finally:
        function_time += perf_counter() - start
        function_calls += 1


def advance_temperature(temperature, iterations=1):
    initial_values = temperature.tolist()

    if args.method == "explicit":
        result = call_cpp(
            integration.apparent_integration,
            x_values,
            tau,
            iterations,
            initial_values,
            args.threads,
            args.schedule,
        )
    elif args.method == "implicit":
        result = call_cpp(
            integration.implicit_integration,
            x_values,
            tau,
            iterations,
            initial_values,
            args.threads,
        )
    elif args.method == "cascade":
        result = call_cpp(
            integration.implicit_integration_cascade,
            x_values,
            tau,
            iterations,
            initial_values,
            args.threads,
            args.schedule,
        )
    elif args.method == "jacobi":
        result = call_cpp(
            integration.implicit_integration_jacobi,
            x_values,
            tau,
            iterations,
            initial_values,
            args.threads,
            args.schedule,
        )
    else:
        result = call_cpp(
            integration.nonlinear_implicit_integration,
            x_values,
            tau,
            iterations,
            initial_values,
            sigma,
            Beta,
            3,
            args.threads,
        )

    return np.asarray(result, dtype=float)


if args.benchmark:
    advance_temperature(T_0, args.steps)
    print(
        f"Время C++ для {args.steps} шагов: {function_time:.6f} с; "
        f"среднее: {function_time / args.steps:.9f} с/шаг"
    )
    raise SystemExit(0)


fig, ax = plt.subplots()
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.0)
ax.set_xlabel("x")
ax.set_ylabel("T")
(line0,) = ax.plot([], [], lw=2, label=METHOD_LABELS[args.method])
ax.legend()


def init():
    line0.set_data(x, T_0)
    ax.set_title(f"{METHOD_LABELS[args.method]}, t=0.00")
    return (line0,)


def update(frame):
    global T_0

    if frame > 0:
        T_0 = advance_temperature(T_0)

    line0.set_data(x, T_0)
    ax.set_title(f"{METHOD_LABELS[args.method]}, t={t[frame]:.2f}")
    return (line0,)


ani = FuncAnimation(
    fig,
    update,
    frames=range(tn),
    init_func=init,
    interval=1,
    blit=False,
    repeat=False,
    cache_frame_data=False,
)

plt.show()

if args.timing:
    if function_calls:
        average_time = function_time / function_calls
        print(
            f"Суммарное время вызовов C++: {function_time:.6f} с "
            f"за {function_calls} шагов; среднее: {average_time:.9f} с/шаг"
        )
    else:
        print("Вызовов C++-функции не было.")
