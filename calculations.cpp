// SPDX-License-Identifier: GPL-3.0-only
// Licensed under the GNU General Public License v3.0. See LICENSE.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

omp_sched_t parse_schedule(const std::string &schedule) {
    if (schedule == "static") {
        return omp_sched_static;
    }

    if (schedule == "dynamic") {
        return omp_sched_dynamic;
    }
    if (schedule == "guided") {
        return omp_sched_guided;
    }
    throw std::invalid_argument("schedule must be one of: static, dynamic, guided");
}

void configure_schedule(const std::string &schedule) {
    const omp_sched_t kind = parse_schedule(schedule);
    const int chunk_size = kind == omp_sched_dynamic ? 4096 : 0;
    omp_set_schedule(kind, chunk_size);
}

void print_v(const std::vector<double> &T) {
    for (auto i : T) std::cout << i << " ";
    std::cout << std::endl;
}

inline double D(double x) {
    // Коэффициент теплопроводности меняется в точке x = 0.5.
    if (x < 0.5)
        return 1;
    else
        return 2;
}

/*
    явный интегратор уравнения теплопроводности
*/
std::vector<double> apparent_integration(
    const std::vector<double> &x,           // массив координат (положений точек)
    double                     tau,         // шаг по времени
    const double               iterations,  // число итераций
    std::vector<double>       &T_0,         // массив значений температуры (включает как
                                            // начальные, так и граничные условия)
    size_t num_threads = 1,                 // число потоков
    const std::string &schedule = "static" // расписание OpenMP
) {
    // Распределяем внутренние узлы между потоками и оставляем границы
    // для отдельной последовательной обработки после каждой итерации.
    configure_schedule(schedule);
    const size_t        n = x.size();
    std::vector<double> T(T_0.size(), 0);
#pragma omp parallel num_threads(num_threads)
    {
        for (int i = 0; i < iterations; ++i) {
#pragma omp for simd schedule(runtime)
            for (size_t j = 1; j < n - 1; ++j) {
                // x0 и x2 задают середины левой и правой границ контрольного объёма.
                double x0 = 0.5 * (x[j] + x[j - 1]);
                double x2 = 0.5 * (x[j + 1] + x[j]);
                // hj используется для перехода от потока к производной по координате.
                double hj = std::abs(x[j + 1] - x[j]);
                // F1 и F2 — потоки через левую и правую границы узла.
                double F1     = D(x0) * (T_0[j] - T_0[j - 1]) / hj;
                double F2     = D(x2) * (T_0[j + 1] - T_0[j]) / hj;
                double div_hj = 1.0 / hj;
                // Разность потоков определяет изменение температуры за шаг tau.
                T[j]          = (F2 - F1) * div_hj * tau + T_0[j];  // явная схема интегрирования
            }

#pragma omp single
            {
                // Граничные условия Неймана: поток на границе равен нулю.
                T[0]     = T[1];
                T.back() = *(T.rbegin() + 1);
                // Новый слой становится исходным для следующей временной итерации.
                std::copy(T.begin(), T.end(), T_0.begin());
            }
        }
    }
    return T;
}

/*
    неявный интегратор уравнения теплопроводности
*/
std::vector<double> implicit_integration(
    const std::vector<double> &x,           // массив координат (положений точек)
    double                     tau,         // коэфициент для неявной схемы
    const double               iterations,  // число итераций
    std::vector<double>
          &T_0,  // массив значений температуры (включает как начальные, так и граничные условия)
    size_t num_threads = 1  // число потоков
) {
    if (x.size() < 3 || T_0.size() != x.size()) {
        throw std::invalid_argument("x and T_0 must have the same size of at least 3");
    }

    static_cast<void>(num_threads);

    const std::size_t   n = x.size();
    std::vector<double> T(n, 0.0);
    std::vector<double> upper(n, 0.0);
    std::vector<double> rhs(n, 0.0);

    for (int i = 0; i < iterations; ++i) {
        // Начинаем прямой ход трёхдиагональной прогонки с левого условия T[0] = T[1].
        upper[0]              = 1.0;
        rhs[0]                = 0.0;
        double previous_upper = upper[0];
        double previous_rhs   = rhs[0];

        for (std::size_t j = 1; j < n - 1; ++j) {
            // Строим строку трёхдиагональной системы для узла j.
            double x0 = 0.5 * (x[j] + x[j - 1]);
            double x2 = 0.5 * (x[j + 1] + x[j]);

            double hj            = std::abs(x[j + 1] - x[j]);
            double div_h2        = 1.0 / (hj * hj);
            double lower         = -D(x0) * tau * div_h2;
            double diagonal      = 1.0 + tau * div_h2 * (D(x2) + D(x0));
            double current_upper = -D(x2) * tau * div_h2;
            double denominator   = diagonal + lower * previous_upper;

            // Сохраняем преобразованные коэффициенты для обратного хода.
            upper[j]       = -current_upper / denominator;
            rhs[j]         = (T_0[j] - lower * previous_rhs) / denominator;
            previous_upper = upper[j];
            previous_rhs   = rhs[j];
        }

        // Закрываем систему правым условием T[n - 1] = T[n - 2].
        const double last_denominator = 1.0 - previous_upper;
        rhs.back()                    = previous_rhs / last_denominator;
        T.back()                      = rhs.back();
        // Обратный ход восстанавливает температуры справа налево.
        for (std::size_t j = n - 1; j > 0; --j) {
            T[j - 1] = upper[j - 1] * T[j] + rhs[j - 1];
        }
        std::copy(T.begin(), T.end(), T_0.begin());
    }
    return T;
}

std::vector<double> implicit_integration_cascade(
    const std::vector<double> &x,           // массив координат (положений точек)
    double                     tau,         // коэффициент для неявной схемы
    int                        iterations,  // число итераций по времени
    std::vector<double>       &T_0,         // начальные и граничные условия
    std::size_t                num_threads = 1,
    const std::string         &schedule    = "static") {
    if (x.size() < 3 || T_0.size() != x.size()) {
        throw std::invalid_argument("x and T_0 must have the same size of at least 3");
    }

    const std::size_t n       = x.size();
    const int         threads = static_cast<int>(num_threads > 0 ? num_threads : 1);
    configure_schedule(schedule);

    // a, b, c и d описывают трёхдиагональную СЛАУ; next хранит следующий уровень каскада.
    std::vector<double> a(n, 0.0), b(n, 1.0), c(n, 0.0), d(n, 0.0);
    std::vector<double> a_next(n, 0.0), b_next(n, 0.0), c_next(n, 0.0), d_next(n, 0.0);
    std::vector<double> T(n, 0.0);

    // Матрица зависит только от сетки и tau, поэтому её коэффициенты вычисляются один раз.
    std::vector<double> base_a(n, 0.0), base_b(n, 1.0), base_c(n, 0.0);
    base_b[0] = 1.0;
    base_c[0] = -1.0;  // T[0] - T[1] = 0

#pragma omp parallel for num_threads(threads) schedule(runtime)
    for (std::ptrdiff_t j = 1; j < static_cast<std::ptrdiff_t>(n) - 1; ++j) {
        // Формируем коэффициенты строки СЛАУ для внутреннего узла.
        double x0 = 0.5 * (x[j] + x[j - 1]);
        double x2 = 0.5 * (x[j + 1] + x[j]);

        double hj     = std::abs(x[j + 1] - x[j]);
        double div_h2 = 1.0 / (hj * hj);

        base_a[j] = -D(x0) * tau * div_h2;
        base_b[j] = 1.0 + tau * div_h2 * (D(x2) + D(x0));
        base_c[j] = -D(x2) * tau * div_h2;
    }

    base_a[n - 1] = -1.0;  // -T[n-2] + T[n-1] = 0
    base_b[n - 1] = 1.0;

    for (int iter = 0; iter < iterations; ++iter) {
// 1. Восстанавливаем исходную СЛАУ и правую часть текущего временного слоя.
#pragma omp parallel for num_threads(threads) schedule(runtime)
        for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(n); ++j) {
            a[j] = base_a[j];
            b[j] = base_b[j];
            c[j] = base_c[j];
            d[j] = (j == 0 || j == static_cast<std::ptrdiff_t>(n) - 1) ? 0.0 : T_0[j];
        }

        // 2. На каждом уровне исключаем связи с соседями на расстоянии s.
        for (std::size_t s = 1; s < n; s <<= 1) {
#pragma omp parallel for num_threads(threads) schedule(runtime)
            for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(n); ++j) {
                double alpha = 0.0;
                double gamma = 0.0;

                double new_a = 0.0;
                double new_b = b[j];
                double new_c = 0.0;
                double new_d = d[j];

                // Если слева есть сосед, исключаем его влияние через alpha.
                if (j >= static_cast<std::ptrdiff_t>(s)) {
                    alpha = -a[j] / b[j - s];
                    new_a = alpha * a[j - s];
                    new_b += alpha * c[j - s];
                    new_d += alpha * d[j - s];
                }

                // Если справа есть сосед, исключаем его влияние через gamma.
                if (j + static_cast<std::ptrdiff_t>(s) < static_cast<std::ptrdiff_t>(n)) {
                    gamma = -c[j] / b[j + s];
                    new_c = gamma * c[j + s];
                    new_b += gamma * a[j + s];
                    new_d += gamma * d[j + s];
                }

                a_next[j] = new_a;
                b_next[j] = new_b;
                c_next[j] = new_c;
                d_next[j] = new_d;
            }

            // Обмен буферов за O(1) перед следующим ярусом каскада
            std::swap(a, a_next);
            std::swap(b, b_next);
            std::swap(c, c_next);
            std::swap(d, d_next);
        }

// 3. После каскада все уравнения независимы, поэтому решение находится делением.
#pragma omp parallel for num_threads(threads) schedule(runtime)
        for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(n); ++j) {
            T[j]   = d[j] / b[j];
            T_0[j] = T[j];
        }
    }

    return T;
}
/*
    неявный интегратор уравнения теплопроводности (метод Якоби)
*/
std::vector<double> implicit_integration_jacobi(
    const std::vector<double> &x,               // массив координат (положений точек)
    double                     tau,             // шаг по времени
    const double               iterations,      // число временных шагов
    std::vector<double>       &T_0,             // массив значений температуры
    size_t num_threads = 1, // число потоков
    const std::string &schedule = "static"
) {
    if (x.size() < 3 || T_0.size() != x.size()) {
        throw std::invalid_argument("x and T_0 must have the same size of at least 3");
    }

    const std::size_t n                     = x.size();
    const std::size_t max_jacobi_iterations = 1000;
    const double      tolerance             = 1e-8;
    configure_schedule(schedule);

    // Коэффициенты матрицы не зависят от времени, поэтому вычисляем их один раз заранее.
    std::vector<double> lower(n, 0.0);
    std::vector<double> upper(n, 0.0);
    std::vector<double> inv_diagonal(n, 0.0);

#pragma omp parallel for simd num_threads(num_threads) schedule(runtime)
    for (std::size_t j = 1; j < n - 1; ++j) {
        const double x0     = 0.5 * (x[j] + x[j - 1]);
        const double x2     = 0.5 * (x[j + 1] + x[j]);
        const double hj     = std::abs(x[j + 1] - x[j]);
        const double div_h2 = 1.0 / (hj * hj);

        const double d_left  = D(x0);
        const double d_right = D(x2);

        lower[j]        = -d_left * tau * div_h2;
        upper[j]        = -d_right * tau * div_h2;
        inv_diagonal[j] = 1.0 / (1.0 + tau * div_h2 * (d_right + d_left));
    }

    std::vector<double> T_curr(n, 0.0);
    std::vector<double> T_next(n, 0.0);

    for (int step = 0; step < iterations; ++step) {
        // Начальное приближение берём из предыдущего временного слоя.
        T_curr = T_0;

        for (std::size_t k = 0; k < max_jacobi_iterations; ++k) {
            // Одновременно обновляем внутренние узлы и ищем максимальную ошибку итерации.
            double max_diff = 0.0;

#pragma omp parallel for num_threads(num_threads) schedule(runtime) reduction(max : max_diff)
            for (std::size_t j = 1; j < n - 1; ++j) {
                const double value =
                    (T_0[j] - lower[j] * T_curr[j - 1] - upper[j] * T_curr[j + 1]) *
                    inv_diagonal[j];
                T_next[j] = value;

                const double diff = std::abs(value - T_curr[j]);
                if (diff > max_diff) {
                    max_diff = diff;
                }
            }

            // Граничные условия Неймана: производная температуры на границах равна нулю.
            T_next[0]     = T_next[1];
            T_next[n - 1] = T_next[n - 2];

            std::swap(T_curr, T_next);

            // При малом изменении решение считается сошедшимся.
            if (max_diff < tolerance) {
                break;
            }
        }

        T_0 = T_curr;
    }

    return T_0;
}

/*
    неявный интегратор нелинейного уравнения теплопроводности
*/
std::vector<double> nonlinear_implicit_integration(
    const std::vector<double> &x,                    // массив координат (положений точек)
    double                     tau,                  // шаг по времени
    std::size_t                iterations,           // число временных шагов
    const std::vector<double> &initial_temperature,  // начальное распределение температуры
    double                     sigma = 0.5,          // параметр неявной схемы
    double      beta = 0.5,                // показатель зависимости теплопроводности от температуры
    std::size_t nonlinear_iterations = 3,  // число итераций нелинейного уточнения
    size_t      num_threads          = 1   // число потоков (алгоритм выполняется последовательно)
) {
    if (x.size() < 3 || initial_temperature.size() != x.size()) {
        throw std::invalid_argument(
            "x and initial_temperature must have the same size of at least 3");
    }

    const std::size_t n = x.size();
    const double      h = std::abs(x[1] - x[0]);
    if (h == 0.0) {
        throw std::invalid_argument("x must contain distinct coordinates");
    }
    const double inv_h2 = 1.0 / (h * h);

    // Теплопроводность зависит от координаты и текущей температуры.
    const auto kappa = [beta](double x_value, double temperature) {
        return D(x_value) * std::pow(temperature, beta);
    };
    const auto derivative_kappa = [beta](double x_value, double temperature) {
        if (beta == 0.0) {
            return 0.0;
        }
        return D(x_value) * beta * std::pow(temperature, beta - 1.0);
    };

    std::vector<double> previous = initial_temperature;
    std::vector<double> current  = previous;
    std::vector<double> correction(n, 0.0);
    std::vector<double> A(n, 0.0);
    std::vector<double> B(n, 0.0);

    for (std::size_t step = 0; step < iterations; ++step) {
        // previous — готовый временной слой, current — уточняемое решение.
        for (std::size_t iteration = 0; iteration < nonlinear_iterations; ++iteration) {
            // A и B содержат коэффициенты прямого хода для уравнения поправки.
            std::fill(A.begin(), A.end(), 0.0);
            std::fill(B.begin(), B.end(), 0.0);

            // Сначала строим строку, связанную с левой границей.
            const double x_left     = 0.5 * (x[0] + x[1]);
            const double t_left     = 0.5 * (current[0] + current[1]);
            const double k_left     = kappa(x_left, t_left);
            const double dk_left    = derivative_kappa(x_left, t_left);
            const double delta_left = current[1] - current[0];

            const double c0 = sigma * tau * (k_left + 0.5 * dk_left * delta_left) * inv_h2;
            const double b0 = -1.0 + sigma * tau * (-k_left + 0.5 * dk_left * delta_left) * inv_h2;
            A[1]            = -c0 / b0;

            const double t_left_previous = 0.5 * (previous[0] + previous[1]);
            const double d0              = sigma * tau * delta_left * k_left * inv_h2 +
                                           (1.0 - sigma) * tau * (previous[1] - previous[0]) *
                                               kappa(x_left, t_left_previous) * inv_h2 +
                                           (previous[0] - current[0]);
            B[1]                         = -d0 / b0;

            // Для внутренних узлов вычисляем коэффициенты линеаризованной схемы.
            for (std::size_t i = 1; i < n - 1; ++i) {
                const double x_post         = 0.5 * (x[i] + x[i + 1]);
                const double x_prev         = 0.5 * (x[i] + x[i - 1]);
                const double t_prev         = 0.5 * (current[i] + current[i - 1]);
                const double t_post         = 0.5 * (current[i + 1] + current[i]);
                const double t_prev_initial = 0.5 * (previous[i] + previous[i - 1]);
                const double t_post_initial = 0.5 * (previous[i + 1] + previous[i]);

                const double k_prev     = kappa(x_prev, t_prev);
                const double k_post     = kappa(x_post, t_post);
                const double dk_prev    = derivative_kappa(x_prev, t_prev);
                const double dk_post    = derivative_kappa(x_post, t_post);
                const double delta_prev = current[i] - current[i - 1];
                const double delta_post = current[i + 1] - current[i];

                const double a_i = sigma * tau * (k_prev - 0.5 * dk_prev * delta_prev) * inv_h2;
                const double b_i = -1.0 + sigma * tau *
                                              (-k_post + 0.5 * dk_post * delta_post - k_prev -
                                               0.5 * dk_prev * delta_prev) *
                                              inv_h2;
                const double c_i = sigma * tau * (k_post + 0.5 * dk_post * delta_post) * inv_h2;
                const double d_i =
                    sigma * tau * (delta_post * k_post - delta_prev * k_prev) * inv_h2 +
                    (1.0 - sigma) * tau *
                        ((previous[i + 1] - previous[i]) * kappa(x_post, t_post_initial) -
                         (previous[i] - previous[i - 1]) * kappa(x_prev, t_prev_initial)) *
                        inv_h2 +
                    (previous[i] - current[i]);

                const double denominator = a_i * A[i] + b_i;
                A[i + 1]                 = -c_i / denominator;
                B[i + 1]                 = -(a_i * B[i] + d_i) / denominator;
            }

            // По правому условию находим последнюю поправку и выполняем обратный ход.
            correction[n - 1] = B[n - 1] / (1.0 - A[n - 1]);
            for (std::size_t j = n - 1; j > 0; --j) {
                correction[j - 1] = A[j] * correction[j] + B[j];
            }

            // Обновляем решение поправкой и снова задаём граничные значения.
            current[n - 2] = current[n - 1];
            current[0]     = current[1];
            for (std::size_t j = 0; j < n; ++j) {
                current[j] += correction[j];
            }
        }
        previous = current;
    }

    return current;
}