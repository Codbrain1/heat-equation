#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

void print_v(const std::vector<double> &T) {
    for (auto i : T) std::cout << i << " ";
    std::cout << std::endl;
}

inline double D(double x) {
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
    size_t num_threads = 1                  // число потоков
) {
    const size_t        n = x.size();
    std::vector<double> T(T_0.size(), 0);
#pragma omp parallel num_threads(num_threads)
    {
        for (int i = 0; i < iterations; ++i) {
#pragma omp for simd schedule(static)
            for (size_t j = 1; j < n - 1; ++j) {
                // вычисляем x
                double x0 = 0.5 * (x[j] + x[j - 1]);
                double x2 = 0.5 * (x[j + 1] + x[j]);
                // вычисляем h
                double hj = std::abs(x[j + 1] - x[j]);
                //  вычисляем F
                double F1     = D(x0) * (T_0[j] - T_0[j - 1]) / hj;
                double F2     = D(x2) * (T_0[j + 1] - T_0[j]) / hj;
                double div_hj = 1.0 / hj;
                T[j]          = (F2 - F1) * div_hj * tau + T_0[j];  // явная схема интегрирования
            }

#pragma omp single
            {
                T[0]     = T[1];
                T.back() = *(T.rbegin() + 1);  // последний элемент = предпоследний элемент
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
        // T[0] = T[1], as in the explicit scheme.
        upper[0]              = 1.0;
        rhs[0]                = 0.0;
        double previous_upper = upper[0];
        double previous_rhs   = rhs[0];

        for (std::size_t j = 1; j < n - 1; ++j) {
            double x0 = 0.5 * (x[j] + x[j - 1]);
            double x2 = 0.5 * (x[j + 1] + x[j]);

            double hj            = std::abs(x[j + 1] - x[j]);
            double div_h2        = 1.0 / (hj * hj);
            double lower         = -D(x0) * tau * div_h2;
            double diagonal      = 1.0 + tau * div_h2 * (D(x2) + D(x0));
            double current_upper = -D(x2) * tau * div_h2;
            double denominator   = diagonal + lower * previous_upper;

            upper[j]       = -current_upper / denominator;
            rhs[j]         = (T_0[j] - lower * previous_rhs) / denominator;
            previous_upper = upper[j];
            previous_rhs   = rhs[j];
        }

        // T[n - 1] = T[n - 2], as in the explicit scheme.
        const double last_denominator = 1.0 - previous_upper;
        rhs.back()                    = previous_rhs / last_denominator;
        T.back()                      = rhs.back();
        for (std::size_t j = n - 1; j > 0; --j) {
            T[j - 1] = upper[j - 1] * T[j] + rhs[j - 1];
        }
        std::copy(T.begin(), T.end(), T_0.begin());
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
    size_t                     num_threads = 1  // число потоков
) {
    if (x.size() < 3 || T_0.size() != x.size()) {
        throw std::invalid_argument("x and T_0 must have the same size of at least 3");
    }

    const std::size_t n                     = x.size();
    const std::size_t max_jacobi_iterations = 1000;
    const double      tolerance             = 1e-8;

    // Коэффициенты матрицы не зависят от времени — вычисляем их один раз заранее
    std::vector<double> lower(n, 0.0);
    std::vector<double> upper(n, 0.0);
    std::vector<double> inv_diagonal(n, 0.0);

#pragma omp parallel for simd num_threads(num_threads) schedule(static)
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
        // Начальное приближение для Якоби — распределение с предыдущего временного слоя
        T_curr = T_0;

        for (std::size_t k = 0; k < max_jacobi_iterations; ++k) {
            double max_diff = 0.0;

#pragma omp parallel for num_threads(num_threads) schedule(static) reduction(max : max_diff)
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

            // Граничные условия Неймана: T[0] = T[1], T[n - 1] = T[n - 2]
            T_next[0]     = T_next[1];
            T_next[n - 1] = T_next[n - 2];

            std::swap(T_curr, T_next);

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
        for (std::size_t iteration = 0; iteration < nonlinear_iterations; ++iteration) {
            std::fill(A.begin(), A.end(), 0.0);
            std::fill(B.begin(), B.end(), 0.0);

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

            correction[n - 1] = B[n - 1] / (1.0 - A[n - 1]);
            for (std::size_t j = n - 1; j > 0; --j) {
                correction[j - 1] = A[j] * correction[j] + B[j];
            }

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