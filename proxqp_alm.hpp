#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace proxqp
{

namespace internal
{
template <typename Scalar>
struct Workspace;

template <typename Scalar>
constexpr Scalar K_INF = static_cast<Scalar>(1e20);
} // namespace internal

/**
 * @brief Status of the solver after execution.
 */
enum class SolverStatus : std::uint8_t
{
    Converged,
    MaxIterations,
    PrimalInfeasible,
    DualInfeasible,
    IllConditioned,
    Initialized,
    ProblemStructureMismatch,
    InvalidInput,
    Uninitialized
};

inline std::string to_string(SolverStatus status)
{
    switch (status)
    {
    case SolverStatus::Converged:
        return "Converged";
    case SolverStatus::MaxIterations:
        return "MaxIterations";
    case SolverStatus::PrimalInfeasible:
        return "PrimalInfeasible";
    case SolverStatus::DualInfeasible:
        return "DualInfeasible";
    case SolverStatus::IllConditioned:
        return "IllConditioned";
    case SolverStatus::Initialized:
        return "Initialized";
    case SolverStatus::ProblemStructureMismatch:
        return "ProblemStructureMismatch";
    case SolverStatus::InvalidInput:
        return "InvalidInput";
    case SolverStatus::Uninitialized:
        return "Uninitialized";
    }
    return "UnknownStatus";
}

template <typename Scalar>
struct QPProblem
{
    using MatrixXs = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using VectorXs = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

    MatrixXs P;
    VectorXs q;
    MatrixXs A;
    VectorXs b;
    MatrixXs C;
    VectorXs ubC;
    VectorXs lbC;
    VectorXs lb;
    VectorXs ub;
};

template <typename Scalar>
struct QPSolution
{
    using VectorXs = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

    struct Timings
    {
    };

    Timings timings;
    VectorXs x;
    SolverStatus status = SolverStatus::Uninitialized;
    int iterations = 0;
    Scalar final_cost = 0.0;
    VectorXs lambda;
    VectorXs mu;
};

template <typename Scalar>
struct Settings
{
    enum class ProblemType : std::uint8_t
    {
        QP,
        LP
    };

    enum class DenseBackend : std::uint8_t
    {
        PrimalLLT,
        PrimalDualLDLT,
        Auto
    };

    int max_iter = 1000;
    Scalar tolerance = 1e-5;
    Scalar rho = 1.0;
    Scalar rho_update_factor = 10.0;
    Scalar rho_max = 1e6;
    int inner_max_iter = 20;
    bool verbose = false;

    bool precondition = true;
    int precondition_max_iter = 10;
    Scalar precondition_epsilon = 1e-8;

    Scalar epsilon = 0.0;
    Scalar primal_weight = 1e-7;
    Scalar initial_epsilon = 0.0;
    Scalar epsilon_max = 1e-3;
    Scalar epsilon_step = 10.0;
    bool auto_epsilon = true;

    Scalar adaptive_rho_tolerance = 1.5;
    Scalar adaptive_rho_update_factor = 1.5;
    Scalar rho_min = 1e-6;

    ProblemType problem_type = ProblemType::QP;
    DenseBackend dense_backend = DenseBackend::Auto;
};

namespace internal
{

template <typename Scalar>
struct EffectiveProblemData
{
    using MatrixXs = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using VectorXs = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

    const MatrixXs& P;
    const VectorXs& q;
    const MatrixXs& A;
    const VectorXs& b;
    const MatrixXs& C;
    const VectorXs& d;
    const MatrixXs& Ct;
};

template <typename Scalar>
struct Workspace
{
    using MatrixXs = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using VectorXs = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

    int n = 0;
    int n_eq = 0;
    int n_ineq = 0;
    int n_ineq_in = 0;

    QPSolution<Scalar> results;

    VectorXs x, lambda, mu;
    VectorXs x_prev;

    VectorXs eq_residual, ineq_val, grad;
    VectorXs dx;

    MatrixXs H_base, H, AtA, Ct;
    MatrixXs KKT;
    VectorXs step_rhs;
    VectorXs tmp_kkt;

    Eigen::LLT<MatrixXs> llt;
    Eigen::LDLT<MatrixXs> ldlt;

    VectorXs tmp_n, tmp_eq, linear_param, tmp_col;
    VectorXs active_term;

    VectorXs ruiz_c, ruiz_r_eq, ruiz_r_ineq;
    VectorXs ruiz_delta_c, ruiz_delta_r_eq, ruiz_delta_r_ineq;

    MatrixXs P_scaled, A_scaled, C_scaled, Ct_scaled;
    VectorXs q_scaled, b_scaled, d_scaled;

    Scalar rho = 0;
    Scalar primal_weight = 0;
    Scalar current_eps = 0;

    typename Settings<Scalar>::DenseBackend dense_backend = Settings<Scalar>::DenseBackend::PrimalLLT;

    void reset()
    {
        x.setZero();
        lambda.setZero();
        mu.setZero();
        results.x.setZero();
        results.lambda.setZero();
        results.mu.setZero();
        results.status = SolverStatus::Uninitialized;
    }

    void resize(int n_in, int n_eq_in, int n_ineq_in_val)
    {
        n = n_in;
        n_eq = n_eq_in;
        n_ineq_in = n_ineq_in_val;
    }
};

template <typename Scalar>
void ruiz_equilibration(Workspace<Scalar>& ws, const QPProblem<Scalar>& problem, const Settings<Scalar>& settings)
{
    ws.ruiz_c.setConstant(Scalar(1.0));
    ws.ruiz_r_eq.setConstant(Scalar(1.0));
    ws.ruiz_r_ineq.setConstant(Scalar(1.0));

    if (!settings.precondition) return;

    const int n = ws.n;
    const int n_eq = ws.n_eq;
    const int n_ineq_in = ws.n_ineq_in;

    const bool has_P = (settings.problem_type == Settings<Scalar>::ProblemType::QP && problem.P.size() > 0);
    const bool has_A = (n_eq > 0);
    const bool has_C = (n_ineq_in > 0);

    if (has_P) ws.P_scaled = problem.P.cwiseAbs();
    if (has_A) ws.A_scaled = problem.A.cwiseAbs();
    if (has_C) ws.C_scaled = problem.C.cwiseAbs();

    for (int iter = 0; iter < settings.precondition_max_iter; ++iter)
    {
        if (n > 0)
        {
            const auto box_upper_start = Eigen::Index{2} * n_ineq_in;
            const auto box_lower_start = box_upper_start + n;
            ws.ruiz_delta_c = ws.ruiz_r_ineq.segment(box_upper_start, n).cwiseMax(ws.ruiz_r_ineq.segment(box_lower_start, n));
        }
        else
        {
            ws.ruiz_delta_c.setZero();
        }

        if (has_A) ws.ruiz_delta_r_eq.setZero();

        Eigen::Matrix<Scalar, Eigen::Dynamic, 1> r_c_effective;
        if (has_C)
        {
            r_c_effective = ws.ruiz_r_ineq.head(n_ineq_in).cwiseMax(ws.ruiz_r_ineq.segment(n_ineq_in, n_ineq_in));
            ws.ruiz_delta_r_ineq.head(n_ineq_in).setZero();
        }

        for (int j = 0; j < n; ++j)
        {
            Scalar& delta_c_j = ws.ruiz_delta_c(j);
            const Scalar c_j = ws.ruiz_c(j);

            if (has_P) delta_c_j = std::max(delta_c_j, (ws.P_scaled.col(j).array() * ws.ruiz_c.array()).maxCoeff());

            if (has_A)
            {
                const auto& col_A = ws.A_scaled.col(j);
                delta_c_j = std::max(delta_c_j, (col_A.array() * ws.ruiz_r_eq.array()).maxCoeff());
                ws.ruiz_delta_r_eq = ws.ruiz_delta_r_eq.cwiseMax(col_A * c_j);
            }

            if (has_C)
            {
                const auto& col_C = ws.C_scaled.col(j);
                delta_c_j = std::max(delta_c_j, (col_C.array() * r_c_effective.array()).maxCoeff());
                ws.ruiz_delta_r_ineq.head(n_ineq_in) = ws.ruiz_delta_r_ineq.head(n_ineq_in).cwiseMax(col_C * c_j);
            }
        }

        if (has_C) ws.ruiz_delta_r_ineq.segment(n_ineq_in, n_ineq_in) = ws.ruiz_delta_r_ineq.head(n_ineq_in);

        if (ws.n_ineq > 0)
        {
            if (n > 0)
            {
                ws.ruiz_delta_r_ineq.segment(Eigen::Index{2} * n_ineq_in, n) = ws.ruiz_c;
                ws.ruiz_delta_r_ineq.tail(n) = ws.ruiz_c;
            }
        }

        ws.tmp_n.noalias() = ws.ruiz_delta_c.cwiseProduct(ws.ruiz_c);
        ws.ruiz_c.array() *= (ws.tmp_n.array() > settings.precondition_epsilon).select(Scalar(1.0) / ws.tmp_n.array().sqrt(), Scalar(1.0));

        if (has_A)
        {
            ws.tmp_eq = ws.ruiz_delta_r_eq.cwiseProduct(ws.ruiz_r_eq);
            ws.ruiz_r_eq.array() *= (ws.tmp_eq.array() > settings.precondition_epsilon).select(Scalar(1.0) / ws.tmp_eq.array().sqrt(), Scalar(1.0));
        }

        if (ws.n_ineq > 0)
        {
            ws.ineq_val = ws.ruiz_delta_r_ineq.cwiseProduct(ws.ruiz_r_ineq);
            ws.ruiz_r_ineq.array() *= (ws.ineq_val.array() > settings.precondition_epsilon).select(Scalar(1.0) / ws.ineq_val.array().sqrt(), Scalar(1.0));
        }
    }
}

template <typename Scalar>
void prepare_scaled_data(Workspace<Scalar>& ws, const QPProblem<Scalar>& problem, const Settings<Scalar>& settings)
{
    ruiz_equilibration(ws, problem, settings);
    const bool is_lp = (settings.problem_type == Settings<Scalar>::ProblemType::LP);

    if (!is_lp && problem.P.size() > 0)
    {
        ws.P_scaled.resize(ws.n, ws.n);
        for (int j = 0; j < ws.n; ++j) ws.P_scaled.col(j) = problem.P.col(j).array() * ws.ruiz_c.array() * ws.ruiz_c(j);
    }
    else
    {
        ws.P_scaled.setZero();
    }

    ws.q_scaled = problem.q.cwiseProduct(ws.ruiz_c);

    if (ws.n_eq > 0)
    {
        ws.A_scaled.resize(ws.n_eq, ws.n);
        for (int j = 0; j < ws.n; ++j) ws.A_scaled.col(j) = problem.A.col(j).array() * ws.ruiz_r_eq.array() * ws.ruiz_c(j);
        ws.b_scaled = problem.b.cwiseProduct(ws.ruiz_r_eq);
    }

    if (ws.n_ineq > 0)
    {
        if (ws.n_ineq_in > 0)
        {
            ws.C_scaled.resize(ws.n_ineq_in, ws.n);
            for (int j = 0; j < ws.n; ++j) ws.C_scaled.col(j) = problem.C.col(j).array() * ws.ruiz_r_ineq.head(ws.n_ineq_in).array() * ws.ruiz_c(j);

            ws.d_scaled.head(ws.n_ineq_in) = problem.ubC.cwiseProduct(ws.ruiz_r_ineq.head(ws.n_ineq_in));

            if (problem.lbC.size() == ws.n_ineq_in)
                ws.d_scaled.segment(ws.n_ineq_in, ws.n_ineq_in) = -problem.lbC.cwiseProduct(ws.ruiz_r_ineq.segment(ws.n_ineq_in, ws.n_ineq_in));
            else
                ws.d_scaled.segment(ws.n_ineq_in, ws.n_ineq_in).setConstant(K_INF<Scalar>);
        }

        if (problem.ub.size() == ws.n)
             ws.d_scaled.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n) = problem.ub.cwiseProduct(ws.ruiz_r_ineq.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n));
        else
             ws.d_scaled.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n).setConstant(K_INF<Scalar>);

        if (problem.lb.size() == ws.n)
             ws.d_scaled.tail(ws.n) = -problem.lb.cwiseProduct(ws.ruiz_r_ineq.tail(ws.n));
        else
             ws.d_scaled.tail(ws.n).setConstant(K_INF<Scalar>);

        if (ws.n_ineq_in > 0) ws.Ct_scaled = ws.C_scaled.transpose();
    }
}

template <typename Scalar>
void compute_ineq_values(Workspace<Scalar>& ws, const EffectiveProblemData<Scalar>& data, const Settings<Scalar>& settings)
{
    if (ws.n_ineq_in > 0)
    {
        ws.ineq_val.head(ws.n_ineq_in).noalias() = data.C * ws.x;
        ws.ineq_val.segment(ws.n_ineq_in, ws.n_ineq_in) = -ws.ineq_val.head(ws.n_ineq_in);

        ws.ineq_val.head(ws.n_ineq_in) -= data.d.head(ws.n_ineq_in);
        ws.ineq_val.segment(ws.n_ineq_in, ws.n_ineq_in) -= data.d.segment(ws.n_ineq_in, ws.n_ineq_in);
    }

    if (settings.precondition)
    {
        ws.ineq_val.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n).noalias() =
            ws.x.cwiseProduct(ws.ruiz_c).cwiseProduct(ws.ruiz_r_ineq.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n)) - data.d.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n);
        ws.ineq_val.tail(ws.n).noalias() =
            (-ws.x).cwiseProduct(ws.ruiz_c).cwiseProduct(ws.ruiz_r_ineq.tail(ws.n)) - data.d.tail(ws.n);
    }
    else
    {
        ws.ineq_val.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n).noalias() = ws.x - data.d.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n);
        ws.ineq_val.tail(ws.n).noalias() = -ws.x - data.d.tail(ws.n);
    }
}

template <typename Scalar>
void compute_gradient(Workspace<Scalar>& ws, const EffectiveProblemData<Scalar>& data, const Settings<Scalar>& settings)
{
    if (settings.problem_type != Settings<Scalar>::ProblemType::LP && data.P.size() > 0)
    {
        ws.grad.noalias() = data.P * ws.x;
    }
    else
    {
        ws.grad.setZero();
    }

    if (ws.current_eps > Scalar(0.0))
    {
        ws.grad.noalias() += ws.current_eps * ws.x;
    }

    ws.grad += data.q;
    if (ws.n_eq > 0) ws.grad.noalias() += data.A.transpose() * ws.lambda;

    if (ws.n_ineq > 0)
    {
        if (ws.n_ineq_in > 0)
        {
            ws.grad.noalias() += data.Ct * ws.mu.head(ws.n_ineq_in);
            ws.grad.noalias() -= data.Ct * ws.mu.segment(ws.n_ineq_in, ws.n_ineq_in);
        }

        if (settings.precondition)
        {
             ws.grad.noalias() += ws.mu.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n).cwiseProduct(ws.ruiz_c).cwiseProduct(ws.ruiz_r_ineq.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n));
             ws.grad.noalias() -= ws.mu.tail(ws.n).cwiseProduct(ws.ruiz_c).cwiseProduct(ws.ruiz_r_ineq.tail(ws.n));
        }
        else
        {
            ws.grad.noalias() += ws.mu.segment(Eigen::Index{2} * ws.n_ineq_in, ws.n) - ws.mu.tail(ws.n);
        }
    }
}

template <typename Scalar>
bool compute_robust_llt(Workspace<Scalar>& ws, const Settings<Scalar>& settings)
{
    Scalar eps = ws.current_eps;
    while (true)
    {
        ws.H = ws.H_base;
        ws.H.diagonal().array() += eps;

        for (int i = 0; i < ws.n_ineq; ++i)
        {
            if (ws.active_term(i) > Scalar(0))
            {
                ws.tmp_col.setZero();

                if (i < ws.n_ineq_in) ws.tmp_col = ws.Ct_scaled.col(i);
                else if (i < 2 * ws.n_ineq_in) ws.tmp_col = -ws.Ct_scaled.col(i - ws.n_ineq_in);
                else if (i < 2 * ws.n_ineq_in + ws.n)
                {
                    int k = i - 2 * ws.n_ineq_in;
                    ws.tmp_col(k) = (settings.precondition) ? (ws.ruiz_c(k) * ws.ruiz_r_ineq(i)) : Scalar(1.0);
                }
                else
                {
                    int k = i - (2 * ws.n_ineq_in + ws.n);
                    ws.tmp_col(k) = (settings.precondition) ? -(ws.ruiz_c(k) * ws.ruiz_r_ineq(i)) : Scalar(-1.0);
                }

                ws.H.template selfadjointView<Eigen::Lower>().rankUpdate(ws.tmp_col, ws.rho);
            }
        }

        ws.llt.compute(ws.H);

        if (ws.llt.info() == Eigen::Success)
        {
             ws.current_eps = eps;
             return true;
        }

        if (!settings.auto_epsilon) return false;

        if (eps == Scalar(0.0)) eps = Scalar(1e-9);
        else eps *= settings.epsilon_step;

        if (eps > settings.epsilon_max) return false;
    }
}

template <typename Scalar>
bool compute_robust_ldlt(Workspace<Scalar>& ws, const EffectiveProblemData<Scalar>& data, const Settings<Scalar>& settings)
{
    const int n = ws.n;
    const int n_eq = ws.n_eq;
    Scalar eps = ws.current_eps;

    while (true)
    {
        ws.KKT.topLeftCorner(n, n) = ws.H_base;
        ws.KKT.topLeftCorner(n, n).diagonal().array() += eps;

        for (int i = 0; i < ws.n_ineq; ++i)
        {
            if (ws.active_term(i) > Scalar(0))
            {
                 ws.tmp_col.setZero();
                if (i < ws.n_ineq_in) ws.tmp_col = ws.Ct_scaled.col(i);
                else if (i < 2 * ws.n_ineq_in) ws.tmp_col = -ws.Ct_scaled.col(i - ws.n_ineq_in);
                else if (i < 2 * ws.n_ineq_in + ws.n)
                {
                    int k = i - 2 * ws.n_ineq_in;
                    ws.tmp_col(k) = (settings.precondition) ? (ws.ruiz_c(k) * ws.ruiz_r_ineq(i)) : Scalar(1.0);
                }
                else
                {
                    int k = i - (2 * ws.n_ineq_in + ws.n);
                    ws.tmp_col(k) = (settings.precondition) ? -(ws.ruiz_c(k) * ws.ruiz_r_ineq(i)) : Scalar(-1.0);
                }
                ws.KKT.topLeftCorner(n, n).template selfadjointView<Eigen::Lower>().rankUpdate(ws.tmp_col, ws.rho);
            }
        }

        if (n_eq > 0)
        {
            ws.KKT.topRightCorner(n, n_eq) = data.A.transpose();
            ws.KKT.bottomLeftCorner(n_eq, n) = data.A;
            ws.KKT.bottomRightCorner(n_eq, n_eq).setZero();
            ws.KKT.bottomRightCorner(n_eq, n_eq).diagonal().setConstant(Scalar(-1.0) / ws.rho);
        }

        ws.ldlt.compute(ws.KKT);

        if (ws.ldlt.info() == Eigen::Success)
        {
            ws.current_eps = eps;
            return true;
        }

        if (!settings.auto_epsilon) return false;

        if (eps == Scalar(0.0)) eps = Scalar(1e-9);
        else eps *= settings.epsilon_step;

        if (eps > settings.epsilon_max) return false;
    }
}

template <typename Scalar>
void solve_alm(Workspace<Scalar>& ws, const EffectiveProblemData<Scalar>& data, const Settings<Scalar>& settings)
{
    const bool use_ldlt = (ws.dense_backend == Settings<Scalar>::DenseBackend::PrimalDualLDLT);

    if (ws.n_eq > 0)
    {
        ws.AtA.setZero();
        ws.AtA.template selfadjointView<Eigen::Lower>().rankUpdate(data.A.transpose());
    }

    ws.rho = settings.rho;
    ws.primal_weight = settings.primal_weight;
    ws.current_eps = (settings.initial_epsilon > Scalar(0.0)) ? settings.initial_epsilon : settings.epsilon;

    if (settings.problem_type != Settings<Scalar>::ProblemType::LP && data.P.size() > 0)
        ws.H_base = data.P;
    else
        ws.H_base.setZero();

    if (ws.n_eq > 0 && !use_ldlt)
        ws.H_base.noalias() += ws.rho * ws.AtA;

    ws.H_base.diagonal().array() += ws.primal_weight;

    auto iter = 0;
    auto status = SolverStatus::MaxIterations;
    auto rho_prev = ws.rho;
    Scalar dual_residual = Scalar(-1.0);
    Scalar max_primal_residual = Scalar(0.0);

    if (settings.verbose)
        std::printf("%-5s | %-10s | %-10s | %-10s\n", "Iter", "Rho", "P.Res", "D.Res");

    for (; iter < settings.max_iter; ++iter)
    {
        ws.x_prev = ws.x;

        if (ws.rho != rho_prev)
        {
            if (ws.n_eq > 0 && !use_ldlt)
                ws.H_base.noalias() += (ws.rho - rho_prev) * ws.AtA;
            rho_prev = ws.rho;
        }

        ws.linear_param = data.q;
        ws.linear_param.noalias() -= ws.primal_weight * ws.x_prev;

        if (ws.n_eq > 0 && !use_ldlt)
        {
             ws.tmp_eq = ws.lambda - ws.rho * data.b;
             ws.linear_param.noalias() += data.A.transpose() * ws.tmp_eq;
        }

        for (int inner = 0; inner < settings.inner_max_iter; ++inner)
        {
            compute_ineq_values(ws, data, settings);
            if (ws.n_ineq > 0) ws.active_term = ws.mu + ws.rho * ws.ineq_val;

            bool factorize_ok = false;
            if (use_ldlt)
                factorize_ok = compute_robust_ldlt(ws, data, settings);
            else
                factorize_ok = compute_robust_llt(ws, settings);

            if (!factorize_ok)
            {
                status = SolverStatus::IllConditioned;
                iter = settings.max_iter;
                break;
            }

            ws.dx = -ws.linear_param;

            if (!use_ldlt && ws.n_ineq > 0)
            {
                 for (int i = 0; i < ws.n_ineq; ++i)
                 {
                      if (ws.active_term(i) > Scalar(0))
                      {
                           Scalar term = ws.mu(i) - ws.rho * data.d(i);
                           ws.tmp_col.setZero();
                            if (i < ws.n_ineq_in) ws.tmp_col = ws.Ct_scaled.col(i);
                            else if (i < 2 * ws.n_ineq_in) ws.tmp_col = -ws.Ct_scaled.col(i - ws.n_ineq_in);
                            else if (i < 2 * ws.n_ineq_in + ws.n)
                            {
                                int k = i - 2 * ws.n_ineq_in;
                                ws.tmp_col(k) = (settings.precondition) ? (ws.ruiz_c(k) * ws.ruiz_r_ineq(i)) : Scalar(1.0);
                            }
                            else
                            {
                                int k = i - (2 * ws.n_ineq_in + ws.n);
                                ws.tmp_col(k) = (settings.precondition) ? -(ws.ruiz_c(k) * ws.ruiz_r_ineq(i)) : Scalar(-1.0);
                            }
                           ws.dx -= ws.tmp_col * term;
                      }
                 }
            }

            if (use_ldlt)
            {
                ws.step_rhs.head(ws.n) = ws.dx;
                if (ws.n_eq > 0)
                {
                    ws.step_rhs.tail(ws.n_eq) = data.b;
                    ws.step_rhs.tail(ws.n_eq) -= (Scalar(1.0) / ws.rho) * ws.lambda;
                }
                ws.tmp_kkt = ws.ldlt.solve(ws.step_rhs);
                ws.x = ws.tmp_kkt.head(ws.n);
            }
            else
            {
                ws.x = ws.llt.solve(ws.dx);
            }
        }

        if (ws.n_eq > 0) ws.eq_residual = data.A * ws.x - data.b;
        max_primal_residual = Scalar(0.0);
        if (ws.n_eq > 0) max_primal_residual = std::max(max_primal_residual, ws.eq_residual.template lpNorm<Eigen::Infinity>());
        if (ws.n_ineq > 0)
        {
             compute_ineq_values(ws, data, settings);
             max_primal_residual = std::max(max_primal_residual, ws.ineq_val.maxCoeff());
        }

        compute_gradient(ws, data, settings);
        dual_residual = ws.grad.template lpNorm<Eigen::Infinity>();

        if (settings.verbose)
            std::cout << iter << "\t" << ws.rho << "\t" << max_primal_residual << "\t" << dual_residual << std::endl;

        if (max_primal_residual < settings.tolerance && dual_residual < settings.tolerance)
        {
            status = SolverStatus::Converged;
            break;
        }

        if (max_primal_residual > settings.adaptive_rho_tolerance * dual_residual)
            ws.rho = std::min(settings.rho_max, ws.rho * settings.adaptive_rho_update_factor);
        else if (dual_residual > settings.adaptive_rho_tolerance * max_primal_residual)
             ws.rho = std::max(settings.rho_min, ws.rho / settings.adaptive_rho_update_factor);

        if (ws.n_eq > 0) ws.lambda += ws.rho * ws.eq_residual;
        if (ws.n_ineq > 0) ws.mu = (ws.mu + ws.rho * ws.ineq_val).cwiseMax(Scalar(0.0));
    }

    ws.results.status = status;
    ws.results.iterations = iter;

    if (settings.precondition)
    {
        ws.results.x = ws.x.cwiseProduct(ws.ruiz_c);
        if (ws.n_eq > 0) ws.results.lambda = ws.lambda.cwiseProduct(ws.ruiz_r_eq);
        if (ws.n_ineq > 0) ws.results.mu = ws.mu.cwiseProduct(ws.ruiz_r_ineq);
    }
    else
    {
        ws.results.x = ws.x;
        ws.results.lambda = ws.lambda;
        ws.results.mu = ws.mu;
    }

    ws.results.final_cost = Scalar(0.0);
    if (settings.problem_type != Settings<Scalar>::ProblemType::LP && data.P.size() > 0)
    {
        ws.tmp_n.noalias() = data.P * ws.x;
        ws.results.final_cost = Scalar(0.5) * ws.x.dot(ws.tmp_n);
    }
    ws.results.final_cost += data.q.dot(ws.x);
}

} // namespace internal

template <typename Scalar>
class ProxQP
{
public:
    ProxQP()
    {
        workspace_ = std::make_unique<internal::Workspace<Scalar>>();
    }

    void init(const QPProblem<Scalar>& problem)
    {
        int dim_n = problem.P.rows();
        if (dim_n == 0) dim_n = problem.q.size();
        int dim_n_eq = problem.A.rows();

        int n_ineq_in = problem.C.rows();

        int total_ineq = 2 * n_ineq_in + 2 * dim_n;

        workspace_->resize(dim_n, dim_n_eq, n_ineq_in);
        workspace_->n_ineq = total_ineq;

        workspace_->reset();

        if (settings_.dense_backend == Settings<Scalar>::DenseBackend::Auto)
        {
            if (workspace_->n_eq > workspace_->n) settings_.dense_backend = Settings<Scalar>::DenseBackend::PrimalDualLDLT;
            else settings_.dense_backend = Settings<Scalar>::DenseBackend::PrimalLLT;
        }
        workspace_->dense_backend = settings_.dense_backend;

        workspace_->P_scaled.resize(dim_n, dim_n);
        workspace_->q_scaled.resize(dim_n);
        workspace_->A_scaled.resize(dim_n_eq, dim_n);
        workspace_->b_scaled.resize(dim_n_eq);
        workspace_->C_scaled.resize(n_ineq_in, dim_n);
        workspace_->d_scaled.resize(total_ineq);
        workspace_->Ct_scaled.resize(dim_n, n_ineq_in);

        workspace_->x.resize(dim_n); workspace_->x.setZero();
        workspace_->x_prev.resize(dim_n);
        workspace_->lambda.resize(dim_n_eq); workspace_->lambda.setZero();
        workspace_->mu.resize(total_ineq); workspace_->mu.setZero();

        workspace_->eq_residual.resize(dim_n_eq);
        workspace_->ineq_val.resize(total_ineq);
        workspace_->grad.resize(dim_n);
        workspace_->dx.resize(dim_n);
        workspace_->active_term.resize(total_ineq);
        workspace_->linear_param.resize(dim_n);
        workspace_->tmp_col.resize(dim_n);

        workspace_->ruiz_c.resize(dim_n);
        workspace_->ruiz_r_eq.resize(dim_n_eq);
        workspace_->ruiz_r_ineq.resize(total_ineq);
        workspace_->ruiz_delta_c.resize(dim_n);
        workspace_->ruiz_delta_r_eq.resize(dim_n_eq);
        workspace_->ruiz_delta_r_ineq.resize(total_ineq);

        if (settings_.dense_backend == Settings<Scalar>::DenseBackend::PrimalDualLDLT)
        {
            int kkt_size = dim_n + dim_n_eq;
            workspace_->KKT.resize(kkt_size, kkt_size);
            workspace_->step_rhs.resize(kkt_size);
            workspace_->tmp_kkt.resize(kkt_size);
        }
        else
        {
            workspace_->H_base.resize(dim_n, dim_n);
            workspace_->H.resize(dim_n, dim_n);
            workspace_->AtA.resize(dim_n, dim_n);
        }

        internal::prepare_scaled_data(*workspace_, problem, settings_);
    }

    void solve()
    {
         internal::EffectiveProblemData<Scalar> data{
             workspace_->P_scaled, workspace_->q_scaled,
             workspace_->A_scaled, workspace_->b_scaled,
             workspace_->C_scaled, workspace_->d_scaled,
             workspace_->Ct_scaled
         };

         internal::solve_alm(*workspace_, data, settings_);
    }

    const QPSolution<Scalar>& results() const { return workspace_->results; }
    Settings<Scalar>& settings() { return settings_; }

private:
    std::unique_ptr<internal::Workspace<Scalar>> workspace_;
    Settings<Scalar> settings_;
};

} // namespace proxqp
