#include "proxqp_alm.hpp"
#include <iostream>
#include <Eigen/Dense>

template <typename Scalar>
void run_test()
{
    using MatrixXs = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using VectorXs = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

    std::cout << "Running test with Scalar type: " << typeid(Scalar).name() << std::endl;

    // Define problem data
    // Minimize 0.5 * (x^2 + y^2)
    // Subject to x + y = 1
    //          x >= 0, y >= 0

    MatrixXs P(2, 2);
    P << Scalar(1.0), Scalar(0.0),
         Scalar(0.0), Scalar(1.0);

    VectorXs q(2);
    q << Scalar(0.0), Scalar(0.0);

    MatrixXs A(1, 2);
    A << Scalar(1.0), Scalar(1.0);

    VectorXs b(1);
    b << Scalar(1.0);

    MatrixXs C(0, 2); // No general inequalities
    VectorXs ubC(0);
    VectorXs lbC(0);

    VectorXs lb(2);
    lb << Scalar(0.0), Scalar(0.0);

    VectorXs ub(2);
    ub << std::numeric_limits<Scalar>::infinity(), std::numeric_limits<Scalar>::infinity();

    proxqp::QPProblem<Scalar> problem;
    problem.P = P;
    problem.q = q;
    problem.A = A;
    problem.b = b;
    problem.C = C;
    problem.ubC = ubC;
    problem.lbC = lbC;
    problem.lb = lb;
    problem.ub = ub;

    std::cout << "Initializing solver..." << std::endl;
    proxqp::ProxQP<Scalar> solver; 

    solver.settings().verbose = true;
    solver.settings().tolerance = Scalar(1e-5);

    solver.init(problem);

    std::cout << "Solving..." << std::endl;
    solver.solve();

    const auto& results = solver.results();

    std::cout << "Status: " << proxqp::to_string(results.status) << std::endl;
    std::cout << "Iterations: " << results.iterations << std::endl;
    std::cout << "Final Cost: " << results.final_cost << std::endl;
    std::cout << "Solution x: " << results.x.transpose() << std::endl;
    std::cout << "Dual lambda: " << results.lambda.transpose() << std::endl;

    // Check correctness
    bool ok = true;
    if (std::abs(results.x(0) - Scalar(0.5)) > Scalar(1e-4)) ok = false;
    if (std::abs(results.x(1) - Scalar(0.5)) > Scalar(1e-4)) ok = false;

    if (ok)
    {
        std::cout << "Test PASSED for " << typeid(Scalar).name() << std::endl;
    }
    else
    {
        std::cout << "Test FAILED for " << typeid(Scalar).name() << std::endl;
        exit(1);
    }
    std::cout << "------------------------------------------------" << std::endl;
}

int main()
{
    run_test<double>();
    run_test<float>();
    return 0;
}
