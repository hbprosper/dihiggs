// Compares dihiggs_spline.hpp with the reference values. From this folder:
//     g++ -std=c++11 -O2 -o test_spline test_spline.cpp && ./test_spline
#include <cstdio>
#include "dihiggs_spline.hpp"

int main() {
  dihiggs::Spline model(".");
  std::ifstream f("reference.txt");
  std::string line;
  int n = 0;
  double worst = 0.0;
  std::vector<double> last;
  dihiggs::Prediction p;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream in(line);
    std::vector<double> r(10);                       // theta (5), m_lo, m_hi, sigma, fit, syst
    for (std::size_t i = 0; i < r.size(); ++i) in >> r[i];
    const std::vector<double> theta(r.begin(), r.begin() + 5);
    if (theta != last) { p = model.spectrum(theta); last = theta; }
    const int k = n % 80;
    const double mine[3] = {p.sigma[k], p.fit[k], p.syst[k]};
    for (int i = 0; i < 3; ++i) worst = std::max(worst, std::fabs(mine[i] / r[7 + i] - 1.0));
    ++n;
  }
  const bool ok = n > 0 && worst < 1e-7;
  std::printf("B-spline model (C++): %d reference bins, largest relative difference %.1e: %s\n", n, worst, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
