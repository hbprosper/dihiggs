// How to use the B-spline model in C++. From this folder:
//     g++ -std=c++11 -O2 -o example example.cpp && ./example
// or, in ROOT:   root -l -q example.cpp
#include <cstdio>
#include "dihiggs_spline.hpp"

int example() {
  dihiggs::Spline model(".");                        // the folder with the data files

  // theta = {kappa_lambda, c_t, c_tt, c_ggh, c_gghh}: here the Standard Model
  const std::vector<double> theta = {1, 1, 0, 0, 0};

  // the cross section in any bins between 255 and 1455 GeV
  const std::vector<double> edges = {255, 300, 350, 400, 450, 500, 600, 800, 1455};
  const dihiggs::Prediction p = model.spectrum(theta, edges);

  std::printf("   m_hh (GeV)    cross section (fb)\n");
  for (std::size_t k = 0; k < p.sigma.size(); ++k)
    std::printf("%5.0f - %5.0f   %8.4f +- %.4f\n", p.edges[k], p.edges[k + 1], p.sigma[k], p.sd[k]);

  // the density at a mass
  const dihiggs::Prediction d = model.density(theta, {400.0});
  std::printf("d sigma/dm at 400 GeV: %.5f +- %.5f fb/GeV\n", d.sigma[0], d.sd[0]);
  return 0;
}

int main() { return example(); }
