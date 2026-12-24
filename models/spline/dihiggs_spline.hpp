// -----------------------------------------------------------------------------
// dihiggs_spline.hpp: the B-spline model of the gluon-fusion di-Higgs spectrum at
// NLO in QCD, sqrt(s) = 13 TeV, in the Higgs effective field theory (HEFT).
//
// Header only; needs only the C++11 standard library, and works in ROOT macros. It
// reads two data files, by default from the folder given to the constructor:
//     spline_model.txt              the model
//     spline_fit_covariance.bin     for the fit uncertainty
//
//     #include "dihiggs_spline.hpp"
//     dihiggs::Spline model("models/spline");
//     dihiggs::Prediction p = model.spectrum({1, 1, 0, 0, 0});    // the SM
//     // p.sigma[k], p.sd[k]: fb in bin k, from p.edges[k] to p.edges[k+1] (GeV)
//
// theta is always {kappa_lambda, c_t, c_tt, c_ggh, c_gghh}. The model and the
// uncertainties are those of dihiggs_spline.py; see README.md.
//
// P. Bhat, N. De Filippis, K.F. Johnson, H.B. Prosper, R. Starnes
// https://github.com/hbprosper/dihiggs
// -----------------------------------------------------------------------------
#ifndef DIHIGGS_SPLINE_HPP
#define DIHIGGS_SPLINE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dihiggs {

// The prediction in each bin (fb), or at each mass (fb/GeV; then edges is empty)
struct Prediction {
  std::vector<double> edges;   // the bin edges (GeV)
  std::vector<double> sigma;   // the cross section
  std::vector<double> fit;     // the fit uncertainty
  std::vector<double> syst;    // the systematic uncertainty
  std::vector<double> sd;      // the two in quadrature
};

class Spline {
 public:
  explicit Spline(const std::string& folder = ".") {
    std::map<std::string, std::vector<double> > d = read(folder + "/spline_model.txt");
    m_lo_   = get(d, "range").at(0);
    m_hi_   = get(d, "range").at(1);
    m_h_    = get(d, "m_h").at(0);
    breaks_ = get(d, "breaks");
    eps_    = get(d, "eps_poly");
    beta_   = get(d, "beta");
    J_      = breaks_.size() + 2;
    if (beta_.size() != N * J_ || eps_.size() != 3)
      throw std::runtime_error("dihiggs::Spline: spline_model.txt is not complete");

    // the knots: the breakpoints, with each end repeated three more times
    knots_.assign(3, m_lo_);
    knots_.insert(knots_.end(), breaks_.begin(), breaks_.end());
    knots_.insert(knots_.end(), 3, m_hi_);

    readCovariance(folder + "/spline_fit_covariance.bin");
    gaussLegendre(16, x_, w_);
  }

  // The 80 bins of 15 GeV from 255 to 1455 GeV
  std::vector<double> defaultEdges() const {
    std::vector<double> e(81);
    for (std::size_t k = 0; k < e.size(); ++k) e[k] = m_lo_ + BIN() * k;
    return e;
  }

  // The cross section in each bin (fb), with its uncertainties
  Prediction spectrum(const std::vector<double>& theta) const {
    return spectrum(theta, defaultEdges());
  }

  // The same for any increasing bin edges within 255-1455 GeV. The systematic
  // uncertainty is defined for 15 GeV bins; a wider bin is cut into bins of at most
  // 15 GeV, whose systematic uncertainties are added linearly (the conservative choice).
  Prediction spectrum(const std::vector<double>& theta, const std::vector<double>& edges) const {
    if (edges.size() < 2) throw std::invalid_argument("dihiggs::Spline: at least two bin edges are needed");
    check(edges);
    const std::vector<double> C = monomials(theta);
    Prediction p;
    p.edges = edges;
    for (std::size_t k = 0; k + 1 < edges.size(); ++k) {
      const double a = edges[k], b = edges[k + 1];
      const int n = static_cast<int>(std::ceil((b - a) / BIN() - 1e-9));
      std::vector<double> total(J_, 0.0);        // the integrals of phi B_j over the bin
      double syst = 0.0;
      for (int i = 0; i < n; ++i) {
        const double lo = a + (b - a) * i / n, hi = a + (b - a) * (i + 1) / n;
        const std::vector<double> I = integrals(lo, hi);
        for (std::size_t j = 0; j < J_; ++j) total[j] += I[j];
        syst += epsilon(0.5 * (lo + hi)) * sum(C, I, true);
      }
      fill(p, C, total, syst);
    }
    return p;
  }

  // d sigma/dm (fb/GeV) at the masses m (GeV), with its uncertainties
  Prediction density(const std::vector<double>& theta, const std::vector<double>& m) const {
    const std::vector<double> C = monomials(theta);
    Prediction p;
    for (std::size_t k = 0; k < m.size(); ++k) {
      check(std::vector<double>(1, m[k]));
      const std::vector<double> R = basis(m[k]);
      fill(p, C, R, epsilon(m[k]) * sum(C, R, true));
    }
    return p;
  }

  // The relative systematic uncertainty in the integrals of the a_i, at the mass m
  double epsilon(double m) const {
    const double u = (m - 855.0) / 600.0;
    return std::exp((eps_[0] * u + eps_[1]) * u + eps_[2]);
  }

  // The 23 monomials C_i(theta)
  static std::vector<double> monomials(const std::vector<double>& theta) {
    if (theta.size() != 5)
      throw std::invalid_argument("dihiggs::Spline: theta = {kappa_lambda, c_t, c_tt, c_ggh, c_gghh}");
    const double kl = theta[0], ct = theta[1], ctt = theta[2], cg = theta[3], cgg = theta[4];
    const double C[N] = {
      ct*ct*ct*ct,   ctt*ctt,       ct*ct*kl*kl,   cg*cg*kl*kl,   cgg*cgg,
      ctt*ct*ct,     kl*ct*ct*ct,   ct*kl*ctt,     cg*kl*ctt,     ctt*cgg,
      cg*kl*ct*ct,   cgg*ct*ct,     kl*kl*cg*ct,   cgg*ct*kl,     cg*cgg*kl,
      ct*ct*ct*cg,   ct*ctt*cg,     ct*cg*cg*kl,   ct*cg*cgg,     ct*ct*cg*cg,
      ctt*cg*cg,     cg*cg*cg*kl,   cg*cg*cgg};
    return std::vector<double>(C, C + N);
  }

  // phi(m) B_j(m) for all j (zero outside 255-1455 GeV)
  std::vector<double> basis(double m) const {
    std::vector<double> out(J_, 0.0);
    if (m < m_lo_ || m > m_hi_) return out;
    // the interval [breaks_[k], breaks_[k+1]) that contains m (the last includes m_hi)
    std::size_t k = std::upper_bound(breaks_.begin(), breaks_.end(), m) - breaks_.begin();
    k = std::min(k, breaks_.size() - 1) - 1;
    // the four B-splines that are not zero there, by the Cox-de Boor recursion
    const std::size_t s = k + 3;                 // knots_[s] <= m < knots_[s+1]
    double B[4] = {1.0, 0.0, 0.0, 0.0}, left[4], right[4];
    for (int p = 1; p <= 3; ++p) {
      left[p]  = m - knots_[s + 1 - p];
      right[p] = knots_[s + p] - m;
      double saved = 0.0;
      for (int r = 0; r < p; ++r) {
        const double t = B[r] / (right[r + 1] + left[p - r]);
        B[r]  = saved + right[r + 1] * t;
        saved = left[p - r] * t;
      }
      B[p] = saved;
    }
    const double phi = std::sqrt(std::max(0.0, 1.0 - 4.0 * m_h_ * m_h_ / (m * m)));
    for (int r = 0; r < 4; ++r) out[k + r] = phi * B[r];
    return out;
  }

 private:
  static const std::size_t N = 23;               // the number of functions a_i
  static double BIN() { return 15.0; }           // GeV: the bin width of the POWHEG spectra

  double m_lo_, m_hi_, m_h_;
  std::size_t J_;                                // the number of B-splines
  std::vector<double> breaks_, knots_, eps_, beta_, U_, x_, w_;

  // The integrals of phi B_j from a to b: cut at the breakpoints, where the splines
  // change polynomial; each piece by Gauss-Legendre quadrature
  std::vector<double> integrals(double a, double b) const {
    std::vector<double> cuts(1, a), out(J_, 0.0);
    for (std::size_t i = 0; i < breaks_.size(); ++i)
      if (breaks_[i] > a && breaks_[i] < b) cuts.push_back(breaks_[i]);
    cuts.push_back(b);
    for (std::size_t c = 0; c + 1 < cuts.size(); ++c) {
      const double h = 0.5 * (cuts[c + 1] - cuts[c]), mid = 0.5 * (cuts[c + 1] + cuts[c]);
      for (std::size_t g = 0; g < x_.size(); ++g) {
        const std::vector<double> V = basis(mid + h * x_[g]);
        for (std::size_t j = 0; j < J_; ++j) out[j] += h * w_[g] * V[j];
      }
    }
    return out;
  }

  // sum_i C_i A_i, or sum_i |C_i A_i|, with A_i = sum_j beta_ij R_j
  double sum(const std::vector<double>& C, const std::vector<double>& R, bool absolute) const {
    double total = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      double A = 0.0;
      for (std::size_t j = 0; j < J_; ++j) A += beta_[i * J_ + j] * R[j];
      total += absolute ? std::fabs(C[i] * A) : C[i] * A;
    }
    return total;
  }

  // The fit uncertainty of sum_ij C_i beta_ij R_j = x . beta: |U x|, where the
  // covariance of beta is U^T U and U is lower triangular
  double fitSd(const std::vector<double>& C, const std::vector<double>& R) const {
    std::vector<std::size_t> used;               // most R_j are zero
    for (std::size_t j = 0; j < J_; ++j) if (R[j] != 0.0) used.push_back(j);
    const std::size_t P = N * J_;
    double var = 0.0;
    for (std::size_t r = 0; r < P; ++r) {
      const double* row = &U_[r * (r + 1) / 2];
      double y = 0.0;
      for (std::size_t i = 0; i < N; ++i)
        for (std::size_t q = 0; q < used.size(); ++q) {
          const std::size_t c = i * J_ + used[q];
          if (c <= r) y += row[c] * C[i] * R[used[q]];
        }
      var += y * y;
    }
    return std::sqrt(var);
  }

  // add one bin (or mass) to a prediction, converting pb to fb
  void fill(Prediction& p, const std::vector<double>& C, const std::vector<double>& R, double syst) const {
    const double fit = fitSd(C, R);
    p.sigma.push_back(1e3 * sum(C, R, false));
    p.fit.push_back(1e3 * fit);
    p.syst.push_back(1e3 * syst);
    p.sd.push_back(1e3 * std::sqrt(fit * fit + syst * syst));
  }

  void check(const std::vector<double>& m) const {
    for (std::size_t k = 0; k < m.size(); ++k)
      if (!(m[k] >= m_lo_ - 1e-9 && m[k] <= m_hi_ + 1e-9) || (k > 0 && m[k] <= m[k - 1]))
        throw std::invalid_argument("dihiggs::Spline: the masses must increase and lie within 255-1455 GeV");
  }

  // ---- reading the data files ---------------------------------------------------
  // "name n" followed by n numbers, repeated; # starts a comment
  static std::map<std::string, std::vector<double> > read(const std::string& filename) {
    std::ifstream f(filename.c_str());
    if (!f) throw std::runtime_error("dihiggs::Spline: cannot open " + filename);
    std::string text, line;
    while (std::getline(f, line)) text += line.substr(0, line.find('#')) + "\n";
    std::istringstream in(text);
    std::map<std::string, std::vector<double> > d;
    std::string name;
    std::size_t n;
    while (in >> name >> n) {
      std::vector<double> v(n);
      for (std::size_t i = 0; i < n; ++i)
        if (!(in >> v[i])) throw std::runtime_error("dihiggs::Spline: error in " + filename);
      d[name] = v;
    }
    return d;
  }

  static const std::vector<double>& get(const std::map<std::string, std::vector<double> >& d, const std::string& name) {
    std::map<std::string, std::vector<double> >::const_iterator it = d.find(name);
    if (it == d.end()) throw std::runtime_error("dihiggs::Spline: " + name + " is missing in the model file");
    return it->second;
  }

  // the lower triangle of U, row by row, as 8-byte little-endian numbers
  void readCovariance(const std::string& filename) {
    const std::size_t P = N * J_, n = P * (P + 1) / 2;
    std::ifstream f(filename.c_str(), std::ios::binary);
    if (!f) throw std::runtime_error("dihiggs::Spline: cannot open " + filename);
    std::vector<unsigned char> bytes(8 * n);
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (static_cast<std::size_t>(f.gcount()) != bytes.size() || f.peek() != std::ifstream::traits_type::eof())
      throw std::runtime_error("dihiggs::Spline: " + filename + " does not match spline_model.txt");
    U_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::uint64_t v = 0;
      for (int b = 7; b >= 0; --b) v = (v << 8) | bytes[8 * i + b];
      std::memcpy(&U_[i], &v, 8);
    }
  }

  // The n-point Gauss-Legendre rule on [-1, 1]: the zeros of the Legendre
  // polynomial P_n, by Newton's method
  static void gaussLegendre(int n, std::vector<double>& x, std::vector<double>& w) {
    const double pi = std::acos(-1.0);
    x.resize(n);
    w.resize(n);
    for (int i = 0; i < n; ++i) {
      double t = std::cos(pi * (i + 0.75) / (n + 0.5)), dp = 1.0;
      for (int it = 0; it < 100; ++it) {
        double p0 = 1.0, p1 = t;
        for (int k = 2; k <= n; ++k) {
          const double p2 = ((2 * k - 1) * t * p1 - (k - 1) * p0) / k;
          p0 = p1;
          p1 = p2;
        }
        dp = n * (t * p1 - p0) / (t * t - 1.0);
        const double step = p1 / dp;
        t -= step;
        if (std::fabs(step) < 1e-15) break;
      }
      x[i] = t;
      w[i] = 2.0 / ((1.0 - t * t) * dp * dp);
    }
  }
};

}  // namespace dihiggs

#endif
