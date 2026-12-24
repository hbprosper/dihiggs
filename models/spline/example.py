# How to use the B-spline model. From this folder:   python example.py
from dihiggs_spline import DiHiggsSpline

model = DiHiggsSpline()

# theta = (kappa_lambda, c_t, c_tt, c_ggh, c_gghh): here the Standard Model
theta = [1, 1, 0, 0, 0]

# the cross section in any bins between 255 and 1455 GeV
edges     = [255, 300, 350, 400, 450, 500, 600, 800, 1455]
sigma, sd = model.spectrum(theta, edges)

print('   m_hh (GeV)    cross section (fb)')
for k in range(len(sigma)):
    print(f'{edges[k]:5.0f} - {edges[k + 1]:5.0f}   {sigma[k]:8.4f} +- {sd[k]:.4f}')

# the density at a mass
density, sd = model.density(theta, 400.0)
print(f'd sigma/dm at 400 GeV: {density[0]:.5f} +- {sd[0]:.5f} fb/GeV')
