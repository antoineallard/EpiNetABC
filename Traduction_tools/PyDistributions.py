import numpy as np
from scipy.stats import nbinom, gamma
import matplotlib.pyplot as plt

cases = 100000
it_k = 0.5
it_R0 = 2

# Negative binomial distribution
mean = it_R0  # Average of person one infected person infects
prob_p = it_k / (it_R0 + it_k)  # Probability p
secondary = nbinom.rvs(n=it_k, p=prob_p, size=cases)

plt.figure()
plt.hist(secondary, bins=np.arange(np.amax(secondary)))
plt.title('Binomial distribution from scipy \n Cases = {}, k = {}, R0 = {}'.format(cases, it_k, it_R0))
plt.savefig('PyBinomial_distribution.png',dpi=600)
plt.show()

# Gamma shape distribution
gamma_shape = 2
it_sigma = 5
rate = gamma_shape/it_sigma

times = gamma.rvs(a=gamma_shape, scale=1/rate, size=cases)
plt.figure()
plt.hist(times, bins=np.arange(np.amax(times)))
plt.title('Gamma distribution from scipy \n Gamma_shape = {}, Sigma = {}'.format(gamma_shape, it_sigma))
plt.savefig('PyGamma_distribution.png',dpi=600)
plt.show()