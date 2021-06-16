import numpy as np
import scipy as sp
import scipy.special
import mpmath as mpm
import matplotlib.pyplot as plt
import time

ParameterError = ValueError("Parameter out of range.")

class NBinom(object):
    """Negative-binomial model."""
    def __init__(self):
        # init
        self.params = [r'$R_0$', r'$k$', r'$\sigma$', r'$\gamma_{shape}$']
        self.label = [r'$\tilde{R}_0$=', r'$\tilde{k}$=']
        self.params_values = [None,None,None,None]
        self.num_param = 4  # number of parameters
        self.k = None
        self.R0 = None
        self.p0 = None
        self.sigma = None
        self.gamma_shape = None
        
    def set_params(self, params):
        self.set_p0(0.45)
        self.set_param_A(params[0])
        self.set_param_B(params[1])
        self.set_sigma(params[2])
        self.set_gamma_shape(params[3])

    def set_p0(self, p0):
        if p0 < 0 or p0 > 1:
            raise(ParameterError)
        self.p0 = p0
    
    def set_param_A(self, R0):
        if R0 <= 0:
            raise(ParameterError)
        self.params_values[0] = R0
        self.R0 = R0
    
    def set_param_B(self, k):
        if k <= 0:
            raise(ParameterError)
        self.k = k
        self.params_values[1] = k

    def set_sigma(self, sig):
        self.sigma = sig
        self.params_values[2] = sig

    def set_gamma_shape(self, gamma):
        self.gamma_shape = gamma
        self.params_values[3] = gamma

    def set_alpha(self, alph):
        pass

    def __repr__(self):
        return "NegativeBinomial(s={0:.5f},p={1:.5f},p0={2:.5f})".format(self.k, self.R0, self.p0)
    
    def G1(self, x):
        return (1 + (self.R0 / self.k) * (1 - x)) ** (-self.k)
    
    def G0(self, x):
        if np.isclose(self.k, 1, atol=1e-10):
            G0 = self.p0 + (1 - self.p0) * ((1 - (1 - self.R0 * x / (self.R0 + self.k))**(1 -self.k)) / (1 - ( self.k / (self.R0 + self.k)) ** (1 - self.k)))
        else:
            G0 = self.p0 + (1 - self.p0) *(1 - np.log(1 + self.R0 * (1 - x)) / np.log(1 + self.R0))
        return G0
        
    def draw_random(self, size):
        prob_p = self.k / (self.R0 + self.k) 
        drawn = sp.stats.nbinom.rvs(n=self.k, p=prob_p, size=size)
        return drawn

    def small_comp_dist(self, s_max):
        distribution = [self.p0] 
        for s in range(2,s_max):
            frac_1 = (1 - self.p0) / np.math.factorial(s - 1)
            frac_2 = (1 - self.k) / ((self.k / (self.R0 + self.k)) ** (self.k - 1) - 1)
            frac_3 = sp.special.gamma(s * self.k + s - 2)/sp.special.gamma(s * self.k)
            frac_4 = (self.R0 / self.k) ** (s - 1)
            frac_5 = (1 + self.R0 / self.k) ** (-s * self.k - s + 2)
            distribution.append(frac_1 * frac_2 * frac_3 * frac_4 * frac_5)
        return distribution
