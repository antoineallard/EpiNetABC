import numpy as np
import scipy as sp
import scipy.special
import mpmath as mpm
import matplotlib.pyplot as plt

from .Tools import FunctionBookshelf as fbs

ParameterError = ValueError("Parameter out of range.")

class SpecialNBinom(object):
    """Special Negative-binomial model."""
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
        self.set_param_A(params[0])
        self.set_param_B(params[1])
        if len(params) > 2:
            self.set_sigma(params[2])
            self.set_gamma_shape(params[3])
        self.set_p0()

    def set_p0(self):
        if np.isclose(self.k, 1, atol=1e-8):
            self.p0 = 1 - np.log(1 + self.R0)
        else:
            self.p0 = 1 - (self.k * ((self.k / (self.k + self.R0)) ** (self.k - 1) - 1) / (1 - self.k))
        if self.p0 < 0:
            self.p0 = 0
    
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

    def set_param_C(self, alph):
        pass

    def __repr__(self):
        return "SpecialNegativeBinomial(k={0:.5f}, R0={1:.5f},p0={2:.5f})".format(self.k, self.R0, self.p0)
    
    def G1(self, x):
        return (1 + (self.R0 / self.k) * (1 - x)) ** (-self.k)
    
    def G0(self, x):
        if np.isclose(self.k, 1, atol=1e-10):
            G0 = self.p0 + (1 - self.p0) *(1 - np.log(1 + self.R0 * (1 - x)) / np.log(1 + self.R0))
        else:
            G0 = self.p0 + (1 - self.p0) * ((1 - (1 - self.R0 * x / (self.R0 + self.k))**(1 -self.k)) / (1 - ( self.k / (self.R0 + self.k)) ** (1 - self.k)))
        return G0
        
    def draw_random(self, size):
        '''
        Draws time of infection for next wave of size wave_size from self.distribution
        '''
        prob_p = self.k / (self.R0 + self.k) 
        drawn = sp.stats.nbinom.rvs(n=self.k, p=prob_p, size=size)
        return drawn

    def small_comp_dist(self, s_max):
        '''
        Computes analytically the small components distribution
        '''
        distribution = [self.p0] 
        for s in range(2,s_max):
            frac_1 = (1 - self.p0) / np.math.factorial(s - 1)
            frac_2 = (1 - self.k) / ((self.k / (self.R0 + self.k)) ** (self.k - 1) - 1)
            frac_3 = sp.special.gamma(s * self.k + s - 2)/sp.special.gamma(s * self.k)
            frac_4 = (self.R0 / self.k) ** (s - 1)
            frac_5 = (1 + self.R0 / self.k) ** (-s * self.k - s + 2)
            distribution.append(frac_1 * frac_2 * frac_3 * frac_4 * frac_5)
        return distribution

    def calculate_final_size(self):
        '''
        Computes final size projection with standard network models
        '''
        u = fbs.relaxation_method(self.G1, 0.634)
        R_infinity = 1 - self.G0(u)
        return R_infinity

#===================================================================//=============================================================================#


class SpecialPowExpcut(object):
    """Special PowExpcut model."""
    def __init__(self):

        self.params = [r'$\kappa$', r'$\tau$', r'$\sigma$', r'$\gamma_{shape}$']
        self.label = [r'$\tilde{\kappa}$=', r'$\tilde{\tau}$=']
        self.params_values = [None,None,None,None]
        self.num_param = 4  # number of parameters
        self.k = None
        self.R0 = None
        self.p0 = None
        self.sigma = None
        self.gamma_shape = None
        
    def set_params(self, params):
        self.set_param_A(params[0])
        self.set_param_B(params[1])
        if len(params) > 2:
            self.set_sigma(params[2])
            self.set_gamma_shape(params[3])
        self.set_p0()

    def set_p0(self):
        if np.isclose(self.k, 1, atol=1e-8):
            self.p0 = 1 - np.log(1 + self.R0)
        else:
            self.p0 = 1 - (self.k * ((self.k / (self.k + self.R0)) ** (self.k - 1) - 1) / (1 - self.k))
        if self.p0 < 0:
            self.p0 = 0
    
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

    def set_param_C(self, alph):
        pass

    def __repr__(self):
        return "SpecialNegativeBinomial(k={0:.5f}, R0={1:.5f},p0={2:.5f})".format(self.k, self.R0, self.p0)
    
    def G1(self, x):
        return (1 + (self.R0 / self.k) * (1 - x)) ** (-self.k)
    
    def G0(self, x):
        if np.isclose(self.k, 1, atol=1e-10):
            G0 = self.p0 + (1 - self.p0) *(1 - np.log(1 + self.R0 * (1 - x)) / np.log(1 + self.R0))
        else:
            G0 = self.p0 + (1 - self.p0) * ((1 - (1 - self.R0 * x / (self.R0 + self.k))**(1 -self.k)) / (1 - ( self.k / (self.R0 + self.k)) ** (1 - self.k)))
        return G0
        
    def draw_random(self, size):
        '''
        Draws time of infection for next wave of size wave_size from self.distribution
        '''
        prob_p = self.k / (self.R0 + self.k) 
        drawn = sp.stats.nbinom.rvs(n=self.k, p=prob_p, size=size)
        return drawn

    def small_comp_dist(self, s_max):
        '''
        Computes analytically the small components distribution
        '''
        distribution = [self.p0] 
        for s in range(2,s_max):
            frac_1 = (1 - self.p0) / np.math.factorial(s - 1)
            frac_2 = (1 - self.k) / ((self.k / (self.R0 + self.k)) ** (self.k - 1) - 1)
            frac_3 = sp.special.gamma(s * self.k + s - 2)/sp.special.gamma(s * self.k)
            frac_4 = (self.R0 / self.k) ** (s - 1)
            frac_5 = (1 + self.R0 / self.k) ** (-s * self.k - s + 2)
            distribution.append(frac_1 * frac_2 * frac_3 * frac_4 * frac_5)
        return distribution

    def calculate_final_size(self):
        '''
        Computes final size projection with standard network models
        '''
        u = fbs.relaxation_method(self.G1, 0.634)
        R_infinity = 1 - self.G0(u)
        return R_infinity

'''
For futur distributions

def compute_undirected_distribution(s_max, degree_distr, **epidedmic_parameters):
    #Compute small composants size distributions with FFT method
    #Params: s_max: maximum comp size evaluated (int), degree_distr: Type of degree distribution(str)(Poisson, PowExpcut, NBinom or SpecialNBinom), 
    #        epidedmic_parameters: Parameters associated to the type of degree distribution 
    #Returns: Array containing distribution of probabilities of sizes of small-sized comp
    network = ntk.Undirected(degree_distr)
    z = np.exp(2j * np.pi * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(z, network.G_1(x=_H_1, **epidedmic_parameters))
    H_1 = fb.relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, network.G_0(x=H_1, **epidedmic_parameters))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_0_z)))
'''
