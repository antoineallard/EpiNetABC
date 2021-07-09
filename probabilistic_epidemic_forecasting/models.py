#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""
Inference of the excess degree distribution.

These classes implement different models for this distribution.

Authors: Jean-Gabriel Young <jean-gabriel.young@uvm.edu>
"""
import numpy as np
import scipy as sp
import scipy.stats
import mpmath as mpm

ParameterError = ValueError("Parameter out of range.")

# ====================== #
# One parameter families #
# ====================== #
class Poisson(object):
    """Poisson distribution of secondary cases."""
    def __init__(self, l, p0=0):
        # Test parameters
        if l < 0:
            raise(ParameterError)
        if p0 < 0 or p0 > 1:
            raise(ParameterError)
        # init
        self.num_param = 1  # number of parameters
        self.l = l
        self.p0 = p0
        self.z = self._get_z(p0)
        
    def __repr__(self):
        return "Poisson(lambda={0:.5f},p0={1:.5f})".format(self.l, self.p0)

    def r(self, k):
        return sp.stats.poisson.pmf(k, self.l)

    def G1(self, x):
        return np.exp(self.l * (x - 1))
    
    def G0(self, x):
        return self.z * (self.G1(x) - 1) / self.l + 1
    
    def _get_z(self, p0):
        """Get the mean of G0 corresponding to a particular choice of p0"""
        return self.l * (1 - p0) / (1 - np.exp(-self.l))

    def log_prior(self, mean=1):
        # Exponential prior with fixed mean (defaults to one).
        return -self.l / mean - np.log(mean)


class Exponential(object):
    """Exponential distribution of secondary cases."""
    def __init__(self, kappa, p0=0):
        # Test parameters
        if kappa <= 0:
            print('kappa=',kappa)
            raise(ParameterError)
        if p0 < 0 or p0 > 1:
            print('po=',p0)
            raise(ParameterError)
        # init
        self.num_param = 1  # number of parameters
        self.kappa = kappa
        self.p0 = p0
        self.A = np.exp(-1 / kappa)
        self.B = 1 - self.A
        self.C = np.exp(1 / kappa)
        self.z = self._get_z(p0)

    def __repr__(self):
        return "Exponential(kappa={0:.5f},p0={1:.5f})".format(self.kappa, self.p0)

    def r(self, k):
        return self.B * np.exp(-k/self.kappa)

    def G1(self, x):
        return self.B / (1 - x * self.A)

    def G0(self, x):
        return self.z * self.B / self.A * np.log(self.B / (1 - x * self.A)) + 1

    def _get_z(self, p0):
        """Get the mean of G0 corresponding to a particular choice of p0"""
        return (p0 - 1) * self.A / self.B / np.log(self.B)

    def log_prior(self, mean=1):
        # Exponential prior with fixed mean (defaults to one).
        return np.log(np.abs(self.C / ((1 - self.C) ** 2 * self.kappa ** 2)))  + 1 / (mean * (1 - self.C))  - np.log(mean)


class ShiftedPowerLaw(object):
    """Power-law distribution of secondary cases starting at 0 cases."""
    def __init__(self, tau, p0=0):
        # Test parameters
        if tau <= 2:
            raise(ParameterError)
        if p0 < 0 or p0 > 1:
            raise(ParameterError)
        # init
        self.num_param = 1  # number of parameters
        self.tau = tau
        self.p0 = p0
        self.z = self._get_z(p0)
        self.polylog_tau = np.frompyfunc(lambda z: mpm.fp.polylog(tau, z), 1, 1)
        self.polylog_tau_p1 = np.frompyfunc(lambda z: mpm.fp.polylog(tau + 1, z), 1, 1)
        
    def __repr__(self):
        return "ShiftedPowerLaw(tau={0:.5f},p0={1:.5f})".format(self.tau, self.p0)

    def r(self, k):
        return (k + 1) ** (-self.tau) / float(mpm.zeta(self.tau))

    def G1(self, x):
        return self.polylog_tau(x) / (float(mpm.zeta(self.tau)) * x)

    def G0(self, x):
        return self.z * (self.polylog_tau_p1(x)  - mpm.zeta(self.tau + 1)) / (float(mpm.zeta(self.tau))) + 1
    
    def _get_z(self, p0):
        """Get the mean of G0 corresponding to a particular choice of p0"""
        return (1 - p0) * float(mpm.zeta(self.tau)) / float(mpm.zeta(self.tau + 1))

    def log_prior(self, mean=1):
        # Exponential prior on the mean. Must be transformed with a Jacobian.
        zeta_tau = float(mpm.zeta(self.tau))
        zeta_tau_m_1 = float(mpm.zeta(self.tau - 1))
        zeta_tau_p = float(mpm.zeta(self.tau, 1, 1))
        zeta_tau_m_1_p = float(mpm.zeta(self.tau - 1, 1, 1))
        return (1 - zeta_tau_m_1 / zeta_tau) / mean - np.log(mean) +\
            np.log(np.abs(zeta_tau_m_1_p / zeta_tau - zeta_tau_m_1 * zeta_tau_p / (zeta_tau ** 2))) 


# ====================== #
# Two parameter families #
# ====================== #
class Binomial(object):
    """Binomial distribution of secondary cases."""
    def __init__(self, n, p, p0=0):
        # Test parameters
        if n <= 0:
            raise(ParameterError)
        if p < 0 or p > 1:
            raise(ParameterError)
        if p0 < 0 or p0 > 1:
            raise(ParameterError)
        # init
        self.num_param = 2  # number of parameters
        self.n = n
        self.p = p
        self.p0 = p0
        self.z = self._get_z(p0)
        # expose correct generating functions
        if p == 0:
            self.G0 = self._G0_p_is_0
            self.G1 = self._G1_p_is_0
        else:
            self.G0 = self._G0
            self.G1 = self._G1

    def __repr__(self):
        return "Binomial(n={0},p={1:.5f},p0={2:.5f})".format(self.n, self.p, self.p0)
        
    def r(self, k):
        return sp.stats.binom.pmf(k, self.n, self.p)
    
    def _G1(self, x):
        return (1 - self.p  + x * self.p) ** self.n
    
    def _G0(self, x):
        return 1 + self.z * ((1 - self.p  + x * self.p) ** (self.n + 1) - 1) / (self.p * (self.n + 1))
    
    def _G1_p_is_0(self, x):
        return 1
    
    def _G0_p_is_0(self, x):
        return self.z * (x - 1) + 1

    def _get_z(self, p0):
        """Get the mean of G0 corresponding to a particular choice of p0"""
        if self.p == 0:
            return 1 - p0
        else:
            return (1 - p0) * (self.n + 1) * self.p / (1 - (1 - self.p) ** (self.n + 1))


class ShiftedPowerLawCutoff(object):
    """Shifted power-law distribution of secondary cases with an exponential cutoff."""
    def __init__(self, tau, kappa, p0=0):
        # Test parameters
        if kappa <= 0:
            raise(ParameterError)
        if p0 < 0 or p0 > 1:
            raise(ParameterError)
        # init
        self.num_param = 2  # number of parameters
        self.tau = tau
        self.kappa = kappa
        self.p0 = p0
        self.C = float(mpm.fp.polylog(tau, np.exp(-1 / kappa)))
        self.z = self._get_z(p0)
        self.polylog_tau = np.frompyfunc(lambda z: mpm.fp.polylog(tau, z), 1, 1)
        self.polylog_tau_p1 = np.frompyfunc(lambda z: mpm.fp.polylog(tau + 1, z), 1, 1)

    def __repr__(self):
        return "ShiftedPowerLawCutoff(tau={0:.5f},kappa={1:.5f},p0={2:.5f})".format(self.tau, self.kappa, self.p0)
    
    def r(self, k):
        return (k + 1) ** (-self.tau) * np.exp(-(k + 1) / self.kappa) / self.C
    
    def G1(self, x):
        return self.polylog_tau(x * np.exp(-1 / self.kappa)) / (self.C * x)
    
    def G0(self, x):
        return self.z / self.C *\
            (self.polylog_tau_p1(x * np.exp(-1 / self.kappa)) -
             float(mpm.fp.polylog(self.tau + 1, np.exp(-1 / self.kappa)))) + 1

    def _get_z(self, p0):
        """Get the mean of G0 corresponding to a particular choice of p0"""
        return (1 - p0) * self.C / (float(mpm.fp.polylog(self.tau + 1, np.exp(-1 / self.kappa))))


class NegativeBinomial(object):
    """Negative-binomial model."""
    def __init__(self, s, p, p0=0):
        # Test parameters
        if s <= 0:
            raise(ParameterError)
        if p <= 0 or p >= 1:
            raise(ParameterError)
        if p0 < 0 or p0 > 1:
            raise(ParameterError)
        # init
        self.num_param = 2  # number of parameters
        self.s = s
        self.p = p
        self.p0 = p0
        self.z = self._get_z(p0)
        # expose correct generating functions
        if np.isclose(s, 1, atol=1e-8):
            self.G0 = self._G0_s_is_0
        else:
            self.G0 = self._G0

    def __repr__(self):
        return "NegativeBinomial(s={0:.5f},p={1:.5f},p0={2:.5f})".format(self.s, self.p, self.p0)
    
    def r(self, k):
        return sp.stats.nbinom.pmf(k, self.s, 1 - self.p)
    
    def G1(self, x):
        #return ((1 - self.p) / (1 - x * self.p)) ** self.s
        return (1 + (self.s / self.p) * (1 - x)) ** (-self.p)
    
    def _G0(self, x):
        #return self.z * ((1 - self.p) ** self.s) / ((1 - self.s) * self.p) *\
            #((1 - self.p) ** (1 - self.s) - (1 - self.p * x) ** (1 - self.s)) + 1
        return self.p0 + (1 - self.p0) * ((1 - (1 - self.s * x / (self.s + self.p))**(1 -self.p)) / (1 - ( self.p / (self.s + self.p)) ** (1 - self.p)))

    def _G0_s_is_0(self, x):
        #return self.z * (1 - self.p) / self.p * np.log((1 - self.p) / (1 - self.p * x)) + 1
        return self.p0 + (1 - self.p0) *(1 - np.log(1 + self.s * (1 - x)) / np.log(1 + self.s))

    def _get_z(self, p0):
        """Get the mean of G0 corresponding to a particular choice of p0"""
        if np.isclose(self.s, 1, atol=1e-8):
            return (1 - p0) * self.p / ((self.p - 1) * np.log(1 - self.p))
        else:
            return (1 - p0) * self.p * (1 - self.s) / ((1 - self.p) ** self.s - 1 + self.p)


# =============================== #
# Semi and nonparametric families #
# =============================== #
class NonparametricModel(object):
    """Nonparametric distribution of secondary cases."""
    def __init__(self, r, p0=0):
        # Test parameters
        if not np.isclose(np.sum(r), 1):
            raise(ParameterError)
        if not np.alltrue(r >= 0):
            raise(ParameterError)
        if not np.alltrue(r <= 1):
            raise(ParameterError)
        if p0 < 0 or p0 > 1:
            raise(ParameterError)
        # init
        self._r = r
        self.p0 = p0
        self.d = np.array(range(len(r)))
        self.ones = np.ones(len(r))
        self.z = (1 - p0) / np.sum(r / (self.d + 1))
        self.num_param = len(r) - 1

    def __repr__(self):
        return "NonparametricModel(r=[" + ",".join([str(r) for r in self._r]) +"],p0={0:.5f})".format(self.p0)

    def r(self, k):
        if k > len(self._r) or k < 0:
            return 0
        return self._r[k]

    def G1(self, x):
        try:
            iter(x)
        except TypeError:
            return (np.power(x * self.ones, self.d) * self._r).sum()
        else:
            return (np.power(np.einsum('x,k->xk', x, self.ones), self.d) * self._r).sum(axis=1)

    def G0(self, x):
        try:
            iter(x)
        except TypeError:
            return self.p0 + self.z * (np.power(x * self.ones, self.d + 1) * self._r / (self.d + 1)).sum()
        else:
            return self.p0 + self.z * (np.power(np.einsum('x,k->xk', x, self.ones), self.d + 1) * self._r / (self.d + 1)).sum(axis=1)

    def _get_z(self, p0):
        """Get the mean of G0 corresponding to a particular choice of p0"""
        return self.z


class SemiparametricPowerLaw(object):
    """Semiparametric power-law distribution of secondary cases.

    The first few degree classes are non-parametric but the tail is power-law.
    """
    def __init__(self, tau, r, p0=0):
        # Test parameters
        if np.sum(r) > 1:
            raise(ParameterError)
        if not np.alltrue(r >= 0):
            raise(ParameterError)
        if not np.alltrue(r <= 1):
            raise(ParameterError)
        if tau <= 2:
            raise(ParameterError)
        if p0 < 0 or p0 > 1:
            raise(ParameterError)
        # init
        if len(r) == 0:
            self = ShiftedPowerLaw(tau, p0)
        else:   
            self.num_param = 1 + len(r)  # number of parameters
            self.tau = tau
            self.p0 = p0
            self.d = len(r)
            self._r = r
            self.polylog_tau = np.frompyfunc(lambda z: mpm.fp.polylog(tau, z), 1, 1)
            self.polylog_tau_p1 = np.frompyfunc(lambda z: mpm.fp.polylog(tau + 1, z), 1, 1)
            self.Hdtau = np.sum([k ** (-tau) for k in range(1, self.d + 1)])  # harmonic numbers
            self.Hdtaup1 = np.sum([k ** (-tau - 1) for k in range(1, self.d + 1)])  # harmonic numbers
            self.C = (1 - np.sum(r)) / (mpm.zeta(self.tau) - self.Hdtau)
            self.k = np.array(range(self.d)).astype(float)
            self.ones = np.ones(self.d)
            self.z = self._get_z(p0)
        
    def __repr__(self):
        return "SemiparametricPowerLaw(tau={0:.5f},".format(self.tau) +\
         "r=[" + ",".join([str(r) for r in self._r]) + "]," +\
         "p0={0:.5f})".format(self.p0)

    def r(self, k):
        if k >= self.d:
            return self.C * (k + 1) ** (-tau)
        else:
            return self._r[k]

    def G1(self, x):
        try:
            iter(x)
        except TypeError:
            return self.C * self.polylog_tau(x) / x +\
                np.sum(np.power(x * self.ones, self.k) * (self._r - self.C * (self.k + 1) ** (-self.tau)))
        else:
            return self.C * self.polylog_tau(x) / x +\
                (np.power(np.einsum('x,k->xk', x, self.ones), self.k) * (self._r - self.C * (self.k + 1) ** (-self.tau))).sum(axis=1)

    def G0(self, x):
        try:
            iter(x)
        except TypeError:
            return 1 +\
                self.z * self.C * (self.polylog_tau_p1(x)  - mpm.zeta(self.tau + 1)) +\
                self.z * ((np.power(x, self.k + 1) - 1) * (self._r - self.C * (self.k + 1) ** (-self.tau)) / (self.k + 1)).sum()

        else:
            return 1 +\
                self.z * self.C * (self.polylog_tau_p1(x)  - mpm.zeta(self.tau + 1)) +\
                self.z * ((np.power(np.einsum('x,k->xk', x, self.ones), self.k + 1) - 1) * (self._r - self.C * (self.k + 1) ** (-self.tau)) / (self.k + 1)).sum(axis=1)

    def _get_z(self, p0):
        """Get the mean of G0 corresponding to a particular choice of p0"""
        return (1 - p0) / (np.sum(self._r / (self.k + 1)) + self.C * (float(mpm.zeta(self.tau + 1)) - self.Hdtaup1))
