import numpy as np
from sympy import *
from tqdm import tqdm
from scipy.special import zeta
class Poisson:
    def func(self, x, z, **kwargs):
        return np.exp(z * (x - 1))

    def dfunc(self, x, z, **kwargs):
        return z * np.exp(z * (x - 1))

    def d2func(self, x, z, **kwargs):
        return z * z * np.exp(z * (x - 1))


class NBinom:
    def func(self, x, R0, k, **kwargs):
        return (1 + (R0 / k) * (1 - x)) ** (-k)

    def dfunc(self, x, R0, k, **kwargs):
        return R0 * (1 + (R0 / k) * (1 - x))**(-k-1)

    def d2func(self, x, R0, k, **kwargs):
        return R0 * R0 * (k + 1) * (1 + (R0 / k) * (1 - x))**(-k-2) / k


class PowExpcut:
    def func(self, x, tau, kappa, alpha, **kwargs):
         return alpha+ (1-alpha) * Li(x*np.exp(-1/kappa), n=tau) / Li(np.exp(-1/kappa), n=tau)

    def dfunc(self, x, tau, kappa, alpha, **kwargs):
        res = (1 - alpha) * Li(x*np.exp(-1/tau), n=tau-1) / (Li(np.exp(-1/kappa), n=tau) * x)
        return res

    def d2func(self, x, tau, kappa , alpha, **kwargs):
        res = (1-alpha) * (Li(x*np.exp(-1/kappa), n=tau-2) - Li(x*np.exp(-1/kappa), n=tau)/x**2) / Li(np.exp(-1/kappa), n=tau)
        return res

    def draw_random(self, tau, kappa, size, alpha=None):
        if alpha:
            alpha_bool = np.random.uniform(size=size) < alpha
            alpha_res = [0]*np.sum(alpha_bool)
        else:
            alpha_res = []
        res = []
        non_zero_size = size - len(alpha_res)
        diff_size = non_zero_size
        while len(res) < non_zero_size:
            rand_int = np.ceil(-kappa * np.log(np.ones(diff_size)-np.random.uniform(size=diff_size))).astype(int)
            accept_prob = rand_int**-tau
            sel_vect = np.random.uniform(size=diff_size) < accept_prob
            res += list(rand_int[sel_vect])
            diff_size -= np.sum(sel_vect)
        result = res[:non_zero_size] + list(alpha_res)
        return np.array(result)


def Li(x, n): # nth polylogarithm of x
    if type(x) == np.float64:
        result = np.absolute(polylog(x, n).evalf())
    else:
        result = []
        for i in range(x.shape[0]):
            result.append(np.absolute(polylog(x[i], n).evalf()))
        #result = np.array([np.absolute(polylog(x[i], n).evalf()) for i in range(x.shape[0])], dtype=np.float64)
        result = np.array(result, dtype=np.float64)
    return result

def relaxation_method(func, u_0=None):
    if type(u_0) == float:
        err = 1
        u = func(u_0)
        while err > 1e-9:
            u_i = func(u)
            err = abs(u_i - u)
            u = u_i
    else:
        u_i = np.zeros(len(u_0))
        u = func(u_0)
        while (not np.allclose(u, u_i, rtol=1e-08, atol=1e-10)):
            u_i = func(u)
            u = u_i
    return u
