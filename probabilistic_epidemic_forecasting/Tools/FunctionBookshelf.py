import numpy as np
import mpmath as mpm
from mpmath import polylog
from scipy.special import zeta, gamma, factorial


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


class SpecialNBinom:
    def p0(self, R0, k):
        if k == 1:
            p0 = 1 - np.log(1 + R0)
        else:
            p0 = 1 - (k * ((k / (k + R0)) ** (k - 1) - 1) / (1 - k))
        if p0 < 0:
            p0 = 0
        return p0

    def func(self, x, R0, k, **kwargs):
        _p0 = self.p0(R0, k)
        if k == 1:
            val = _p0 + (1 - _p0) * (1 - (np.log(1 + R0 * (1 - x))) / np.log(1 + R0))

        else:
            val = _p0 + (1 - _p0) * ((1 - (1 - R0 * x / (R0 + k))**(1 - k)) / (1 - (k / (R0 + k)) ** (1 - k)))
        return val

    def dfunc(self, x, R0, k, **kwargs):
        _p0 = self.p0(R0, k)
        if k == 1:
            val =  (1 - _p0) * R0/((1 + R0 - R0 * x) * np.log(1 + R0))
        else:
            val = (1 - _p0) * ((1 - k) * R0 * (1 - (R0 * x)/(k + R0))**(-k))/((k + R0) * (1 - (k / (R0 + k)) ** (1 - k)))
        return val

    def d2func(self, x, R0, k, **kwargs):
        _p0 = self.p0(R0, k)
        if k == 1:
            val =  (1 - _p0) * R0**2 / ((( 1 + R0) - R0 * x )**2 * np.log(1+R0))
        else:
            val = (1 - _p0) * ((1 - k) * k * R0**2 * (1 - (R0 * x)/(k + R0))**(-1 - k))/((k + R0)**2 * (1 - (k/(k + R0))**(1 - k)))
        return val


class SpecialPowExpcut:
    def p0(self, tau, kappa):
        p0 = 1 - (Li2(np.exp(-1/kappa), tau - 1) - Li2(np.exp(-1/kappa), tau)) * Li2(np.exp(-1/kappa), tau+1) / Li2(np.exp(-1/kappa), tau)**2
        if p0 < 0:
            p0 = 0
        if p0 > 1:
            p0 = 1
        return p0

    def func(self, x, tau, kappa, alpha, **kwargs):
        # tau = tau + 1
        _p0 = self.p0(tau, kappa)
        return _p0 + (1-_p0) * Li2(x*np.exp(-1/kappa), tau+1) / Li2(np.exp(-1/kappa), tau+1)

    def dfunc(self, x, tau, kappa, **kwargs):
        # tau = tau + 1
        _p0 = self.p0(tau, kappa)
        res = (1 - _p0) * Li2(x*np.exp(-1/kappa), tau) / (Li2(np.exp(-1/kappa), tau+1) * x)
        return res

    def d2func(self, x, tau, kappa, **kwargs):
        # tau = tau + 1
        _p0 = self.p0(tau, kappa)
        res = (1 - _p0) * (Li2(x*np.exp(-1/kappa), tau-1) - Li2(x*np.exp(-1/kappa), tau)) / (Li2(np.exp(-1/kappa), tau+1) * x**2)
        return res


class PowExpcut:
    def func(self, x, tau, kappa, alpha, **kwargs):
         return alpha + (1-alpha) * Li(x*np.exp(-1/kappa), n=tau) / Li(np.exp(-1/kappa), n=tau)

    def dfunc(self, x, tau, kappa, alpha, **kwargs):
        res = (1 - alpha) * Li(x*np.exp(-1/kappa), n=tau-1) / (Li(np.exp(-1/kappa), n=tau) * x)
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
        # print(np.array(result) - 1)
        return np.array(result) - 1
        # return np.array(result)

Li2 = np.frompyfunc(lambda z, t: mpm.fp.polylog(t, z), 2, 1)

def Li(x, n): # nth polylogarithm of x
    if type(x) == np.float64:
        result = complex(str(polylog(n, x)).replace(' ', ''))
    else:
        if np.amax(np.abs(np.log(x))) > 5 or np.isclose(a=n, b=round(n), atol=0.0001):
            result = [complex(str(polylog(n, x_i)).replace(' ', '')) for x_i in x]
        else:
            result = [polylog_ext(order=n, z=x_i) for x_i in x]
    return np.array(result)

def polylog_ext(order, z):
    p = order
    omega = np.complex(np.log(np.abs(z)), np.angle(z))
    k_i = np.arange(100)
    result_i = (zeta(p - k_i) * omega** k_i) / factorial(k_i)
    sum = np.sum(result_i)
    Li_p_z = sum + gamma(1-p) * (-omega)**(p-1)
    return Li_p_z

vpolylog_ext = np.vectorize(polylog_ext)

def relaxation_method(func, u_0=None):
    if type(u_0) == float:
        err = 1
        u = func(u_0)
        while err > 1e-14:
            u_i = func(u)
            u = u_i
            err = np.abs(u - u_i)
    else:
        u_i = .141592 * np.ones(u_0.shape)
        u = func(u_0)
        while (not np.allclose(u.astype(complex), u_i.astype(complex), rtol=1e-08, atol=1e-10)):
            u = u_i
            u_i = func(u)
    return u

if __name__ == '__main__':
    print('\n')
    test = SpecialNBinom()
    print(test.d2func(1.0, 1.5, 0.99), test.d2func(1.0, 1.5, 1.00))
    print(test.dfunc(1.0, 1.5, 0.99), test.dfunc(1.0, 1.5, 1.00))
    print(test.func(1.0, 1.5, 0.99), test.func(1.0, 1.5, 1.00))

    test2 = NBinom()
    print(test2.d2func(1.0, 1.5, 0.99), test2.d2func(1.0, 1.5, 1.00))
    print(test2.dfunc(1.0, 1.5, 0.99), test2.dfunc(1.0, 1.5, 1.00))
    print(test2.func(1.0, 1.5, 0.99), test2.func(1.0, 1.5, 1.00))
