import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class ProjectionCorrelation:

    def __init__(self, Gin_type, Gout_type):
        self.Gin_distr_type = Gin_type
        self.Gout_distr_type = Gout_type

        self.mean_degree = None

    def Gin(self, x, R0=None, k=None):
        if self.Gin_distr_type == 'Poisson':
            f = Poisson_distr(x, R0)
        else:
            raise Exception('Le type spéficié nest pas disponible')
        return f

    def Gout(self, x, z=None, R0=None, k=None):
        if self.Gout_distr_type == 'Poisson':
            f = Poisson_distr(x, z)
        elif self.Gout_distr_type == 'Nbinom':
            f = Nbinom_distr(x, R0, k)
        else:
            raise Exception('Le type spéficié nest pas disponible')
        return f

    def Gin_prime(self, x, z=None, R0=None, k=None):
        if self.Gin_distr_type == 'Poisson':
            f = Poisson_distr_prime(x, z)
        elif self.Gin_distr_type == 'Nbinom':
            f = Nbinom_distr_prime(x, R0, k)
        else:
            raise Exception('Le type spéficié nest pas disponible')
        return f

    def Gout_prime(self, x, z=None, R0=None, k=None):
        if self.Gout_distr_type == 'Poisson':
            f = Poisson_distr_prime(x, z)
        elif self.Gout_distr_type == 'Nbinom':
            f = Nbinom_distr_prime(x, R0, k)
        else:
            raise Exception('Le type spéficié nest pas disponible')
        return f

    def Gout_prime_prime(self, x, z=None, R0=None, k=None):
        if self.Gout_distr_type == 'Poisson':
            f = Poisson_distr_prime(x, z)
        elif self.Gout_distr_type == 'Nbinom':
            f = Nbinom_distr_prime(x, R0, k)
        else:
            raise Exception('Le type spéficié nest pas disponible')
        return f

    def PGF(self, x, y, R0, a, z=None, k=None):
        f = self.Gout(x=x * y, R0=R0, z=z, k=k) ** a * (self.Gin(x=x, R0=R0, k=k) * self.Gout(x=y, R0=R0, k=k, z=z)) ** (1 - a)
        return f

    def compute_mean_degree(self, R0, a, k=None):
        h = 10 ** (-6)
        x, y = 1, 1
        self.mean_degree = (self.PGF(x + h / 2, y, R0=R0, a=a, k=k) - self.PGF(x - h / 2, y, R0=R0, a=a, k=k)) / h

    def solve_uin_equation(self, R0, a, z=None, k=None):

        def uin_eq(uin, _a=a):
            uin = _a * (self.Gin(x=uin, R0=R0, k=k) / self.Gout(x=uin, R0=R0, k=k, z=z))**(1-_a) * \
                  (1/self.mean_degree) * self.Gin_prime(x=uin, R0=R0, k=k) + (1-_a) *\
                  (self.Gout(x=uin, R0=R0, k=k, z=z) / self.Gin(uin, R0, k))**_a * self.Gin(uin, R0, k)
            return uin
        res_uin = relaxation_method(uin_eq, u_0=np.random.uniform(0, 1))
        return res_uin

    def compute_final_size(self, R0=None, a=None, z=None, k=None):
        self.compute_mean_degree(R0, a=a, k=k)
        uin = self.solve_uin_equation(R0=R0, a=a, k=k, z=z)
        final_size = 1 - self.Gout(x=uin, R0=R0, k=k, z=z)**a * self.Gin(uin, R0, k)**(1-a)

        return final_size

    def get_adjusted_R0(self, a, z=None, k=None, R0=None):
        k1 = self.Gout_prime(x=1, z=z, R0=R0, k=k)
        k2 = self.Gout_prime_prime(x=1, z=z, R0=R0, k=k)
        return ((a * (1 - a) * k1 ** 2) + (a * k1) + ((1 - a) ** 2 * k1 ** 2) + (a * k2)) / k1


def numerical_derivative_method(func, x, y=None):
    h = 10 ** (-9)
    if y is not None:
        derivative = (func(x, y + h / 2) - func(x, y - h/2)) / h
    else:
        derivative = (func(x + h / 2) - func(x - h / 2)) / h
    return derivative


def relaxation_method(func, u_0):
    err = 1
    u = func(u_0)
    while err > 1e-9:
        u_i = func(u)
        err = abs(u_i - u)
        u = u_i
    return u


def Poisson_distr(x, z):
    f = np.exp(z * (x - 1))
    return f


def Poisson_distr_prime(x, z):
    f = z * np.exp(z * (x - 1))
    return f


def Poisson_distr_prime_prime(x, z):
    f = z * z * np.exp(z * (x - 1))
    return f


def Nbinom_distr(x, R0, k):
    h = (1 + R0 * (1 - x) / k) ** -k
    return h


def Nbinom_distr_prime(x, R0, k):
    h = R0 * (1 + R0 * (1 - x) / k) ** -(k + 1)
    return h


def Nbinom_distr_prime_prime(x, R0, k):
    h = R0 * R0 * (k + 1) * (1 + (R0 / k) * (1 - x))**(-k-2) / k
    return h


if __name__ == "__main__":
    def figure_antoines_paper():
        # Generate figure like in Antoine's paper, The role of directionality, heterogeneity
        # and correlations in epidemic risk and spread
        zs = np.linspace(0, 3, 15)

        exp1 = ProjectionCorrelation(Gin_type='Poisson', Gout_type='Nbinom')
        exp1_label = 'Poiss-Nbin: a=0, k=0.1'
        exp1_R0_values = [exp1.get_adjusted_R0(a=0, R0=z, k=0.1) for z in zs]
        exp1_res = []
        for z in zs:
            exp1_res.append(exp1.compute_final_size(R0=z, z=z, a=0, k=0.1))

        exp2 = ProjectionCorrelation(Gin_type='Poisson', Gout_type='Nbinom')
        exp2_label = 'Poiss-Nbin: a=0.5, k=0.1'
        exp2_R0_values = [exp2.get_adjusted_R0(a=0.5, R0=z, k=0.1) for z in zs]
        exp2_res = []
        for z in zs:
            exp2_res.append(exp2.compute_final_size(R0=z, a=0.5, k=0.1, z=z))

        exp3 = ProjectionCorrelation(Gin_type='Poisson', Gout_type='Nbinom')
        exp3_label = 'Poiss-Nbin: a=1, k=0.1'
        exp3_R0_values = [exp3.get_adjusted_R0(a=1, R0=z, k=0.1) for z in zs]
        exp3_res = []
        for z in zs:
            exp3_res.append(exp3.compute_final_size(R0=z, a=1, k=0.1))

        exp4 = ProjectionCorrelation(Gin_type='Poisson', Gout_type='Poisson')
        exp4_label = 'Poiss-Poiss: a=0'
        exp4_R0_values = [exp4.get_adjusted_R0(a=0, z=z) for z in zs]
        exp4_res = []
        for z in zs:
            exp4_res.append(exp4.compute_final_size(z=z, a=0))

        exp5 = ProjectionCorrelation(Gin_type='Poisson', Gout_type='Poisson')
        exp5_label = 'Poiss-Poiss: a=0.5'
        exp5_R0_values = [exp5.get_adjusted_R0(a=0.5, z=z) for z in zs]
        exp5_res = []
        for z in zs:
            exp5_res.append(exp5.compute_final_size(z=z, a=0.5))

        exp6 = ProjectionCorrelation(Gin_type='Poisson', Gout_type='Poisson')
        exp6_res = []
        exp6_label = 'Poiss-Poiss: a=1'
        exp6_R0_values = [exp6.get_adjusted_R0(a=1, z=z) for z in zs]
        for z in zs:
            exp6_res.append(exp6.compute_final_size(z=z, a=1))

        plt.figure()
        plt.scatter(exp1_R0_values, exp1_res, marker='s', color='blue', label=exp1_label)
        plt.scatter(exp2_R0_values, exp2_res, marker='s', color='orange', label=exp2_label)
        plt.scatter(exp3_R0_values, exp3_res, marker='s', color='green', label=exp3_label)
        plt.scatter(exp4_R0_values, exp4_res, marker='o', color='yellowgreen', label=exp4_label)
        plt.scatter(exp5_R0_values, exp5_res, marker='o', color='deepskyblue', label=exp5_label)
        plt.scatter(exp6_R0_values, exp6_res, marker='o', color='firebrick', label=exp6_label)
        plt.ylabel('Final size')
        plt.xlabel('R0')
        plt.legend()
        plt.savefig('correlation_figure_antoine.png')
        plt.show()
    figure_antoines_paper()
    #exp_test = ProjectionCorrelation(Gin_type=)
