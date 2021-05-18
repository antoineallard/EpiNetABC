import numpy as np
try:
    from . import FunctionBookshelf as fbs
except:
    import FunctionBookshelf as fbs


class Undirected:
    def __init__(self, degree_distr):
        if degree_distr == 'NBinom':
            self.degree_distr = fbs.NBinom()
        elif degree_distr == 'Poisson':
            self.degree_distr = fbs.Poisson()
        elif degree_distr == 'PowExpcut':
            self.degree_distr = fbs.PowExpcut()
        elif degree_distr == 'SpecialNBinom':
            self.degree_distr = fbs.SpecialNBinom()
        elif degree_distr == 'SpecialPowExpcut':
            self.degree_distr = fbs.SpecialPowExpcut()
        else:
            raise InvalidDistribution()

    def G_0(self, x, **kwargs):
        return self.degree_distr.func(x, **kwargs)

    def dG_0(self, x, **kwargs):
        return self.degree_distr.dfunc(x, **kwargs)

    def d2G_0(self, x, **kwargs):
        return self.degree_distr.d2func(x, **kwargs)

    def G_1(self, x, **kwargs):
        return self.degree_distr.dfunc(x=x, **kwargs)/self.degree_distr.dfunc(x=1, **kwargs)


class Directed:
    def __init__(self, in_degree_distr, out_degree_distr):
        if in_degree_distr == 'NBinom':
            self.in_degree_distr = fbs.NBinom()
        elif in_degree_distr == 'Poisson':
            self.in_degree_distr = fbs.Poisson()
        elif in_degree_distr == 'PowExpcut':
            self.in_degree_distr = fbs.PowExpcut()

        if out_degree_distr == 'NBinom':
            self.out_degree_distr = fbs.NBinom()
        elif out_degree_distr == 'Poisson':
            self.out_degree_distr = fbs.Poisson()
        elif out_degree_distr == 'PowExpcut':
            self.out_degree_distr = fbs.PowExpcut()
        elif out_degree_distr == 'SpecialNBinom':
            self.out_degree_distr = fbs.SpecialNBinom()

        self.mean_degree = None

    def G_in(self, x, **kwargs):
        return self.in_degree_distr.func(x, **kwargs)

    def dG_in(self, x, **kwargs):
        return self.in_degree_distr.dfunc(x, **kwargs)

    def d2G_in(self, x, **kwargs):
        return self.in_degree_distr.d2func(x, **kwargs)

    def G_out(self, x, **kwargs):
        return self.out_degree_distr.func(x, **kwargs)

    def dG_out(self, x, **kwargs):
        return self.out_degree_distr.dfunc(x, **kwargs)

    def d2G_out(self, x, **kwargs):
        return self.out_degree_distr.d2func(x, **kwargs)

    def PGF(self, x, y, a, **kwargs):
        return self.G_out(x*y, **kwargs)**a * (self.G_in(x, **kwargs) * self.G_out(y, **kwargs))**(1-a)

    def F_in(self, x, a, **kwargs): # Excess inward degree distribution
        self.compute_mean_degree('F_in', **kwargs)
        res = a*x*(self.G_in(x, **kwargs)/self.G_out(x, **kwargs))**(1-a) * (self.dG_out(x, **kwargs)/self.mean_degree)
        res += (1-a) * (self.G_in(x, **kwargs)/self.G_out(x, **kwargs))**a * self.G_in(x, **kwargs)
        return res

    def F_out(self, y, a, **kwargs): # Excess outward degree distribution
        self.compute_mean_degree('F_out', **kwargs)
        res = a*y*self.dG_out(y, **kwargs)/self.mean_degree + (1-a)*self.G_out(y, **kwargs)
        return res

    def compute_mean_degree(self, requested_from=None, **kwargs):
        if requested_from == 'F_in':
            self.mean_degree = self.dG_in(1, **kwargs)
        elif requested_from == 'F_out':
            self.mean_degree = self.dG_out(1, **kwargs)
        else:
            self.mean_degree = self.dG_out(1, **kwargs)
        return self.mean_degree

    def compute_corrected_R0(self, a, **kwargs):
        k1 = self.dG_out(1, **kwargs)
        k2 = self.d2G_out(1, **kwargs)
        R0 = ((a * (1 - a) * k1 ** 2) + (a * k1) + ((1 - a) ** 2 * k1 ** 2) + (a * k2)) / k1
        return R0


class InvalidDistribution(Exception):
    def __init__(self):
        self.message = 'An invalid distribution has been assigned, look for typo-error or proceed to implementation.' \
                       '\n Available distributions are the following:' \
                       '\n Undirected: Poisson, PowExpcut, NBinom and SpecialNBinom' \
                       '\n Directed: in-degree: Poisson, PowExpcut and NBinom' \
                       '\n           out-degree: Poisson, PowExpcut, NBinom and SpecialNBinom '
        super().__init__(self.message)



def undirected_unit_test():
    test_1 = Undirected('NBinom')
    assert test_1.G_0(1, R0=1.5, k=0.1) == 1.0, 'G_0 is not properly normalised'
    test_2 = Undirected('Poisson')
    assert test_2.G_0(1, z=1.5) == 1.0, 'G_0 is not properly normalised'
    print('Undirected test OK')


def directed_unit_test():
    test_1 = Directed('NBinom', 'NBinom')
    test_2 = Directed('NBinom', 'Poisson')
    a_lst, R0_lst, k_lst = np.linspace(0, 1, 101), np.linspace(0.5, 4.5, 101), np.linspace(0.1, 10.1, 101)
    for a, R0, k in zip(a_lst, R0_lst, k_lst):
        assert test_1.G_in(1, R0=R0, k=k) == test_1.G_out(1, R0=R0, k=k) == 1.0, 'G_in or G_out not properly normalised'
        assert test_1.dG_in(1, R0=R0, k=k) == test_1.dG_out(1, R0=R0, k=k) == test_1.compute_mean_degree(R0=R0, k=k), 'Problem with the mean degree'
        assert round(test_1.F_in(1, a, R0=R0, k=k), 6) == round(test_1.F_out(1, a, R0=R0, k=k), 6) == 1.0, 'F_in or F_out not properly normalised'

        assert test_2.G_in(1, R0=R0, k=k) == test_2.G_out(1, z=R0) == 1.0, 'G_in or G_out not properly normalised'
        assert test_2.dG_in(1, R0=R0, k=k) == test_2.dG_out(1, z=R0) == test_2.compute_mean_degree(z=R0), 'Problem with the mean degree'
        assert round(test_2.F_in(1, a, R0=R0, k=k, z=R0), 6) == round(test_2.F_out(1, a, z=R0), 6) == 1.0, 'F_in or F_out not properly normalised'

    test_4 = Directed('Poisson', 'PowExpcut')
    test_3 = Directed('NBinom', 'PowExpcut')
#    R0, k = 1.5, 0.1
#    kappa, tau, alpha = 1.5, 15, 0.0
#    assert round(test_3.G_in(1, R0=R0, k=k), 6) == round(test_3.G_out(1, kappa=kappa, tau=tau, alpha=alpha), 6) == 1.0, 'G_in or G_out not properly normalised'
#   print('F_in, F_out', test_3.F_in(1, a, R0=R0, k=k, kappa=kappa, tau=tau, alpha=alpha), test_3.F_out(1, a,  kappa=kappa, tau=tau, alpha=alpha))
#    print('mean_degree',test_3.dG_in(1, R0=R0, k=k), test_3.dG_out(1, kappa=kappa, tau=tau, alpha=alpha) )
#    assert round(test_3.F_in(1, a, R0=R0, k=k, kappa=kappa, tau=tau, alpha=alpha), 6) == round(test_3.F_out(1, a,  kappa=kappa, tau=tau, alpha=alpha), 6) == 1.0, 'F_in or F_out not properly normalised'
#    assert test_3.dG_in(1, R0=R0, k=k) == test_3.dG_out(1, kappa=kappa, tau=tau, alpha=alpha), 'Problem with the mean degree'

    test_5 = Directed('SpecialNBinom')
    R0, k = 1.25, 1.00
    assert round(test_5.G_in(1, z=R0), 6) == round(test_5.G_out(1, R0=R0, k=k), 6) == 1.0, 'G_in or G_out not properly normalised'
    print('F_in, F_out', test_5.F_in(1, a, R0=R0, k=k, z=R0), test_5.F_out(1, a, R0=R0, k=k))
    print('mean_degree', test_5.dG_in(1, z=R0), test_5.dG_out(1, R0=R0, k=k))
    assert round(test_5.F_in(1, a, R0=R0, k=k, z=R0), 6) == round( test_5.F_out(1, a, R0=R0, k=k), 6) == 1.0, 'F_in or F_out not properly normalised'
    assert test_5.dG_in(1, z=R0) == test_5.dG_out(1, R0=R0, k=k), 'Problem with the mean degree'

    print('Directed test OK')

if __name__ == '__main__':
    undirected_unit_test()
 #   directed_unit_test()
