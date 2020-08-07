import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


def relaxation_method(func, u_0):
    err = 1
    u = func(u_0)
    while err > 1e-9:
        u_i = func(u)
        err = abs(u_i - u)
        u = u_i
    return u


def Poisson(x, z):
    return np.exp(z * (x - 1))


def dPoisson(x, z):
    return z * np.exp(z * (x - 1))


def d2Poisson(x, z):
    return z * z * np.exp(z * (x - 1))


def NBinom(x, R0, k):
    return (1 + (R0 / k) * (1 - x)) ** (-k)


def dNBinom(x, R0, k):
    return R0 * (1 + (R0 / k) * (1 - x))**(-k-1)


def d2NBinom(x, R0, k):
    return R0 * R0 * (k + 1) * (1 + (R0 / k) * (1 - x))**(-k-2) / k


def PGF_function(x, y, G_in, G_out, a):
    PGF = G_out(x*y)**a * (G_in(x) * G_out(y))**(1-a)
    return PGF


def compute_mean_degree(PGF_func):
    h = 10 ** (-9)
    x, y = 1, 1
    mean_degree = (PGF_func(x + h / 2, y) - PGF_func(x - h / 2, y)) / h
    return mean_degree


def compute_u_in(a, mean_degree, G_in, G_out, dG_out):
    def u_in_func(u, _a=a, _mean_degree=mean_degree):
        result = a * u * (G_in(u)/G_out(u))**(1-a) * (dG_out(u)/_mean_degree) + (1-a) * (G_out(u)/G_in(u))**a * G_in(u)
        return result
    u = relaxation_method(func=u_in_func, u_0=np.random.uniform(0,1))
    return u


def compute_final_size(u_in, a, G_out, G_in):
    final_size = 1 - (G_out(u_in))**a * (G_in(u_in))**(1-a)
    return final_size


def compute_corrected_R0(a, dG_out, d2G_out):
    k1 = dG_out(1)
    k2 = d2G_out(1)
    R0 = ((a * (1 - a) * k1**2) + (a * k1) + ((1 - a)**2 * k1**2) + (a * k2)) / k1
    return R0


def Fin(x, a, Gin, Gout, dGout, **kwargs):
    val = a * x * dGout(x, **kwargs) * (Gin(x, **kwargs)) ** (1 - a) * (Gout(x, **kwargs)) ** (a - 1)
    val += (1 - a) * dGout(1, **kwargs) * (Gin(x, **kwargs)) ** (1 - a) * (Gout(x, **kwargs)) ** (a)
    return val / dGout(1, **kwargs)


def G(x, a, Gin, Gout, **kwargs):
    return (Gout(x, **kwargs)) ** (a) * (Gin(x, **kwargs)) ** (1 - a)


def solve_for_S(a, Gin, Gout, dGout, **kwargs):
    u_old = 0  # Dummy value
    u_new = 0.31416  # Dummy value
    while not np.isclose(u_old, u_new, rtol=1e-08, atol=1e-08):
        u_old = u_new
        u_new = Fin(u_old, a, Gin, Gout, dGout, **kwargs)
    return 1 - G(u_new, a, Gin, Gout, **kwargs)


def compute_final_size_Poiss_NBinom(a, z, k):
    G_in_func = lambda x: Poisson(x, z=z)
    G_out_func = lambda x: NBinom(x, R0=z, k=k)
    dG_out_func = lambda x: dNBinom(x, R0=z, k=k)
    d2G_out_func = lambda x: d2NBinom(x, R0=z, k=k)

    PGF_func = lambda x, y: PGF_function(x, y, G_in=G_in_func, G_out=G_out_func, a=a)
    R0 = compute_corrected_R0(a=a, dG_out=dG_out_func, d2G_out=d2G_out_func)

    mean_degree = compute_mean_degree(PGF_func)
    u_in = compute_u_in(a=a, mean_degree=mean_degree, G_in=G_in_func, G_out=G_out_func, dG_out=dG_out_func)
    final_size = compute_final_size(a=a, u_in=u_in, G_out=G_out_func, G_in=G_in_func)
    return final_size, R0


def compute_final_size_Poiss_Poiss(a, z):
    G_in_func = lambda x: Poisson(x, z=z)
    G_out_func = lambda x: Poisson(x, z=z)
    dG_out_func = lambda x: dPoisson(x, z=z)
    d2G_out_func = lambda x: d2Poisson(x, z=z)

    R0 = compute_corrected_R0(a=a, dG_out=dG_out_func, d2G_out=d2G_out_func)

    PGF_func = lambda x, y: PGF_function(x, y, G_in=G_in_func, G_out=G_out_func, a=a)

    mean_degree = compute_mean_degree(PGF_func)

    u_in = compute_u_in(a=a, mean_degree=mean_degree, G_in=G_in_func, G_out=G_out_func, dG_out=dG_out_func)
    final_size = compute_final_size(a=a, u_in=u_in, G_out=G_out_func, G_in=G_in_func)
    return final_size, R0


def compute_Antoine_final_size_Poiss_Poiss(a, z):
    G_in_func = lambda x: Poisson(x, z=z)
    G_out_func = lambda x: Poisson(x, z=z)
    dG_out_func = lambda x: dPoisson(x, z=z)
    d2G_out_func = lambda x: d2Poisson(x, z=z)

    R0 = compute_corrected_R0(a=a, dG_out=dG_out_func, d2G_out=d2G_out_func)
    final_size = solve_for_S(a=a, Gin=G_in_func, Gout=G_out_func, dGout=dG_out_func)
    return final_size, R0


def iterate_heterogenity_final_size_projection_over_dataframe(dataframe, correlation_values):
    final_size_estimations_Poiss_Poiss = []
    final_size_estimations_Poiss_NBinom = []

    for row in tqdm(dataframe.itertuples()):
        z = row[1]  # actually R0
        k = row[2]
        row_result_P_P = []
        row_result_P_NB = []
        for a_value in correlation_values:
            final_size_P_P, adjusted_R0_P_P = compute_Antoine_final_size_Poiss_Poiss(a=a_value, z=z)
            row_result_P_P.append([a_value, adjusted_R0_P_P, final_size_P_P])

            final_size_P_NB, adjusted_R0_P_NB = compute_final_size_Poiss_NBinom(a=a_value, z=z, k=k)
            row_result_P_NB.append([a_value, adjusted_R0_P_NB, final_size_P_NB])

        final_size_estimations_Poiss_Poiss.append(row_result_P_P)
        final_size_estimations_Poiss_NBinom.append(row_result_P_NB)

    dataframe.insert(dataframe.shape[1], 'final_size_Poisson_Poisson', final_size_estimations_Poiss_Poiss)
    dataframe.insert(dataframe.shape[1], 'final_size_Poisson_NBinom', final_size_estimations_Poiss_NBinom)
    return dataframe


def Antoines_figure():
    zs = np.arange(0.001, 3.01, 0.1)

    exp_1_final_size = []
    exp_1_R0 = []
    exp1_label = 'Poiss-Nbin: a=0, k=0.1'
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_NBinom(a=0.0, z=z, k=0.1)
        exp_1_final_size.append(final_size)
        exp_1_R0.append(R0)

    exp_2_final_size = []
    exp_2_R0 = []
    exp2_label = 'Poiss-Nbin: a=0.5, k=0.1'
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_NBinom(a=0.1, z=z, k=0.1)
        exp_2_final_size.append(final_size)
        exp_2_R0.append(R0)

    exp_3_final_size = []
    exp_3_R0 = []
    exp3_label = 'Poiss-Nbin: a=1.0, k=0.1'
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_NBinom(a=0.5, z=z, k=0.1)
        exp_3_final_size.append(final_size)
        exp_3_R0.append(R0)

    exp_4_final_size = []
    exp_4_R0 = []
    exp4_label = 'Poiss-Poiss: a=0'
    print(exp4_label)
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_Poiss(a=0.0, z=z)
        exp_4_final_size.append(final_size)
        exp_4_R0.append(R0)

    Antoine_exp_5_final_size = []
    Antoine_exp_5_R0 = []
    Antoine_exp5_label = 'Antoine Poiss-Poiss: a=0.5'
    print(Antoine_exp5_label)
    for z in zs:
        final_size, R0 = compute_Antoine_final_size_Poiss_Poiss(a=0.5, z=z)
        Antoine_exp_5_final_size.append(final_size)
        Antoine_exp_5_R0.append(R0)

    exp_5_final_size = []
    exp_5_R0 = []
    exp5_label = 'Poiss-Poiss: a=0.5'
    print(exp5_label)
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_Poiss(a=0.5, z=z)
        exp_5_final_size.append(final_size)
        exp_5_R0.append(R0)

    exp_6_final_size = []
    exp_6_R0 = []
    exp6_label = 'Poiss-Poiss: a=1.0'
    print(exp6_label)
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_Poiss(a=1.0, z=z)
        exp_6_final_size.append(final_size)
        exp_6_R0.append(R0)

    Antoine_exp_6_final_size = []
    Antoine_exp_6_R0 = []
    Antoine_exp6_label = 'Antoine Poiss-Poiss: a=1.0'
    print(Antoine_exp6_label)
    for z in zs:
        final_size, R0 = compute_Antoine_final_size_Poiss_Poiss(a=1.0, z=z)
        Antoine_exp_6_final_size.append(final_size)
        Antoine_exp_6_R0.append(R0)


    plt.figure()
    plt.scatter(exp_1_R0, exp_1_final_size, marker='s', color='blue', label=exp1_label)
    plt.scatter(exp_2_R0, exp_2_final_size, marker='s', color='orange', label=exp2_label)
    plt.scatter(exp_3_R0, exp_3_final_size, marker='s', color='green', label=exp3_label)
    plt.scatter(exp_4_R0, exp_4_final_size, marker='o', color='yellowgreen', label=exp4_label)
    plt.scatter(exp_5_R0, exp_5_final_size, marker='o', color='deepskyblue', label=exp5_label)
    plt.scatter(exp_6_R0, exp_6_final_size, marker='o', color='firebrick', label=exp6_label)

    plt.scatter(Antoine_exp_5_R0, Antoine_exp_5_final_size, marker='d', color='deepskyblue', label=Antoine_exp5_label)
    plt.scatter(Antoine_exp_6_R0, Antoine_exp_6_final_size, marker='d', color='firebrick', label=Antoine_exp6_label)

    plt.ylabel('Final size')
    plt.xlabel('R0')
    plt.legend()
    plt.xlim([0, 3])
    plt.savefig('correlation_figure_antoine.png', dpi=600)
    plt.show()


if __name__ == '__main__':
    Antoines_figure()

