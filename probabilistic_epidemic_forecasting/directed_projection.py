import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from .Tools import FunctionBookshelf as fbs
from .Tools import NetworkToolKit as ntk


def compute_final_size_NBinom(a, out_distr, **kwargs):
    Network = ntk.Directed('NBinom', out_distr)
    corrected_R0 = Network.compute_corrected_R0(a=a, **kwargs)

    u_in_recursive_func = lambda u: Network.F_in(x=u, a=a, **kwargs)
    u_in = fbs.relaxation_method(func=u_in_recursive_func, u_0=0.31416)
    final_size = 1 - (Network.G_out(u_in, **kwargs))**a * (Network.G_in(x=u_in, **kwargs))**(1-a)

    return final_size, corrected_R0


def compute_final_size_Poiss(a, out_distr, **kwargs):
    Network = ntk.Directed('Poisson', out_distr)
    corrected_R0 = Network.compute_corrected_R0(a=a, **kwargs)

    u_in_recursive_func = lambda u: Network.F_in(x=u, a=a, **kwargs)
    u_in = fbs.relaxation_method(func=u_in_recursive_func, u_0=0.31416)
    final_size = 1 - (Network.G_out(x=u_in, **kwargs))**a * (Network.G_in(x=u_in, **kwargs))**(1-a)

    return final_size, corrected_R0


def iterate_heterogenity_final_size_projection_over_dataframe(dataframe, correlation_values, meta_data):
    final_size_estimations_Poiss_Poiss = []
    final_size_estimations_Poiss_NBinom = []

    for row in tqdm(dataframe.itertuples()):
        row_result_P_P = []
        row_result_P_NB = []
        out_distribution = meta_data['degree_distributions'][0]
        for a_value in correlation_values:
            if out_distribution == 'NBinom':
                final_size_P_P, adjusted_R0_P_P = compute_final_size_Poiss(a=a_value, z=row[1], out_distr=out_distribution)
                final_size_P_NB, adjusted_R0_P_NB = compute_final_size_NBinom(a=a_value, z=row[1], k=row[2], out_distr=out_distribution)
            elif out_distribution == 'PowExpcut':
                final_size_P_P, adjusted_R0_P_P = 0.0, 0.0
                final_size_P_NB, adjusted_R0_P_NB = 0.0, 0.0
                #final_size_P_P, adjusted_R0_P_P = compute_final_size_Poiss(a=a_value, z=z, out_distr=out_distribution)
                #final_size_P_NB, adjusted_R0_P_NB = compute_final_size_NBinom(a=a_value, z=z, k=k)

            row_result_P_P.append([a_value, adjusted_R0_P_P, final_size_P_P])
            row_result_P_NB.append([a_value, adjusted_R0_P_NB, final_size_P_NB])

        final_size_estimations_Poiss_Poiss.append(row_result_P_P)
        final_size_estimations_Poiss_NBinom.append(row_result_P_NB)

    dataframe.insert(dataframe.shape[1], 'final_size__Poisson', final_size_estimations_Poiss_Poiss)
    dataframe.insert(dataframe.shape[1], 'final_size__NBinom', final_size_estimations_Poiss_NBinom)
    return dataframe


def Antoines_figure():
    zs = np.arange(0.001, 3.01, 0.05)

    exp_1_final_size = []
    exp_1_R0 = []
    exp1_label = 'Poiss-Nbin: a=0, k=0.1'
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_NBinom(a=0.0, z=z, R0=z, k=0.1)
        exp_1_final_size.append(final_size)
        exp_1_R0.append(R0)

    exp_2_final_size = []
    exp_2_R0 = []
    exp2_label = 'Poiss-Nbin: a=0.5, k=0.1'
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_NBinom(a=0.1, z=z, R0=z, k=0.1)
        exp_2_final_size.append(final_size)
        exp_2_R0.append(R0)

    exp_3_final_size = []
    exp_3_R0 = []
    exp3_label = 'Poiss-Nbin: a=1.0, k=0.1'
    for z in zs:
        final_size, R0 = compute_final_size_Poiss_NBinom(a=0.5, z=z, R0=z, k=0.1)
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

    plt.figure()
    plt.scatter(exp_1_R0, exp_1_final_size, marker='s', color='blue', label=exp1_label)
    plt.scatter(exp_2_R0, exp_2_final_size, marker='s', color='orange', label=exp2_label)
    plt.scatter(exp_3_R0, exp_3_final_size, marker='s', color='green', label=exp3_label)
    plt.scatter(exp_4_R0, exp_4_final_size, marker='o', color='yellowgreen', label=exp4_label)
    plt.scatter(exp_5_R0, exp_5_final_size, marker='o', color='deepskyblue', label=exp5_label)
    plt.scatter(exp_6_R0, exp_6_final_size, marker='o', color='firebrick', label=exp6_label)
    plt.ylabel('Final size')
    plt.xlabel('R0')
    plt.legend()
    plt.xlim([0, 3])
    plt.savefig('correlation_figure_antoine.png', dpi=600)
    plt.show()


if __name__ == '__main__':
    Antoines_figure()

