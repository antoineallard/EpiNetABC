import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm


from .Tools import FunctionBookshelf as fbs
from .Tools import NetworkToolKit as ntk
from .analysis_functions import *

plt.rcParams.update({'font.size': 14})

def find_nearest(array, value):
    array = np.asarray(array[100:])
    idx = (np.abs(array - value)).argmin()
    return idx


def compute_undirected_distribution(s_max, degree_distr, **kwargs):
    network = ntk.Undirected(degree_distr[0])
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(z, network.G_1(x=_H_1, **kwargs))
    H_1 = fbs.relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, network.G_0(x=H_1, **kwargs))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_0_z)))


def compute_undirected_special_NBinom_distribution(R0, k, s_max, meta_data):
    network = ntk.Undirected('SpecialNBinom')
    _z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(_z, network.G_1(x=_H_1, R0=R0, k=k))
    H_1 = fbs.relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, network.G_0(x=H_1, R0=R0, k=k))
    return np.multiply(1 / s_max, np.absolute(np.fft.fft(H_0_z)))


def compute_directed_distribution(degree_distr, a, s_max, **kwargs):
    network = ntk.Directed(degree_distr[0], degree_distr[1])
    _z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_h_n = lambda _h_n: np.multiply(_z, network.F_out(y=_h_n, a=a, z=network.mean_degree, **kwargs))
    h_n = fbs.relaxation_method(func=get_h_n, u_0=np.ones(s_max)*0.314159265359)
    H_n_out_z = np.multiply(_z, network.PGF(x=1, y=h_n, a=a, z=network.mean_degree, **kwargs))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_n_out_z)))

def compile_and_draw_small_component_distr(data_array, ntwrk_degree_distr, s_max, color, a):
    fig, ax = plt.subplots()
    distribution_array = np.zeros((data_array.shape[0], s_max-1))
    x_data = np.arange(1, s_max)

    if len(ntwrk_degree_distr) == 1:
        computation_func = compute_undirected_distribution
        imp_degree_distr = ntwrk_degree_distr[0]                    # Only to discriminate below

    if len(ntwrk_degree_distr) == 2:
        computation_func = compute_directed_distribution
        imp_degree_distr = ntwrk_degree_distr[1]
    for i, line in tqdm(enumerate(data_array)):
        if imp_degree_distr == 'NBinom' or imp_degree_distr =='SpecialNBinom':

            distribution_array[i, :] = computation_func( R0=line[0], k=line[1], degree_distr=ntwrk_degree_distr, a=a, s_max=s_max)[1:]

            if i == data_array.shape[0] - 1:
                mean_distribution = np.mean(distribution_array, axis=0)
                ax.semilogy(x_data, mean_distribution, color='black', label='Mean  '
                        + r'$\tilde{R0}$=' + '{:.2f},  '.format(np.median(data_array[:, 0]))
                        + r'$\tilde{k}$=' + '{:.2f}, N={}'.format(np.median(data_array[:, 1]), distribution_array.shape[0]))

        elif imp_degree_distr == 'PowExpcut':
            distribution_array[i, :] = computation_func(kappa=line[0], tau=line[1], alpha=line[3],degree_distr=ntwrk_degree_distr, a=a, s_max=s_max)[1:]

            if i == data_array.shape[0] - 1:
                mean_distribution = np.mean(distribution_array, axis=0)
                ax.semilogy(x_data, mean_distribution, color='black', label='Mean  ' +
                        r'$\tilde{\kappa}$=' + '{:.2f},  '.format(np.median(data_array[:, 0])) +
                        r'$\tilde{\tau}$=' + '{:.2f}, '.format(np.median(data_array[:, 1])) +
                        r'$\tilde{\alpha}$=' + '{:.2f},  '.format(np.median(data_array[:, 3])) + 'N={}'.format(distribution_array.shape[0]))
        ax.semilogy(x_data, distribution_array[i, :], alpha=0.05, color=color)
    x_limit = s_max
    percentile_and_mean_to_save = np.zeros((6, s_max-1))

    for index, perc in enumerate([2.5, 25, 50, 75, 97.5]):
        percentile_curve = np.percentile(distribution_array, q=perc, axis=0)
        percentile_and_mean_to_save[index, :] = percentile_curve
        ax.semilogy(x_data, percentile_curve, color='black', linestyle='dotted', linewidth=1)
        ax.annotate('{}'.format(perc), fontsize=8, xy=(x_data[int(x_limit * perc/110)], percentile_curve[int(x_limit * perc/110)]))

    percentile_and_mean_to_save[5, :] = mean_distribution
    plt.ylabel('Probability')
    plt.xlabel('Component size')
    plt.legend()
    plt.ylim([1e-7, 1])
    plt.xlim([0, x_limit])
    return percentile_and_mean_to_save

if __name__ == '__main__':
    print('\n')


