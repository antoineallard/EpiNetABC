import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import FunctionBookshelf as fbs
import NetworkToolKit as ntk

plt.rcParams.update({'font.size': 14})

def find_nearest(array, value):
    array = np.asarray(array[100:])
    idx = (np.abs(array - value)).argmin()
    return idx


def relaxation_method(func, u_0):
    u_i = 0.141592 * np.ones(u_0.shape)
    u = func(u_0)
    i = 0
    while (not np.allclose(u_i, u, rtol=1e-8, atol=1e-10)):
        u = u_i
        u_i = func(u)
        i += 1
    return u


def compute_undirected_distribution(s_max, meta_data, **kwargs):
    network = ntk.Undirected(meta_data['degree_distributions'][0])
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(z, network.G_1(x=_H_1, **kwargs))
    H_1 = relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, network.G_0(x=H_1, **kwargs))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_0_z)))


def compute_undirected_special_NBinom_distribution(R0, k, s_max, meta_data):
    network = ntk.Undirected('SpecialNBinom')
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(z, network.G_1(x=_H_1, R0=R0, k=k))
    H_1 = relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, network.G_0(x=H_1, R0=R0, k=k))
    return np.multiply(1 / s_max, np.absolute(np.fft.fft(H_0_z)))


def compute_directed_distribution(meta_data, s_max, **kwargs):
    network = ntk.Directed('Poisson', meta_data['degree_distributions'][0])
    #network = ntk.Directed('Poisson', 'SpecialNBinom')
    a = 1.00
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_h_n = lambda _h_n: np.multiply(z, network.F_out(y=_h_n, a=a, z=network.mean_degree, **kwargs))
    h_n = relaxation_method(func=get_h_n, u_0=np.ones(s_max)*0.314159265359)
    H_n_out_z = np.multiply(z, network.PGF(x=1, y=h_n, a=a, z=network.mean_degree, **kwargs))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_n_out_z)))

def compile_and_draw_small_component_distr(data_array, s_max, color, computation_func, meta_data):
    fig, ax = plt.subplots()
    distribution_array = np.zeros((data_array.shape[0], s_max-1))
    x_data = np.arange(1, s_max)
    for i, line in tqdm(enumerate(data_array)):
        distribution_array[i, :] = computation_func(kappa=line[0], tau=line[1], alpha=line[3], s_max=s_max, meta_data=meta_data)[1:]
        #distribution_array[i, :] = computation_func(R0=line[0], k=line[1], z=line[0], s_max=s_max, meta_data=meta_data)[1:]
        ax.semilogy(x_data, distribution_array[i, :], alpha=0.05, color=color)
    mean_distribution = np.mean(distribution_array, axis=0)
    #ax.semilogy(x_data, mean_distribution, color='black', label='Mean  '
    # + r'$\tilde{R0}$='+ '{:.2f},  '.format(np.median(data_array[:, 0])) +
    # r'$\tilde{k}$=' + '{:.2f}, N={}'.format(np.median(data_array[:, 1]),distribution_array.shape[0]))
    ax.semilogy(x_data, mean_distribution, color='black', label='Mean  ' +
        r'$\tilde{\kappa}$='+ '{:.2f},  '.format(np.median(data_array[:, 0])) +
        r'$\tilde{\tau}$=' + '{:.2f}, '.format(np.median(data_array[:, 1])) +
        r'$\tilde{\alpha}$=' + '{:.2f},  '.format(np.median(data_array[:, 3])) + 'N={}'.format(distribution_array.shape[0]))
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
    #path = '../Epidemic_forecasting_data/simulation_2020-08-03 09_47_01'
    #data_array = get_simulation_arrays(load_dataframe(complete_path=path+'/asy_tol_30-30_simulation_results.txt'))[1]

    #compute_nd_draw_small_component_distr(data_array, 10000, color='limgreen')
    #plt.savefig(path+'/5M_random_30-30_component_size_distribution.png', bbox_inches="tight", dpi=600)
    #plt.show()
    print('\n')


