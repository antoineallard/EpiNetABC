import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from data_viewer import load_dataframe, get_simulation_arrays

plt.rcParams.update({'font.size': 14})


def NBinom(x, R0, k):
    return (1 + (R0 / k) * (1 - x)) ** (-k)


def dNBinom(x, R0, k):
    return R0 * (1 + (R0 / k) * (1 - x))**(-k-1)


def G0(x, R0, k):
    return NBinom(x, R0, k)


def G0_prime(x, R0, k):
    return dNBinom(x, R0, k)


def G1(x, R0, k):
    G1 = G0_prime(x, R0, k)/G0_prime(1, R0, k)
    return G1


def relaxation_method(func, u_0):
    u_i = np.zeros(len(u_0))
    u = func(u_0)
    while (not np.allclose(u, u_i, rtol=1e-08, atol=1e-10)):
        u_i = func(u)
        u = u_i
    return u


def compute_non_directed_distribution(R0, k, s_max):
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(z, G1(_H_1, R0, k))
    H_1 = relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, G0(H_1, R0, k))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_0_z)))

def compute_nd_draw_small_component_distr(data_array, s_max):
    fig, ax = plt.subplots()
    distribution_array = np.zeros((data_array.shape[0], s_max-1))
    x_data = np.arange(1, s_max)
    for i, line in tqdm(enumerate(data_array)):
        distribution_array[i, :] = compute_non_directed_distribution(R0=line[0], k=line[1], s_max=s_max)[1:]
        ax.semilogy(x_data, distribution_array[i, :], alpha=0.05, color='limegreen')

    ax.semilogy(x_data, np.mean(distribution_array, axis=0), color='black', label='Mean  ' + r'$\tilde{R0}$='
            + '{:.2f},  '.format(np.median(data_array[:, 0])) + r'$\tilde{k}$=' +
            '{:.2f}, N={}'.format(np.median(data_array[:, 1]),distribution_array.shape[0]))

    for perc in [97.5, 75, 50, 25, 2.5]:
        percentile_curve = np.percentile(distribution_array, q=perc, axis=0)
        ax.semilogy(x_data, percentile_curve, color='black', linestyle='dotted', linewidth=1)
        ax.annotate('{}'.format(perc), fontsize=8, xy=(x_data[int(2500 * perc/110)], percentile_curve[int(2500 * perc/110)]))
    plt.ylabel('Probability')
    plt.xlabel('Component size')
    plt.legend()
    plt.ylim([1e-7, 1])
    plt.xlim([0, 2500])

if __name__ == '__main__':
    path = '../Epidemic_forecasting_data/simulation_2020-08-02 00_17_56'
    data_array = get_simulation_arrays(load_dataframe(complete_path=path+'/asy_tol_30-5_simulation_results.txt'))[1]

    compute_nd_draw_small_component_distr(data_array, 10000)
    plt.savefig(path+'/20M_random_3005_component_size_distribution.png', bbox_inches="tight", dpi=600)
    plt.show()


