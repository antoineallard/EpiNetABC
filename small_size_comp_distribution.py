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
    u_i = np.zeros(len(u_0))
    u = func(u_0)
    while (not np.allclose(u, u_i, rtol=1e-08, atol=1e-10)):
        u_i = func(u)
        u = u_i
    return u


def calculate_p0(R_0, k):
   if k == 1:
       p0 = 1 - np.log(1 + R_0)
   else:
       p0 = 1 - (k * ((k / (k + R_0)) ** (k - 1) - 1) / (1 - k))
   if p0 < 0:
       p0 = 0
   return p0


def G_0_from_Nbinom(x, R0, k):
    p0 = calculate_p0(R0, k)
    if k == 1:
       G0 = p0 + (1 - p0) * (1 - (np.log(1 + R0 * (1 - x))) / np.log(1 + R0))
    else:
       G0 = p0 + (1 - p0) * ((1 - (1 - R0 * x / (R0 + k)) ** (1 - k)) / (1 - (k / (R0 + k)) ** (1 - k)))
    return G0



def compute_non_directed_distribution(R0, k, s_max, degree_distr:str='NBinom'):
    network = ntk.Undirected(degree_distr)
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(z, network.G_1(x=_H_1, R0=R0, k=k))
    H_1 = relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, network.G_0(x=H_1, R0=R0, k=k))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_0_z)))


def compute_beyond_R0_distribution(R0, k, s_max, degree_distr:str='NBinom'):
    Nbinom_func = fbs.NBinom()
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    get_H_1 = lambda  _H_1: np.multiply(z, Nbinom_func.func(x=_H_1, R0=R0, k=k))
    H_1 = relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, G_0_from_Nbinom(H_1, R0, k))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_0_z)))


def compute_directed_distribution(meta_data, s_max, **kwargs):
    network = ntk.Directed(meta_data['degree_distributions'][0], meta_data['degree_distributions'][0])
    a = 1.0
    z = np.exp(2 * np.pi * np.complex(0, 1) * np.arange(s_max) / s_max)
    #corrected_R0 = network.compute_corrected_R0(a=a, **kwargs)
    get_h_n = lambda _h_n: np.array(np.multiply(z, network.F_out(y=_h_n, a=a, **kwargs)), dtype=np.complex64)
    h_n = relaxation_method(func=get_h_n, u_0=np.ones(s_max))
    H_n_out_z = np.multiply(z, network.PGF(x=1, y=h_n, a=a, **kwargs))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_n_out_z)))

def compile_and_draw_small_component_distr(data_array, s_max, color, computation_func, meta_data):
    fig, ax = plt.subplots()
    distribution_array = np.zeros((data_array.shape[0], s_max-1))
    x_data = np.arange(1, s_max)
    for i, line in tqdm(enumerate(data_array)):
        distribution_array[i, :] = computation_func(kappa=line[0], tau=line[1], alpha=line[3], s_max=s_max, meta_data=meta_data)[1:]
        with open('small_comp_distr.txt', 'ab') as file:
            np.savetxt(file, distribution_array[i, :].T)
        ax.semilogy(x_data, distribution_array[i, :], alpha=0.05, color=color)
    ax.semilogy(x_data, np.mean(distribution_array, axis=0), color='black', label='Mean  ' + r'$\tilde{R0}$='
            + '{:.2f},  '.format(np.median(data_array[:, 0])) + r'$\tilde{k}$=' +
            '{:.2f}, N={}'.format(np.median(data_array[:, 1]),distribution_array.shape[0]))
    x_limit = x_data[find_nearest(np.percentile(distribution_array, q=50, axis=0), 1e-7)]
    for perc in [97.5, 75, 50, 25, 2.5]:
        percentile_curve = np.percentile(distribution_array, q=perc, axis=0)
        ax.semilogy(x_data, percentile_curve, color='black', linestyle='dotted', linewidth=1)
        ax.annotate('{}'.format(perc), fontsize=8, xy=(x_data[int(x_limit * perc/110)], percentile_curve[int(x_limit * perc/110)]))
    plt.ylabel('Probability')
    plt.xlabel('Component size')
    plt.legend()
    plt.ylim([1e-7, 1])
    plt.xlim([0, x_limit])

if __name__ == '__main__':
    path = '../Epidemic_forecasting_data/simulation_2020-08-03 09_47_01'
    data_array = get_simulation_arrays(load_dataframe(complete_path=path+'/asy_tol_30-30_simulation_results.txt'))[1]

    compute_nd_draw_small_component_distr(data_array, 10000, color='limgreen')
    plt.savefig(path+'/5M_random_30-30_component_size_distribution.png', bbox_inches="tight", dpi=600)
    plt.show()


