from tqdm import tqdm
from .Tools import FunctionBookshelf as fb
from .Tools import NetworkToolKit as ntk
from .analysis_functions import *
import matplotlib.pyplot as plt
import numpy as np
import scipy.special

plt.rcParams.update({'font.size': 14})


def find_nearest(array, value):
    array = np.asarray(array[100:])
    idx = (np.abs(array - value)).argmin()
    return idx


def compute_undirected_distribution(s_max, degree_distr, **epidedmic_parameters):
    '''
    Compute small composants size distributions with FFT method

    Params: s_max: maximum comp size evaluated (int), degree_distr: Type of degree distribution(Poisson, PowExpcut, NBinom or SpecialNBinom)(string in tuple ie: (Poisson)), 
            epidedmic_parameters: Parameters associated to the type of degree distribution 

    Returns: Array containing distribution of probabilities of sizes of small-sized comp
    '''
    network = ntk.Undirected(degree_distr[0])
    z = np.exp(2j * np.pi * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(z, network.G_1(x=_H_1, **epidedmic_parameters))
    H_1 = fb.relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, network.G_0(x=H_1, **epidedmic_parameters))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_0_z)))


def compute_directed_distribution(s_max, degree_distr, a,  **epidemic_parameters):
    '''
    Compute small composants size distributions with FFT method

    Params: s_max: maximum comp size evaluated (int), degree_distr: Type of degree distribution(Poisson, PowExpcut, NBinom or SpecialNBinom)(tuple of strings : (In,Out)), 
            epidedmic_parameters: Parameters associated to the type of degree distribution

    Returns: Array containing distribution of probabilities of sizes of small-sized comp
    '''
    network = ntk.Directed(degree_distr[0], degree_distr[1])
    x = np.exp(2j * np.pi * np.arange(s_max) / s_max)
    get_h_n = lambda _h_n: np.multiply(x, network.F_out(y=_h_n, a=a, z=network.mean_degree, **epidemic_parameters))
    h_n = fb.relaxation_method(func=get_h_n, u_0=np.ones(s_max)*0.314159265359)
    H_n_out_z = np.multiply(x, network.PGF(x=1, y=h_n, a=a, z=network.mean_degree, **epidemic_parameters))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_n_out_z)))


def compile_and_draw_small_component_distr(data_array, degree_distr, s_max, color, a, x_max=None):
    '''
    Compile and draw small component using pyplot

    Params: s_max: maximum comp size evaluated (int), degree_distr: Type of degree distribution(Poisson, PowExpcut, NBinom or SpecialNBinom)(Tuple), 
            epidedmic_parameters: Parameters associated to the type of degree distribution 

    Returns: Array containing distribution of probabilities of sizes of small-sized comp
    '''
    fig, ax = plt.subplots()
    distribution_array = np.zeros((data_array.shape[0], s_max-1))
    x_data = np.arange(1, s_max)

    if len(degree_distr) == 1:
        computation_func = compute_undirected_distribution
        imp_degree_distr = degree_distr[0]                    # Only to discriminate below

    if len(degree_distr) == 2:
        computation_func = compute_directed_distribution
        imp_degree_distr = degree_distr[1]
    for i, line in tqdm(enumerate(data_array)):
        if imp_degree_distr == 'NBinom' or imp_degree_distr =='SpecialNBinom':

            distribution_array[i, :] = computation_func( R0=line[0], k=line[1], degree_distr=degree_distr, a=a, s_max=s_max)[1:]

            if i == data_array.shape[0] - 1:
                mean_distribution = np.mean(distribution_array, axis=0)
                ax.semilogy(x_data, mean_distribution, color='black', label='Mean  '
                        + r'$\tilde{R0}$=' + '{:.2f},  '.format(np.median(data_array[:, 0]))
                        + r'$\tilde{k}$=' + '{:.2f}, N={}'.format(np.median(data_array[:, 1]), distribution_array.shape[0]))

        elif imp_degree_distr == 'PowExpcut' or imp_degree_distr =='SpecialPowExpcut':
            distribution_array[i, :] = computation_func(kappa=line[0], tau=line[1], alpha=line[3], degree_distr=degree_distr, a=a, s_max=s_max)[1:]

            if i == data_array.shape[0] - 1:
                mean_distribution = np.mean(distribution_array, axis=0)
                ax.semilogy(x_data, mean_distribution, color='black', label='Mean  ' +
                        r'$\tilde{\kappa}$=' + '{:.2f},  '.format(np.median(data_array[:, 0])) +
                        r'$\tilde{\tau}$=' + '{:.2f}, '.format(np.median(data_array[:, 1])) +
                        r'$\tilde{\alpha}$=' + '{:.2f},  '.format(np.median(data_array[:, 3])) + 'N={}'.format(distribution_array.shape[0]))
        ax.semilogy(x_data, distribution_array[i, :], alpha=0.05, color=color)
    if x_max == None:
        x_limit = s_max
    else:
        x_limit = x_max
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

def calcul_dist_pc_binneg_analytique(N, R_0, k, p_0):
    '''
    Fonction qui calcule la distribution des grandeurs des petites composantes(pc) d'une dist. binomiale négative avec la forme analytique

    Paramètres: N: grandeur de la plus grande composante étudiée (int), R_0/k/p_0: caractéristiques épidémiologiques

    Retourne: La distribution des petites composantes
    '''
    distribution = [0, p_0] 
    for s in range(2,N):
        frac_1 = (1 - p_0) / np.math.factorial(s - 1)
        frac_2 = (1 - k) / ((k / (R_0 + k)) ** (k - 1) - 1)
        frac_3 = scipy.special.gamma(s * k + s - 2)/scipy.special.gamma(s * k)
        frac_4 = (R_0 / k) ** (s - 1)
        frac_5 = (1 + R_0 / k) ** (-s * k - s + 2)
        distribution.append(frac_1 * frac_2 * frac_3 * frac_4 * frac_5)
    return distribution

if __name__ == '__main__':
    a = compute_undirected_distribution(500,("SpecialNBinom",None), R0=1.5, k=0.2, label='')
    p_0 = p0 = 1 - (1.5 * ((0.2 / (0.2 + 1.5)) ** (0.2 - 1) - 1) / (1 - 0.2))
    print(p_0)
    plt.plot(calcul_dist_pc_binneg_analytique(100, 1.5, 0.2,0), label='Analytique')
    plt.plot(a)
    plt.yscale('log')
    plt.legend()
    plt.show()