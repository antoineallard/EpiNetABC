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

    Params: s_max: maximum comp size evaluated (int), degree_distr: Type of degree distribution(str)(Poisson, PowExpcut, NBinom or SpecialNBinom), 
            epidedmic_parameters: Parameters associated to the type of degree distribution 

    Returns: Array containing distribution of probabilities of sizes of small-sized comp
    '''
    network = ntk.Undirected(degree_distr)
    z = np.exp(2j * np.pi * np.arange(s_max) / s_max)
    get_H_1 = lambda _H_1: np.multiply(z, network.G_1(x=_H_1, **epidedmic_parameters))
    H_1 = fb.relaxation_method(func=get_H_1, u_0=np.ones(s_max))
    H_0_z = np.multiply(z, network.G_0(x=H_1, **epidedmic_parameters))
    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_0_z)))


#def compute_directed_distribution(s_max, degree_distr, a,  **epidemic_parameters):
#    '''
#    Compute small composants size distributions with FFT method
#
#    Params: s_max: maximum comp size evaluated (int), degree_distr: Type of degree distribution(Poisson, PowExpcut, NBinom or SpecialNBinom)(tuple of strings : (In,Out)), 
#            epidedmic_parameters: Parameters associated to the type of degree distribution
#
#    Returns: Array containing distribution of probabilities of sizes of small-sized comp
#    '''
#    network = ntk.Directed(degree_distr[0], degree_distr[1])
#    x = np.exp(2j * np.pi * np.arange(s_max) / s_max)
#    get_h_n = lambda _h_n: np.multiply(x, network.F_out(y=_h_n, a=a, z=network.mean_degree, **epidemic_parameters))
#    h_n = fb.relaxation_method(func=get_h_n, u_0=np.ones(s_max)*0.314159265359)
#    H_n_out_z = np.multiply(x, network.PGF(x=1, y=h_n, a=a, z=network.mean_degree, **epidemic_parameters))
#    return np.multiply(1/s_max, np.absolute(np.fft.fft(H_n_out_z)))

if __name__ == '__main__':
    print('\n')