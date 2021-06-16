'''
This whole file could be deleted honestly, or at least cleaned
'''
import numpy as np
import pandas as pd
from tqdm import tqdm
from .Tools import FunctionBookshelf as fbs
from .Tools import NetworkToolKit as ntk

def calculate_p0(R0, k):
    '''
    Why is this here ? depends on the distribution no ?
    '''
    if np.isclose(k, 1, atol=1e-7):
        p0 = 1 - np.log(1 + R0)
    else:
        p0 = 1 - (k * ((k / (k + R0)) ** (k - 1) - 1) / (1 - k))
    if p0 < 0:
        p0 = 0
    return p0


def calculate_G_0(x, R0, k, p0):
    '''
    Why is this here ? depends on the distribution no ?
    '''
    if k == 1:
        G_0 = p0 + (1 - p0) * (1 - (np.log(1 + R0 * (1 - x))) / np.log(1 + R0))
    else:
        G_0 = p0 + (1 - p0) * ((1 - (1 - R0 * x/(R0 + k))**(1 - k)) / (1 - (k/(R0 + k))**(1 - k)))
    return G_0


def calculate_G_0_prime_1(R0, k, p0):
    '''
    Why is this here ? depends on the distribution no ?
    '''
    if k == 1:
        G_0_prime = (1 - p0) * ((1 - k)*R0)/k * (1 / ((k/(R0 + k))**(k-1)-1))
    else:
        G_0_prime = (1 - p0) * R0/np.log(1 + R0)
    return G_0_prime


def calculate_final_size(R0, k, degree_distr):
    '''
    Calculates final size of epidemic: 
    !!!WARNING!!!
    works only for NBINOM, should be changed
    '''
    network = ntk.Undirected(degree_distr)
    p0 = calculate_p0(R0=R0, k=k)
    G_1 = lambda x: network.G_1(x=x, R0=R0, k=k)
    u = fbs.relaxation_method(G_1, np.random.uniform(0, 1)) #pourquoi le random ? 
    R_infinity = 1 - calculate_G_0(x=u, R0=R0, k=k, p0=p0)
    return R_infinity


def load_Pypline_dataframe(simulation_index):
    dataframe = pd.read_csv('simulation_{}.txt'.format(simulation_index))
    return dataframe


def simulate_epidemic_size(dataframe, degree_distr):
    '''
    Computes the projected final epidemic size (ratio) for each succesful simulation's set of parameters

    Params: dataframe: A panda dataframe containing the epidemic succesful simulations, degree_distr(str): Poisson, NBinom etc.

    Returns: The dataframe with added column 
    '''
    if degree_distr == 'PowExpcut':
        final_size_estimations = np.zeros(dataframe.shape[0]) # Non implémenté ????
    else:
        final_size_estimations = []
        for row in tqdm(dataframe.itertuples()):
            R_0 = row[1]
            k = row[2]
            final_size = calculate_final_size(R_0, k, degree_distr)
            final_size_estimations.append(final_size)
    return final_size_estimations


if __name__ == "__main__":
    print('\n')
