import numpy as np
import pandas as pd
from tqdm import tqdm
from .Tools import FunctionBookshelf as fbs
from .Tools import NetworkToolKit as ntk

def calculate_p0(R0, k):
    if k == 1:
        p0 = 1 - np.log(1 + R0)
    else:
        p0 = 1 - (k * ((k / (k + R0)) ** (k - 1) - 1) / (1 - k))
    if p0 < 0:
        p0 = 0
    return p0


def calculate_G_0(x, R0, k, p0):
    if k == 1:
        G_0 = p0 + (1 - p0) * (1 - (np.log(1 + R0 * (1 - x))) / np.log(1 + R0))
    else:
        G_0 = p0 + (1 - p0) * ((1 - (1 - R0 * x/(R0 + k))**(1 - k)) / (1 - (k/(R0 + k))**(1 - k)))
    return G_0


def calculate_G_0_prime_1(R0, k, p0):
    if k == 1:
        G_0_prime = (1 - p0) * ((1 - k)*R0)/k * (1 / ((k/(R0 + k))**(k-1)-1))
    else:
        G_0_prime = (1 - p0) * R0/np.log(1 + R0)
    return G_0_prime


def calculate_final_size(R0, k, degree_distr):
    network = ntk.Undirected(degree_distr)
    p0 = calculate_p0(R0=R0, k=k)
    G_1 = lambda x: network.G_1(x=x, R0=R0, k=k)
    u = fbs.relaxation_method(G_1, np.random.uniform(0, 1))
    R_infinity = 1 - calculate_G_0(x=u, R0=R0, k=k, p0=p0)
    return R_infinity


def load_Pypline_dataframe(simulation_index):
    dataframe = pd.read_csv('simulation_{}.txt'.format(simulation_index))
    return dataframe


def iterate_undirected_projection_over_dataframe(dataframe, degree_distr):
    if degree_distr == 'PowExpcut':
        final_size_estimations = np.zeros(dataframe.shape[0])
    else:
        final_size_estimations = []
        for row in tqdm(dataframe.itertuples()):
            R_0 = row[1]
            k = row[2]
            final_size = calculate_final_size(R_0, k, degree_distr)
            final_size_estimations.append(final_size)
    dataframe.insert(dataframe.shape[1], 'Undirected_final_size_estimation', final_size_estimations)
    return dataframe


if __name__ == "__main__":
    print('\n')
