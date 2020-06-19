import numpy as np
import pandas as pd


def relaxation_method(func, u_0):
    err = 1
    u = func(u_0)
    while err > 1e-9:
        u_i = func(u)
        err = abs(u_i - u)
        u = u_i
    return u


def calculate_G_1(x, R_0, k):
    G_1 = (1 + R_0/k * (1 - x))**-k
    return G_1


def calculate_p0(R_0, k):
    if k == 1:
        p0 = 1 - np.log(1 + R_0)
    else:
        p0 = 1 - (k * ((k / (k + R_0)) ** (k - 1) - 1) / (1 - k))
    if p0 < 0:
        p0 = 0
    return p0


def calculate_G_0(x, R_0, k, p0):
    if k == 1:
        G_0 = p0 + (1 - p0) * (1 - (np.log(1 + R_0 * (1 - x))) / np.log(1 + R_0))
    else:
        G_0 = p0 + (1 - p0) * ((1 - (1 - R_0 * x/(R_0 + k))**(1 - k)) / (1 - (k/(R_0 + k))**(1 - k)))
    return G_0


def calculate_G_0_prime_1(R_0, k, p_0):
    if k == 1:
        G_0_prime = (1 - p_0) * ((1 - k)*R_0)/k * (1 / ((k/(R_0 + k))**(k-1)-1))
    else:
        G_0_prime = (1 - p_0) * R_0/np.log(1 + R_0)
    return G_0_prime


def calculate_final_size(R_0, k):
    G_1 = lambda x: calculate_G_1(x, R_0, k)
    u = relaxation_method(G_1, np.random.uniform(0, 1))
    p_0 = calculate_p0(R_0, k)
    R_infinity = 1 - calculate_G_0(u, R_0, k, p_0)
    #assert calculate_G_0_prime_1(R_0, k, p_0) < R_0, 'G_0_prime > R_0, \n G_0_prime = {} \n R_0 {} \n k = {}'.format(calculate_G_0_prime_1(R_0, k, p_0), R_0, k)
    return R_infinity


def load_Pypline_dataframe(simulation_index):
    dataframe = pd.read_csv('simulation_{}.txt'.format(simulation_index))
    return dataframe


def iterate_over_dataframe(dataframe):
    final_size_estimations = []
    for row in dataframe.itertuples():
        R_0 = row[2]
        k = row[3]
        final_size = calculate_final_size(R_0, k)
        final_size_estimations.append(final_size)
        print(final_size)
    dataframe.insert(dataframe.shape[1], 'final_size_estimation', final_size_estimations)
    return dataframe


def main():
    data_frame = load_Pypline_dataframe('test')
    iterate_over_dataframe(data_frame)

if __name__ == "__main__":
    main()