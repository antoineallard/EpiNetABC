import numpy as np
import itertools
from scipy.stats import nbinom, gamma
import pandas as pd
from tqdm import tqdm


def expandgrid(*itrs, lst_var):
    product = list(itertools.product(*itrs))
    return {'{}'.format(lst_var[i]): [x[i] for x in product] for i in range(len(itrs))}


def prepare_variable_couple():
    R_0 = np.arange(0.5, 8.5, 0.5)
    K = 10**np.linspace(np.log10(0.01), np.log10(10), num=10)
    sigma = np.arange(7, 15)
    variables = expandgrid(R_0, K, sigma, lst_var=['R_0', 'K', 'sigma'])
    return variables


def simulate(variables):

    # set limits
    seed = 1
    gamma_shape = 2
    max_time = 90
    max_cases = 5e4
    n_simulation = len(variables['R_0'])

    # create dataframe for data storing
    header = ['T' + str(i) for i in range(1, max_time+1)]
    data = pd.DataFrame(columns=header)

    #  run simulations
    for i in tqdm(range(n_simulation)):
        # initialize
        it_R0 = variables['R_0'][i]
        it_k = variables['K'][i]
        it_sigma = variables['sigma'][i]
        cases = seed
        t = [0]*seed
        times = t

        while 0 < cases and len(times) < max_cases:
            prob_p = it_k / (it_R0 + it_k)  # Probability p
            secondary = nbinom.rvs(n=it_k, p=prob_p, size=cases)  # This vector represents the number of person newly
                                                                  # infected by the previous iteration cases
            t_new = []
            for j in range(0, len(secondary)):
                rate = gamma_shape/it_sigma
                trans_times = t[j] + gamma.rvs(a=gamma_shape, scale=1/rate, size=secondary[j])  # Time needed for the new wave

                for trans_time in trans_times:
                    if trans_time < max_time:
                        t_new.append(trans_time)

            cases = len(t_new)
            times += t_new
            t = t_new

        histogram, bin_edges = np.histogram(times, bins=np.arange(max_time+1))
        epicurve = pd.Series(list(np.cumsum(histogram)), index=data.columns)
        data = data.append(epicurve, ignore_index=True)

    for i, key in enumerate(variables.keys()):
        data.insert(i, key, variables[key])
    data.to_csv('simulation_test.txt')


if __name__ == "__main__":
    variables = prepare_variable_couple()
    simulate(variables)


