import os
import itertools
import pickle
import datetime
import pandas as pd
import numpy as np
from tqdm import tqdm
from scipy.stats import nbinom, gamma

from beyond_R0_projection import iterate_beyond_R0_final_size_projection_over_dataframe
from correlation_projection import iterate_heterogenity_final_size_projection_over_dataframe


def expandgrid(*itrs, lst_var):
    product = list(itertools.product(*itrs))
    return {'{}'.format(lst_var[i]): [x[i] for x in product] for i in range(len(itrs))}


class Simulation:

    def __init__(self):
        self.seed = None                # Number of initial cases
        self.max_cases = None           # Maximum number of cases
        self.max_time = None            # Maximum time of the simulation
        self.variable_couples = None     # Dictionnary containing all the variable couple
        self.n_simulation = None
        self.configuration = None

        self.gamma_shape = None         # Shape of the gamma distributed time interval between transmission

        self.dataframe = None
        self.path = "../Epidemic_forecasting_data/simulation_{}".format(str(datetime.datetime.now())[0:19].replace(":", "_"))
        os.makedirs(self.path)

    def set_configuration(self, config: dict):

        #R_0 = np.arange(config['R0']['start'], config['R0']['stop'], config['R0']['step'])
        R_0 = gamma.rvs(a=1.5, size=500)
        #k = 10 ** np.linspace(np.log10(config['k']['start']), np.log10(config['k']['stop']), num=config['k']['num'])
        k = np.random.uniform(0.001, 1, 200)
        #sigma = np.arange(config['sigma']['start'], config['sigma']['stop'], config['sigma']['step'])
        sigma = np.random.uniform(12, 25, 200)

        self.variable_couples = expandgrid(R_0, k, sigma, lst_var=['R_0', 'k', 'sigma'])


        self.seed = config['seed']
        self.max_cases = config['max_cases']
        self.max_time = config['max_time']
        self.gamma_shape = config['gamma_shape']
        self.n_simulation = len(self.variable_couples['R_0'])
        self.configuration = config

    def run_simulation(self):
        # create dataframe for result storing
        header = ['T' + str(i) for i in range(1, self.max_time + 1)]
        self.dataframe = pd.DataFrame(columns=header)
        for i in tqdm(range(self.n_simulation)):
            # initialize
            it_R0 = self.variable_couples['R_0'][i]
            it_k = self.variable_couples['k'][i]
            it_sigma = self.variable_couples['sigma'][i]
            new_cases = self.seed
            t = [0] * self.seed
            times = t

            while 0 < new_cases and len(times) < self.max_cases:
                prob_p = it_k / (it_R0 + it_k)  # Probability p
                secondary = nbinom.rvs(n=it_k, p=prob_p,
                                       size=new_cases)  # This vector represents the number of person newly
                                                        # infected by the previous iteration cases
                t_new = []
                for j in range(0, len(secondary)):
                    rate = self.gamma_shape / it_sigma
                    trans_times = t[j] + gamma.rvs(a=self.gamma_shape, scale=1 / rate,
                                                   size=secondary[j])  # Time needed for the new wave

                    for trans_time in trans_times:
                        if trans_time < self.max_time:
                            t_new.append(trans_time)

                new_cases = len(t_new)
                t = t_new

                times += t_new

            histogram, bin_edges = np.histogram(times, bins=np.arange(self.max_time + 1))
            epicurve = pd.Series(list(np.cumsum(histogram)), index=self.dataframe.columns)
            self.dataframe = self.dataframe.append(epicurve, ignore_index=True)

        for i, key in enumerate(self.variable_couples.keys()):
            self.dataframe.insert(i, key, self.variable_couples[key])

    def run_final_size_beyond_R0_projection(self):
        self.dataframe = iterate_beyond_R0_final_size_projection_over_dataframe(self.dataframe)

    def run_final_size_heterogenity_directed_projection(self):
        a_values = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
        self.dataframe = iterate_heterogenity_final_size_projection_over_dataframe(self.dataframe, a_values)

    def save_configuration(self):
        with open('{}/configuration.pickle'.format(self.path), 'wb') as handle:
            pickle.dump(self.configuration, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def save_simulation_results(self):
        self.dataframe.to_csv('{}/simulation_results.txt'.format(self.path))


if __name__ == "__main__":
    print('\n')



