import os
import itertools
import pickle
import datetime
import pandas as pd
import numpy as np
from tqdm import tqdm
from scipy.stats import nbinom, gamma, norm, loguniform
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

# local imports
from .undirected_projection import iterate_undirected_projection_over_dataframe
from .directed_projection import iterate_heterogenity_final_size_projection_over_dataframe
from .Tools import FunctionBookshelf as fbs


def load_ebola_dataframes():
    sheets = ["lab-confirmed_database.txt", "suspected_database.txt", "combined_database.txt"]
    path = str(os.path.dirname(__file__)) + "/epidemic_data/"
    confirmed_df = pd.read_csv(path+sheets[0])
    suspected_df = pd.read_csv(path+sheets[1])
    combined_df = pd.read_csv(path+sheets[2])

    return confirmed_df, suspected_df, combined_df


def get_epicurve_dictionnary(dataframe):
    key = "Date of symptom onset "
    time_serie_string = list(dataframe[key])
    time_serie = mdates.datestr2num(time_serie_string)

    n_bins = int(time_serie[-1] - time_serie[0])
    histogram = plt.hist(time_serie, n_bins)
    plt.close()
    epicurve = np.cumsum(histogram[0])
    epicurve_dictionnary = {}
    for days_since_outbreak, nb_infected in zip(np.arange(n_bins), epicurve):
        epicurve_dictionnary[days_since_outbreak] = nb_infected
    return epicurve_dictionnary

epicuvre_dictionnary = get_epicurve_dictionnary(load_ebola_dataframes()[0])


def expandgrid(*itrs, lst_var):
    product = list(itertools.product(*itrs))
    return {'{}'.format(lst_var[i]): [x[i] for x in product] for i in range(len(itrs))}


def selected_within_stat_distance_simulation(simulation_array, rel_tolerance, simulation_lenght, epi_dict=epicuvre_dictionnary):
    ebola_epicurve = np.array([[epi_dict[key] for key in epi_dict.keys()][:simulation_lenght], ]*simulation_array.shape[0])
    mean_rel_diff_vector = np.multiply(np.abs(simulation_array[:, -1] - ebola_epicurve[:, -1]), 1/(ebola_epicurve[:, -1]))
    selection_vector = mean_rel_diff_vector < rel_tolerance
    return selection_vector


class InvalidDistribution(Exception):
    def __init__(self, variable, ):
        self.variable = variable
        self.message = 'This variable does not have been assigned a valid distribution: ' + variable
        super().__init__(self.message)


class Simulation:

    def __init__(self):
        self.seed = None                # Number of initial cases
        self.max_cases = None           # Maximum number of cases
        self.max_time = None            # Maximum time of the simulation
        self.variable_couples = {}      # Dictionnary containing all the variable couple
        self.n_simulation = None
        self.configuration = None
        self.pure_random_configuration = False
        self.rel_tol = None

        # self.gamma_shape = None         # Shape of the gamma distributed time interval between transmission
        self.temporary_data_array = None
        self.dataframe = None
        self.path = "../Epidemic_forecasting_data/simulation_{}".format(str(datetime.datetime.now())[0:19].replace(":", "_"))
        os.makedirs(self.path)


    # def set_recombinatory_configuration(self, config: dict):
    #     print('\n!!DO NOT USE RECOMBINATORY CONFIGURATION!!\n ')
    #     #R_0 = np.arange(config['R0']['start'], config['R0']['stop'], config['R0']['step'])
    #     #k = 10 ** np.linspace(np.log10(config['k']['start']), np.log10(config['k']['stop']), num=config['k']['num'])
    #     #sigma = np.arange(config['sigma']['start'], config['sigma']['stop'], config['sigma']['step'])
    #
    #     R_0 = gamma.rvs(1.5, size=1000)
    #     k = np.random.uniform(0, 1, 10)
    #     sigma = np.random.uniform(12, 25, 10)
    #
    #     self.variable_couples = expandgrid(R_0, k, sigma, lst_var=['R0', 'k', 'sigma'])
    #     self.seed = config['seed']
    #     self.max_cases = config['max_cases']
    #     self.max_time = config['max_time']
    #     # self.gamma_shape = config['gamma_shape']
    #     self.n_simulation = len(self.variable_couples['R0'])
    #     self.rel_tol = config['rel_tol']
    #     self.configuration = config

    def set_pure_random_configuration(self, config: dict):
        self.pure_random_configuration = True
        self.seed = config['seed']
        self.max_cases = config['max_cases']
        self.max_time = config['max_time']
        # self.gamma_shape = config['gamma_shape']
        self.n_simulation = config['N_simulations']
        self.rel_tol = config['rel_tol']
        self.configuration = config
        if config['excess_outward_degree_distributions'][0] == 'NBinom':
            self.configuration['params'] = ['R0', 'k', r'$\sigma$', 'gamma_shape']
        elif config['excess_outward_degree_distributions'][0] == 'PowExpcut':
            self.configuration['params'] = [r'$\kappa$', r'$\tau$', r'$\sigma$', r'$\alpha$', 'gamma_shape']
        self.n_params = len(self.configuration['params'])

        self.draw_variables()

    def draw_variables(self, N=10000):
        if self.configuration['param_A']['distribution'] == 'gamma':
            self.variable_couples['param_A'] = gamma.rvs(a=self.configuration['param_A']['gamma']['a'],
                                                    scale=self.configuration['param_A']['gamma']['b'], size=N)
        elif self.configuration['param_A']['distribution'] == 'normal':
            self.variable_couples['param_A'] = np.abs(norm.rvs(loc=self.configuration['param_A']['normal']['mean'],
                                                    scale=self.configuration['param_A']['normal']['std'], size=N))
        elif self.configuration['param_A']['distribution'] == 'uniform':
            self.variable_couples['param_A'] = np.random.uniform(low=self.configuration['param_A']['uniform']['low'],
                                                           high=self.configuration['param_A']['uniform']['high'], size=N)
        else:
            raise InvalidDistribution('param_A')
        if self.configuration['param_B']['distribution'] == 'uniform':
            self.variable_couples['param_B'] = np.random.uniform(low=self.configuration['param_B']['uniform']['low'],
                                                           high=self.configuration['param_B']['uniform']['high'], size=N)
        elif self.configuration['param_B']['distribution'] == 'normal':
            self.variable_couples['param_B'] = np.abs(norm.rvs(loc=self.configuration['param_B']['normal']['mean'],
                                                    scale=self.configuration['param_B']['normal']['std'], size=N))
        elif self.configuration['param_B']['distribution'] == 'loguniform':
            self.variable_couples['param_B'] = loguniform.rvs(self.configuration['param_B']['uniform']['low'],
                                                              self.configuration['param_B']['uniform']['high'], size=N)
        else:
            raise InvalidDistribution('k')
        if self.configuration['sigma']['distribution'] == 'uniform':
            self.variable_couples['sigma'] = np.random.uniform(low=self.configuration['sigma']['uniform']['low'],
                                                               high=self.configuration['sigma']['uniform']['high'], size=N)
        if self.configuration['alpha']['distribution'] == 'uniform':
            self.variable_couples['alpha'] = np.random.uniform(low=self.configuration['alpha']['uniform']['low'],
                                                               high=self.configuration['alpha']['uniform']['high'], size=N)
        if self.configuration['gamma_shape']['distribution'] == 'uniform':
            self.variable_couples['gamma_shape'] = np.random.uniform(low=self.configuration['gamma_shape']['uniform']['low'],
                                                               high=self.configuration['gamma_shape']['uniform']['high'], size=N)

    def run_simulations(self):
        print('Running ABC simulations...')
        self.temporary_data_array = np.zeros((10000, self.max_time+self.n_params), dtype=np.float32)  # create temporary array for result storing
        i = 0
        for simulation in tqdm(range(self.n_simulation)):
            # initialize
            if self.pure_random_configuration:
                it_param_A = self.variable_couples['param_A'][i] # R0 or kappa
                it_param_B = self.variable_couples['param_B'][i] # dispersion k or tau
                it_sigma = self.variable_couples['sigma'][i]
                it_gamma_shape = self.variable_couples['gamma_shape'][i]
                it_alpha = self.variable_couples['alpha'][i]
            else:
                print("Should not happen.")
                # it_param_A = self.variable_couples['param_A'][simulation]
                # it_param_B = self.variable_couples['param_B'][simulation]
                # it_sigma = self.variable_couples['sigma'][simulation]

            new_cases = self.seed
            new_wave_time = [0] * self.seed
            times = new_wave_time

            while 0 < new_cases and len(times) < self.max_cases:
                if self.configuration['excess_outward_degree_distributions'][0] == 'NBinom':
                    prob_p = it_param_B / (it_param_A + it_param_B)                 # Probability p
                    secondary = nbinom.rvs(n=it_param_B, p=prob_p, size=new_cases)  # This vector represents the number of person newly
                                                                                    # infected by the previous iteration cases
                elif self.configuration['excess_outward_degree_distributions'][0] == 'PowExpcut':
                    out_degree_distr = fbs.PowExpcut()
                    secondary = out_degree_distr.draw_random(tau=it_param_B, kappa=it_param_A, size=new_cases)
                    # secondary = out_degree_distr.draw_random(tau=it_param_B, kappa=it_param_A, alpha=it_alpha, size=new_cases)
                # rate = self.gamma_shape / it_sigma
                # transmitted_times = gamma.rvs(a=self.gamma_shape, scale=1 / rate, size=np.sum(secondary))
                rate = it_gamma_shape / it_sigma
                transmitted_times = gamma.rvs(a=it_gamma_shape, scale=1 / rate, size=np.sum(secondary))

                transmitters_times = []
                for j, nb_receiver in enumerate(secondary):
                    transmitters_times += [new_wave_time[j]]*nb_receiver

                trans_times = np.array(transmitted_times)+np.array(transmitters_times)

                t_new = list(trans_times[trans_times < self.max_time])
                new_cases = len(t_new)-1
                new_wave_time = t_new

                times += t_new

            histogram, bin_edges = np.histogram(times, bins=np.arange(self.max_time + 1))
            epicurve = list(np.cumsum(histogram))

            if self.configuration['excess_outward_degree_distributions'][0] == 'NBinom':
                self.temporary_data_array[i] = [it_param_A, it_param_B, it_sigma, it_gamma_shape] + epicurve
            elif self.configuration['excess_outward_degree_distributions'][0] == 'PowExpcut':
                self.temporary_data_array[i] = [it_param_A, it_param_B, it_sigma, it_alpha, it_gamma_shape] + epicurve

            if (i+1) % 10000 == 0 and i > 0:
                # saves and reset the temporay array every 10000 simulation, to optimize simulation speed
                self.compute_and_save_within_range_simulations()
                self.save_and_reset_temporary_array()

                if self.pure_random_configuration:
                    self.draw_variables()

                i = -1
            i += 1

        header = self.configuration['params'] + ['T' + str(i) for i in range(1, self.max_time + 1)]
        self.dataframe = pd.DataFrame(data=np.loadtxt('{}/tol_{}_within_range'
                                                      '_simulations.txt'.format(self.path, str(self.rel_tol).replace('.', '_'))),
                                                      columns=header)

    def save_and_reset_temporary_array(self):
        with open("{}/total_results.txt".format(self.path), "ab") as file:
            np.savetxt(fname=file, X=self.temporary_data_array)
        self.temporary_data_array = np.zeros((10000, self.max_time + self.n_params), dtype=np.float16)

    def compute_and_save_within_range_simulations(self):
        selection_vector = selected_within_stat_distance_simulation(self.temporary_data_array[:, :self.max_time+self.n_params], self.rel_tol, self.max_time)
        with open("{}/tol_{}_within_range_simulations.txt".format(self.path, str(self.rel_tol).replace('.', '_')), "ab") as file:
           np.savetxt(file, self.temporary_data_array[selection_vector, :self.max_time+self.n_params])
        with open('{}/explored_parameters.txt'.format(self.path), 'ab') as file:
            np.savetxt(file, self.temporary_data_array[:, :self.n_params])

    def run_undirected_contagion_network_projection(self):
        print('Running undirected contagion network projection...')
        header = self.configuration['params'] + ['T' + str(i) for i in range(1, self.max_time + 1)]
        self.dataframe = pd.DataFrame(data=np.loadtxt('{}/tol_{}_within_range'
                                                      '_simulations.txt'.format(self.path,
                                                                                str(self.rel_tol).replace('.', '_'))),
                                      columns=header)
        self.dataframe = iterate_undirected_projection_over_dataframe(self.dataframe, self.configuration['excess_outward_degree_distributions'][0])


    def run_directed_contagion_network_projection(self, a_values):
        self.dataframe = iterate_heterogenity_final_size_projection_over_dataframe(self.dataframe, a_values, self.configuration)

    def save_configuration(self):
        with open('{}/configuration.pickle'.format(self.path), 'wb') as handle:
            pickle.dump(self.configuration, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def save_simulation_results(self, keep_rejected_simulations=False):
        if keep_rejected_simulations == False:
            os.remove(self.path+'/total_results.txt')
        saving_path = self.path+'/tol_{}_simulation_results.txt'.format(str(self.rel_tol).replace('.', '_'))
        self.dataframe.to_csv(saving_path)
        print('Simulation results saved: {} '.format(saving_path))
        return self.path


if __name__ == "__main__":
    print('\n')
