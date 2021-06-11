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
from .undirected_projection import simulate_epidemic_size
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
    '''
    Discards simulations that don't fit with the data

    Params: simulation_array, rel_tolerance(float from config dict), simulation_lenght(int, number of days), epi_dict: raw epidemic data
    '''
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
        self.degree_dist = None         # Degree distribution of network
        self.n_simulation = None
        self.configuration = None
        self.pure_random_configuration = False
        self.rel_tol = None

        self.temporary_data_array = None
        self.dataframe = None
        self.path = "../Epidemic_forecasting_data/simulation_{}".format(str(datetime.datetime.now())[0:19].replace(":", "_"))
        os.makedirs(self.path)

    def set_pure_random_configuration(self, config: dict):
        '''
        Sets network configuration

        Params: config: dictionnary containing network information as seen in detailed_example
        '''
        self.pure_random_configuration = True
        self.seed = config['seed']
        self.max_cases = config['max_cases']
        self.max_time = config['max_time']
        self.n_simulation = config['N_simulations']
        self.rel_tol = config['rel_tol']
        self.configuration = config
        self.degree_dist = config['excess_outward_degree_distributions'][0]
        if config['excess_outward_degree_distributions'][0] == 'NBinom':
            self.configuration['params'] = ['R0', 'k', r'$\sigma$', 'gamma_shape']
        elif config['excess_outward_degree_distributions'][0] == 'PowExpcut':
            self.configuration['params'] = [r'$\kappa$', r'$\tau$', r'$\sigma$', r'$\alpha$', 'gamma_shape']
        self.n_params = len(self.configuration['params'])

        self.draw_variables()

    def draw_variables(self, N=10000):
        '''
        Assigns prior distribution to param_A(R_0/kappa), param_B(k/tau), sigma, alpha and gamma
        '''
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
        '''
        Computes the ABC according to parameters given by the input dictionnary

        '''
        print('Running ABC simulations...')
        self.temporary_data_array = np.zeros((10000, self.max_time+self.n_params), dtype=np.float32)  # create temporary array for result storing
        i = 0
        for simulation in tqdm(range(self.n_simulation)):

            # Initialize each parameters
            if self.pure_random_configuration:
                it_param_A = self.variable_couples['param_A'][i] # R0 or kappa
                it_param_B = self.variable_couples['param_B'][i] # dispersion k or tau
                it_sigma = self.variable_couples['sigma'][i]
                it_gamma_shape = self.variable_couples['gamma_shape'][i]
                it_alpha = self.variable_couples['alpha'][i]
            else:
                print("Should not happen.")

            # Initialize variables holding number of new cases and lists of infected times (total and new)
            new_cases = self.seed
            new_wave_times = [0] * self.seed
            all_infected_times = new_wave_times 

            #Loop until we reached either 0 new cases or maximum cases
            while 0 < new_cases and len(all_infected_times) < self.max_cases:
                if self.configuration['excess_outward_degree_distributions'][0] == 'NBinom':
                    prob_p = it_param_B / (it_param_A + it_param_B)                 # Probability p
                    secondary = nbinom.rvs(n=it_param_B, p=prob_p, size=new_cases)  # This vector represents the number of person newly
                                                                                    # infected by each infected individual of the previous generation
                elif self.configuration['excess_outward_degree_distributions'][0] == 'PowExpcut':
                    out_degree_distr = fbs.PowExpcut()
                    secondary = out_degree_distr.draw_random(tau=it_param_B, kappa=it_param_A, size=new_cases)
                
                # Initialize lists of transmitters times and transmitted times i.e the times (in days) at which each transmitters were infected relative to 
                # the begginning of the epidemic and the times (in days) at which each new infected were infected relative to their infectors
                rate = it_gamma_shape / it_sigma 
                transmitted_times = gamma.rvs(a=it_gamma_shape, scale=1 / rate, size=np.sum(secondary)) 
                transmitters_times = [] 
                for j, nb_receiver in enumerate(secondary):
                    transmitters_times += [new_wave_times[j]]*nb_receiver
                absolute_transmitted_times = np.array(transmitted_times)+np.array(transmitters_times)

                #Discard times overs maximum time studied
                new_wave_times = list(absolute_transmitted_times[absolute_transmitted_times < self.max_time])
                new_cases = len(new_wave_times)-1 #Why the -1 (investigation needed)

                #Finally add new generation to the total number of cases and start over
                all_infected_times += new_wave_times 

            histogram, bin_edges = np.histogram(all_infected_times, bins=np.arange(self.max_time + 1)) #Histogramme des temps d'infection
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
    
        self.compute_and_save_within_range_simulations()
        self.save_and_reset_temporary_array()

        header = self.configuration['params'] + ['T' + str(i) for i in range(1, self.max_time + 1)]
        self.dataframe = pd.DataFrame(data=np.loadtxt('{}/tol_{}_within_range'
                                                      '_simulations.txt'.format(self.path, str(self.rel_tol).replace('.', '_'))),
                                                      columns=header)

    def save_and_reset_temporary_array(self):
        '''
        Writes all results from simulation in .txt files and resets the temporary data_array
        '''
        with open("{}/total_results.txt".format(self.path), "ab") as file:
            np.savetxt(fname=file, X=self.temporary_data_array)
        self.temporary_data_array = np.zeros((10000, self.max_time + self.n_params), dtype=np.float16)

    def compute_and_save_within_range_simulations(self):
        '''
        Writes accepted results from simulation in .txt files
        '''
        selection_vector = selected_within_stat_distance_simulation(self.temporary_data_array[:, :self.max_time+self.n_params], self.rel_tol, self.max_time)
        with open("{}/tol_{}_within_range_simulations.txt".format(self.path, str(self.rel_tol).replace('.', '_')), "ab") as file:
           np.savetxt(file, self.temporary_data_array[selection_vector, :self.max_time+self.n_params])
        with open('{}/explored_parameters.txt'.format(self.path), 'ab') as file:
            np.savetxt(file, self.temporary_data_array[:, :self.n_params])

    def run_undirected_contagion_network_projection(self):
        '''
        Adds network style computed projections of epidemic final size to the dataframe (extra column)
        '''
        print('Running undirected contagion network projection...')
        header = self.configuration['params'] + ['T' + str(i) for i in range(1, self.max_time + 1)]
        self.dataframe = pd.DataFrame(data=np.loadtxt('{}/tol_{}_within_range'
                                                      '_simulations.txt'.format(self.path,
                                                                                str(self.rel_tol).replace('.', '_'))),
                                      columns=header)
        final_size_estimations = simulate_epidemic_size(self.dataframe, self.degree_dist)
        self.dataframe.insert(self.dataframe.shape[1], 'Undirected_final_size_estimation', final_size_estimations)


    def run_directed_contagion_network_projection(self, a_values):
        '''
        '''
        self.dataframe = iterate_heterogenity_final_size_projection_over_dataframe(self.dataframe, a_values, self.configuration)

    def save_configuration(self):
        with open('{}/configuration.pickle'.format(self.path), 'wb') as handle:
            pickle.dump(self.configuration, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def save_simulation_results(self, keep_rejected_simulations=False):
        '''
        Remove non accepted simulations data, transforms data in .csv and returns path
        '''
        if keep_rejected_simulations == False:
            os.remove(self.path+'/total_results.txt')


        saving_path = self.path+'/tol_{}_simulation_results.txt'.format(str(self.rel_tol).replace('.', '_'))
        print(self.dataframe)
        self.dataframe.to_csv(saving_path)


        print('Simulation results saved: {} '.format(saving_path))
        return self.path


if __name__ == "__main__":
    print('\n')
