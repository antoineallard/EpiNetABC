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
from .Tools import FunctionBookshelf as fbs
from .analysis_functions import *
from .small_size_comp_distribution import compile_and_draw_small_component_distr

def load_ebola_dataframes():
    sheets = ["lab-confirmed_database.txt", "suspected_database.txt", "combined_database.txt"]
    path = str(os.path.dirname(__file__)) + "/epidemic_data/"
    confirmed_df = pd.read_csv(path+sheets[0])
    suspected_df = pd.read_csv(path+sheets[1])
    combined_df = pd.read_csv(path+sheets[2])

    return confirmed_df, suspected_df, combined_df

epicurve_dictionnary = get_epicurve(load_ebola_dataframes()[0])[1]
epicurve =  get_epicurve(load_ebola_dataframes()[0])[0]




class InvalidDistribution(Exception):
    def __init__(self, variable, ):
        self.variable = variable
        self.message = 'This variable does not have been assigned a valid distribution: ' + variable
        super().__init__(self.message)


class Simulation:

    def __init__(self, config_dict):

        self.seed = config_dict['seed']                                                 # Number of initial cases
        self.max_cases = config_dict['max_cases']                                       # Maximum number of cases
        self.max_time = config_dict['max_time']                                         # Maximum time of the simulation
        self.n_simulation = config_dict['N_simulations']                                # Number of simulation
        self.rel_tol = config_dict['rel_tol']                                           # Initial tolerance to ligthen calculations
        self.variable_couples = {}                                                      # Dictionnary containing all the variable couple
        self.degree_dist = config_dict['excess_outward_degree_distributions'][0]        # Degree distribution of network
        self.tolerances = config_dict['tolerances']                                     # Refined windows of tolerance
        self.configuration = config_dict
        self.real_epicurve = get_epicurve(load_ebola_dataframes()[2])[0]
        
        if self.degree_dist == 'NBinom':
            self.param_names = ['R0', 'k', r'$\sigma$', 'gamma_shape']
        elif self.degree_dist == 'PowExpcut':
            self.param_names = [r'$\kappa$', r'$\tau$', r'$\sigma$', r'$\alpha$', 'gamma_shape']
        self.n_params = len(self.param_names)
        self.configuration['params'] = self.param_names
        self.draw_variables()

        self.refined_results_path = None 
        self.simulation_array = None
        self.post_config_array = None 
        self.projection_array = None 

        self.temporary_data_array = None
        self.dataframe = None
        self.path = "../Epidemic_forecasting_data/simulation_{}".format(str(datetime.datetime.now())[0:19].replace(":", "_"))
        os.makedirs(self.path)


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
            it_param_A = self.variable_couples['param_A'][i] # R0 or kappa
            it_param_B = self.variable_couples['param_B'][i] # dispersion k or tau
            it_sigma = self.variable_couples['sigma'][i]
            it_gamma_shape = self.variable_couples['gamma_shape'][i]
            it_alpha = self.variable_couples['alpha'][i]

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
                new_cases = len(new_wave_times) #Why the -1 (investigation needed)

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

                self.draw_variables()

                i = -1
            i += 1
    
        self.compute_and_save_within_range_simulations()
        self.save_and_reset_temporary_array()

        header = self.param_names + ['T' + str(i) for i in range(1, self.max_time + 1)]
        self.dataframe = pd.DataFrame(data=np.loadtxt('{}/simulation_results.txt'.format(self.path)),columns=header)

    def selected_within_stat_distance_simulation(self, simulation_array):
        '''
        Discards simulations that are far from data to ligthen futur calculations

        Params: simulation_array, rel_tolerance(float from config dict), epicurve: raw epidemic data
        '''
        real_array = np.array([self.real_epicurve[self.max_time] for i in range(len(simulation_array))])
        mean_rel_diff_vector = np.multiply(np.abs(simulation_array[:, -1] - real_array), 1/(real_array))
        selection_vector = mean_rel_diff_vector < self.rel_tol
        return selection_vector

    def save_and_reset_temporary_array(self):
        '''
        Writes all results from simulation in .txt files and resets the temporary data_array
        '''
        row_to_delete = []
        for i in range(len(self.temporary_data_array)):
            if np.all(self.temporary_data_array[i]==0):
                row_to_delete.append(i)
        for row in reversed(row_to_delete):
            self.temporary_data_array = np.delete(self.temporary_data_array, row, 0) #delete empty rows
        with open("{}/total_results.txt".format(self.path), "ab") as file:
            np.savetxt(fname=file, X=self.temporary_data_array)
        with open('{}/explored_parameters.txt'.format(self.path), 'ab') as file:
            np.savetxt(file, self.temporary_data_array[:, :self.n_params])
        self.temporary_data_array = np.zeros((10000, self.max_time + self.n_params), dtype=np.float16)

    def compute_and_save_within_range_simulations(self):
        '''
        Writes accepted results from simulation in .txt files
        '''
        selection_vector = self.selected_within_stat_distance_simulation(self.temporary_data_array[:, :self.max_time+self.n_params])
        with open("{}/simulation_results.txt".format(self.path), "ab") as file:
           np.savetxt(file, self.temporary_data_array[selection_vector, :self.max_time+self.n_params])

    def run_undirected_contagion_network_projection(self):
        '''
        Adds network style computed projections of epidemic final size to the dataframe (extra column)
        '''
        print('Running undirected contagion network projection...')
        final_size_estimations = simulate_epidemic_size(self.dataframe, self.degree_dist)
        self.dataframe.insert(self.dataframe.shape[1], 'Undirected_final_size_estimation', final_size_estimations)



    def save_simulation_results(self, keep_rejected_simulations=False):
        '''
        Remove non accepted simulations data and transforms data in .csv
        '''
        if keep_rejected_simulations == False:
            os.remove(self.path+'/total_results.txt')

        saving_path = self.path+'/simulation_results.txt'
        self.dataframe.to_csv(saving_path)
        print('Simulation results saved: {} '.format(saving_path))
        
    def refine_tolerance(self):
        '''
        Redefines windows of tolerance for the simulation and writes a new .txt containing only refined succesful simulations
        '''
        self.refined_results_path, self.refined_dataframe = self.multiple_asymmetric_selector(path=self.path)
        self.refined_dataframe.to_csv(self.refined_results_path)


    
    def multiple_asymmetric_selector(self, path):
        '''
        Selects succesful simulations according to new windows of tolerance

        params: path(str): path to cvs file containing results, up/down_tol(float): tolerance, n_eval: number of windows

        Return: The saving path, the refined dataframe
        '''
        simulation, config = self.get_simulation_arrays()
        selection_vector = self.selection_vector_generator(simulation)
        new_data_array = self.dataframe.to_numpy()
        new_dataframe = pd.DataFrame(new_data_array[selection_vector.astype(bool), :], columns=self.dataframe.columns[:])
        saving_path = path+'/refined_simulation_results.txt'
        return saving_path, new_dataframe

    def get_simulation_arrays(self):
        '''
        Returns a tuple containing the simulation results array and then the parameters array
        '''
        data_array = self.dataframe.to_numpy()
        sim_lenght = self.configuration['max_time']
        simulation_results_array = data_array[:, self.n_params: self.n_params+sim_lenght]
        configuration_array = data_array[:, :self.n_params]
        return simulation_results_array, configuration_array

    def selection_vector_generator(self, simulation_array):
        '''
        Creates a boolean vector in which True corresponds to accepted simulations and false corresponds to rejected simulations

        Params: simulation_array: simulation array without parameters, eval(list): evaluations e.g [[30],[15]] meaning one evaluation at day 30 with 15% relative tolerance, 
                real_epicurve= real data epicurve array

        Return: List of boolean
        '''
        evaluation_days = np.array(self.tolerances[0])-1
        selection_vector = np.array([],dtype=bool)
        simulation_array_at_eval_days = simulation_array[:, evaluation_days]
        real_curve_at_eval_days = self.real_epicurve[evaluation_days]
        real_array = np.array([real_curve_at_eval_days for i in range(len(simulation_array_at_eval_days))])
        tolerance_array = np.zeros((len(simulation_array_at_eval_days),len(evaluation_days)))
        for day, tol in enumerate(self.tolerances[1]):
            tolerance_array[: , day] = np.isclose(simulation_array_at_eval_days[: , day], real_array[: , day],   rtol = tol/100)
        for row in tolerance_array:
            if all(row):
                selection_vector = np.append(selection_vector, True)
            else:
                selection_vector = np.append(selection_vector, False)
        return selection_vector

    def reset_and_load_results_arrays(self):
        self.simulation_array, self.post_config_array, self.projection_array = None, None, None
        self.simulation_array, self.post_config_array, self.projection_array = get_simulation_arrays_from_dataframe(self.refined_dataframe, self.n_params)

    def generate_prior_posterior_parameter_distributions_figure(self, fig_name='prior_&_posterior_param_distr.png'):
        prior_config_array = np.loadtxt(self.path + '/explored_parameters.txt')
        self.reset_and_load_results_arrays()
        draw_prior_posterior_distributions(prior_config_array, self.post_config_array, self.configuration)
        plt.savefig(self.path + '/' + fig_name, dpi=600, bbox_inches='tight')


    def generate_ABC_figure(self, fig_name='ABC_figure.png'):
        self.reset_and_load_results_arrays()
        draw_ABC_figure(self.simulation_array, self.post_config_array,  self.real_epicurve,
                        self.configuration, self.tolerances[1][-1])
        plt.savefig(self.path + '/' + fig_name, dpi=600, bbox_inches='tight')


    def compute_and_draw_small_size_components_distributions(self, ntwrk_d_distr, color, s_max, a=0.05, fig_name='small_comp_distr', x_max=None):
        self.reset_and_load_results_arrays()
        perc = compile_and_draw_small_component_distr(data_array=self.post_config_array, degree_distr=ntwrk_d_distr, s_max=s_max, color=color, a=a, x_max=x_max)

        if len(ntwrk_d_distr) == 2:
            saving_path = self.path + '/{}_'.format(str(a).replace('.', '_')) + fig_name
            plt.title('In degree : {} \n Out degree : {}'.format(str(ntwrk_d_distr[0]), str(ntwrk_d_distr[1])) + ' \n a = {}'.format(a), fontsize=8)
        else:
            saving_path = self.path + '/undirected_' + fig_name
            plt.title('Degree distribution : {}'.format(ntwrk_d_distr[0]))

        np.savetxt(saving_path + '.txt', np.hstack((np.arange(start=1, stop=perc.shape[1]+1).reshape(perc.shape[1], 1), perc.T)),
                   header='ComponentSize     2.5     25     50     75     97.5    mean', delimiter='    ')
        plt.savefig(saving_path + '.png', dpi=600, bbox_inches='tight')


if __name__ == "__main__":
    print('\n')
