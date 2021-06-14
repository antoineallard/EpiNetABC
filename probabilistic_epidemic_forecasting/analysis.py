import numpy as np
import matplotlib.pyplot as plt

from .analysis_functions import *
from .small_size_comp_distribution import compile_and_draw_small_component_distr
from . import in_range_data_selector as ir

plt.rcParams["legend.frameon"] = False
plt.rcParams["legend.fancybox"] = False
plt.rcParams["legend.fontsize"] = 'xx-small'


class Analysis:

    def __init__(self, path_to_results_folder, config_dict, dataframe):
        self.path = path_to_results_folder
        self.configuration = config_dict
        self.raw_results_path = 'simulation_results.txt'.format(self.path)
        self.refined_results_path = None
        self.dataframe = dataframe
        self.tolerances = config_dict['tolerances']
        self.simulation_arr = None
        self.post_config_arr = None
        self.projection_arr = None

        self.up_tol = None
        self.down_tol = None

        confirmed_cases, suspected_cases, combined_database = load_ebola_dataframes()
        self.real_epicurve = get_epicurve(combined_database)[0]

        self.n_params = 4

    def reset_and_load_results_arrays(self):
        self.simulation_arr, self.post_config_arr, self.projection_arr = None, None, None
        if self.refined_results_path:                                           # If results have been refined,
            complete_path = self.refined_results_path
        else:                                                                   # or use raw results
            complete_path = self.raw_results_path
        self.simulation_arr, self.post_config_arr, self.projection_arr = get_simulation_arrays_from_dataframe(load_results_dataframe(complete_path=complete_path), self.configuration)

    def generate_prior_posterior_parameter_distributions_figure(self, fig_name='ant_post_param_distr.png'):
        prior_config_arr = np.loadtxt(self.path + '/explored_parameters.txt')
        self.reset_and_load_results_arrays()
        draw_prior_posterior_distributions(prior_config_arr, self.post_config_arr, self.configuration)
        plt.savefig(self.path + '/' + fig_name, dpi=600, bbox_inches='tight')


    def generate_ABC_figure(self, fig_name='ABC_figure.png'):
        self.reset_and_load_results_arrays()
        draw_ABC_figure(self.simulation_arr, self.post_config_arr, self.projection_arr, self.real_epicurve,
                        self.configuration, self.up_tol, self.down_tol, self.configuration['rel_tol'])
        plt.savefig(self.path + '/' + fig_name, dpi=600, bbox_inches='tight')


    def compute_and_draw_small_size_components_distributions(self, ntwrk_d_distr, color, s_max, a=0.05, fig_name='small_comp_distr', x_max=None):
        self.reset_and_load_results_arrays()
        perc = compile_and_draw_small_component_distr(data_array=self.post_config_arr, degree_distr=ntwrk_d_distr, s_max=s_max, color=color, a=a, x_max=x_max)

        if len(ntwrk_d_distr) == 2:
            saving_path = self.path + '/{}_'.format(str(a).replace('.', '_')) + fig_name
            plt.title('In degree : {} \n Out degree : {}'.format(str(ntwrk_d_distr[0]), str(ntwrk_d_distr[1])) + ' \n a = {}'.format(a), fontsize=8)
        else:
            saving_path = self.path + '/undirected_' + fig_name
            plt.title('Degree distribution : {}'.format(ntwrk_d_distr[0]))

        np.savetxt(saving_path + '.txt', np.hstack((np.arange(start=1, stop=perc.shape[1]+1).reshape(perc.shape[1], 1), perc.T)),
                   header='ComponentSize     2.5     25     50     75     97.5    mean', delimiter='    ')
        plt.savefig(saving_path + '.png', dpi=600, bbox_inches='tight')


if __name__ == '__main__':
    print('\n')
