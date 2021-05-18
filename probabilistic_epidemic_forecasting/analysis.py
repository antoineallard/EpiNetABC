import numpy as np
import matplotlib.pyplot as plt

from .analysis_functions import *
from .small_size_comp_distribution import compile_and_draw_small_component_distr
from .in_range_data_selector import multiple_asymmetric_selector

plt.rcParams["legend.frameon"] = False
plt.rcParams["legend.fancybox"] = False
plt.rcParams["legend.fontsize"] = 'xx-small'


class Analysis:

    def __init__(self, path_to_results_folder):
        self.path = path_to_results_folder
        self.meta_data = load_simulation_configuration_dict(self.path)
        self.raw_results_path = '{}/tol_{}_simulation_results.txt'.format(self.path, str(self.meta_data['rel_tol']).replace('.', '_'))
        self.refined_results_path = None

        self.simulation_arr = None
        self.post_config_arr = None
        self.projection_arr = None

        self.up_tol = None
        self.down_tol = None

        confirmed_cases, suspected_cases, combined_database = load_ebola_dataframes()
        self.epidemic_dict = get_epicurve_dictionnary(combined_database)      # You can here choose between suspected or confirmed cases as the epidemic curve


    def reset_and_load_results_arrays(self):
        self.simulation_arr, self.post_config_arr, self.projection_arr = None, None, None
        if self.refined_results_path:                                           # If results have been refined,
            complete_path = self.refined_results_path
        else:                                                                   # or use raw results
            complete_path = self.raw_results_path
        self.simulation_arr, self.post_config_arr, self.projection_arr = get_simulation_arrays_from_dataframe(load_results_dataframe(complete_path=complete_path), self.meta_data)

    def refine_tolerance(self, up_tol, down_tol, n_eval):
        self.up_tol, self.down_tol = up_tol, down_tol
        self.refined_results_path = multiple_asymmetric_selector(path=self.path, up_tol=up_tol, down_tol=down_tol, n_eval=n_eval)

    def generate_prior_posterior_parameter_distributions_figure(self, fig_name='ant_post_param_distr.png'):
        prior_config_arr = np.loadtxt(self.path + '/explored_parameters.txt')
        self.reset_and_load_results_arrays()
        draw_prior_posterior_distributions(prior_config_arr, self.post_config_arr, self.meta_data)
        plt.savefig(self.path + '/' + fig_name, dpi=600, bbox_inches='tight')


    def generate_ABC_figure(self, fig_name='ABC_figure.png'):
        self.reset_and_load_results_arrays()
        draw_ABC_figure(self.simulation_arr, self.post_config_arr, self.projection_arr, self.epidemic_dict,
                        self.meta_data, self.up_tol, self.down_tol, self.meta_data['rel_tol'])
        plt.savefig(self.path + '/' + fig_name, dpi=600, bbox_inches='tight')


    def compute_and_draw_small_size_components_distributions(self, ntwrk_d_distr, color, s_max, a=0.05, fig_name='small_comp_distr', x_max=None):
        self.reset_and_load_results_arrays()
        perc = compile_and_draw_small_component_distr(data_array=self.post_config_arr, ntwrk_degree_distr=ntwrk_d_distr, s_max=s_max, color=color, a=a, x_max=x_max)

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
