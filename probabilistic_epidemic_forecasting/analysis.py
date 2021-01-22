import numpy as np
import matplotlib.pyplot as plt

from .analysis_functions import *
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

    def reset_and_load_results_arrays(self):
        self.simulation_arr, self.post_config_arr, self.projection_arr = None, None, None
        if self.refined_results_path:                                           # If results have been refined,
            complete_path = self.refined_results_path
        else:                                                                   # or use raw results
            complete_path = self.raw_results_path
        self.simulation_arr, self.post_config_arr, self.projection_arr = get_simulation_arrays_from_dataframe(load_results_dataframe(complete_path=complete_path), self.meta_data)

    def refine_tolerance(self, up_tol, down_tol, n_eval):
        self.refined_results_path = multiple_asymmetric_selector(path=self.path, up_tol=up_tol, down_tol=down_tol, n_eval=n_eval)


    def generate_prior_posterior_parameter_distributions_figure(self):
        prior_config_arr = np.loadtxt(self.path + '/explored_parameters.txt')
        self.reset_and_load_results_arrays()
        draw_prior_posterior_distributions(prior_config_arr, self.post_config_arr, self.meta_data)
        plt.savefig(self.path+'ant_post_param_distr.png', dpi=600, bbox='tight')

    def generate_ABC_figure(self):
        prior_config_arr = np.loadtxt(self.path + '/explored_parameters.txt')
        if self.refined_results_path:                                           # If results have been refined,
            complete_path = self.refined_results_path
        else:                                                                   # use raw results
            complete_path = self.raw_results_path
        simulation_arr, post_config_arr, projection_arr = get_simulation_arrays_from_dataframe(
            load_results_dataframe(complete_path=complete_path), self.meta_data)
        draw_prior_posterior_distributions(prior_config_arr, post_config_arr, self.meta_data)
        plt.savefig(self.path + 'ant_post_param_distr.png', dpi=600, bbox='tight')

    def compute_and_draw_small_size_components_distributions(self):
        if self.refined_results_path:

        else:

